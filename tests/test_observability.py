"""Black-box contracts for the AgentX observation boundary."""

import asyncio
import json
import logging
import random
from contextvars import ContextVar
from datetime import UTC, datetime
from io import StringIO

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from sqlalchemy.exc import DBAPIError

from agentx.config import Settings
from agentx.observability import MemoryExporter, Observability

pytestmark = pytest.mark.asyncio


def records(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


async def test_sdk_tree_json_correlation_status_and_duration():
    stream = StringIO()
    sink = MemoryExporter()
    async with Observability(Settings(), stream=stream, exporter=sink) as obs:
        with obs.span("research.run", research_id=7, run_id=11):
            with obs.span(
                "fake_model_call", task_id=3, attempt_id=2, call_id=9, retry_of=1
            ) as usage:
                usage.input_tokens = 12
                usage.output_tokens = 0
                await asyncio.sleep(0)
    child, root = sink.spans
    assert all(isinstance(span, ReadableSpan) for span in sink.spans)
    assert child.parent == root.context and root.parent is None
    assert child.context.trace_id == root.context.trace_id
    assert child.context.span_id != root.context.span_id
    assert child.events[0].name == "retry" and child.events[0].attributes["retry_of"] == 1
    assert child.attributes["input_tokens"] == 12
    assert child.attributes["output_tokens"] == 0
    assert "input_tokens" not in root.attributes
    for row, span in zip(records(stream), sink.spans, strict=True):
        assert row["time"] and datetime.fromisoformat(row["time"]).tzinfo == UTC
        assert row["operation"] == span.name
        assert row["level"] == "INFO" and row["result"] == "ok"
        assert row["module"] == "agentx.demo"
        assert row["research_id"] == 7 and row["run_id"] == 11
        assert row["trace_id"] == f"{span.context.trace_id:032x}"
        assert row["span_id"] == f"{span.context.span_id:016x}"
        assert row["duration_ms"] == round((span.end_time - span.start_time) / 1_000_000, 3)
        assert span.status.status_code is trace.StatusCode.OK
        assert span.attributes.items() <= row.items()


async def test_siblings_inherit_only_their_parent_and_reset_lower_identities():
    stream = StringIO()
    sink = MemoryExporter()
    barrier = asyncio.Barrier(12)

    async def branch(t):
        with obs.span("query_data", task_id=t):
            await barrier.wait()
            with obs.span("fake_tool", attempt_id=t + 20, call_id=t + 50):
                await asyncio.sleep(0)
                with obs.span("fake_tool", attempt_id=t + 21):
                    await asyncio.sleep(0)

    async with Observability(Settings(), stream=stream, exporter=sink) as obs:
        with obs.span(
            "research.run", research_id=7, run_id=1, task_id=44, attempt_id=4, call_id=5
        ):
            await asyncio.gather(*(branch(t) for t in range(1, 13)))
            with obs.span("validate_result"):
                pass
            with obs.span("load_context", run_id=2):
                pass
            with obs.span("load_context", research_id=9):
                pass
    rows = records(stream)
    by_id = {span.context.span_id: span for span in sink.spans}
    assert len(by_id) == len(rows) == 40
    for span in sink.spans[:-4]:
        attrs = span.attributes
        t = attrs["task_id"]
        assert 1 <= t <= 12 and attrs["research_id"] == 7 and attrs["run_id"] == 1
        parent = by_id[span.parent.span_id]
        if span.name == "query_data":
            assert "attempt_id" not in attrs and "call_id" not in attrs
            assert parent.name == "research.run"
        else:
            assert parent.attributes["task_id"] == t
            if "call_id" in attrs:
                assert attrs["call_id"] == t + 50 and attrs["attempt_id"] == t + 20
            else:
                assert attrs["attempt_id"] == t + 21 and parent.attributes["call_id"] == t + 50
    assert rows[-4]["task_id"] == 44 and rows[-4]["call_id"] == 5
    assert rows[-3]["run_id"] == 2 and "task_id" not in rows[-3]
    assert rows[-2]["research_id"] == 9 and "run_id" not in rows[-2]


async def test_two_instances_late_task_and_repeated_research_never_share_traces():
    one, two = MemoryExporter(), MemoryExporter()
    first = Observability(Settings(), exporter=one, stream=StringIO())
    other = Observability(Settings(), exporter=two, stream=StringIO())
    go = asyncio.Event()

    async def late():
        await go.wait()
        with first.span("query_data"):
            pass

    async with first, other:
        with first.span("research.run", research_id=42, run_id=1):
            with other.span("research.run", research_id=91):
                t = asyncio.create_task(late())
        go.set()
        await t
        with first.span("research.run", research_id=42, run_id=2):
            pass
    spans = one.spans + two.spans
    assert len({s.context.trace_id for s in spans}) == 4
    assert all(s.parent is None for s in spans)
    assert "research_id" not in one.spans[1].attributes
    assert "run_id" not in two.spans[0].attributes
    assert [s.attributes.get("research_id") for s in spans] == [42, None, 42, 91]


async def test_errors_cancellation_and_timeout_propagate_without_context_leaks():
    sink, stream = MemoryExporter(), StringIO()
    started = asyncio.Event()

    async def blocked():
        with obs.span("fake_tool", task_id=2):
            started.set()
            await asyncio.Event().wait()

    async with Observability(Settings(), stream=stream, exporter=sink) as obs:
        with obs.span("research.run", run_id=4):
            with pytest.raises(TimeoutError), obs.span("query_data", task_id=1):
                async with asyncio.timeout(0):
                    await asyncio.Event().wait()
            task = asyncio.create_task(blocked())
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            error = ValueError("synthetic")
            with pytest.raises(ValueError) as raised, obs.span("fake_tool", task_id=3):
                raise error
            assert raised.value is error
            with obs.span("validate_result"):
                pass
    rows = records(stream)
    assert [r["result"] for r in rows] == ["timeout", "cancelled", "error", "ok", "ok"]
    assert [r["level"] for r in rows] == ["ERROR", "WARNING", "ERROR", "INFO", "INFO"]
    assert all("task_id" not in r and r["run_id"] == 4 for r in rows[-2:])
    for span in sink.spans[:3]:
        assert (
            span.status.status_code is trace.StatusCode.ERROR
            and span.status.description is None
        )
        (event,) = span.events
        assert event.name == "exception"
        assert dict(event.attributes) == {"exception.type": span.attributes["error_type"]}


async def test_opaque_inputs_exception_chain_and_ambient_context_are_never_serialized(
    monkeypatch, caplog, capsys
):
    secret = "synthetic-private-canary"
    nested = {"prompt": [secret, {"tool": secret}], "account": secret}
    for name in (
        "OTEL_RESOURCE_ATTRIBUTES",
        "OTEL_SERVICE_NAME",
        "OTEL_TRACES_SAMPLER",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
    ):
        monkeypatch.setenv(name, f"private={secret}")
    host = trace.NonRecordingSpan(
        trace.SpanContext(
            12, 34, is_remote=True, trace_state=trace.TraceState([("host", secret)])
        )
    )
    ambient = ContextVar("ambient", default=None)

    class Capture(MemoryExporter):
        inherited = False

        async def export(self, spans):
            self.inherited |= ambient.get() is not None or trace.get_current_span() is host
            return await super().export(spans)

    class DangerousInt(int):
        def __str__(self):
            raise AssertionError("Unexpected conversion")

    class DriverError(Exception):
        def __str__(self):
            raise AssertionError("Unexpected stringification of exception chain")

    sink, stream = Capture(), StringIO()
    token = ambient.set(secret)
    try:
        with trace.use_span(host):
            async with Observability(Settings(), stream=stream, exporter=sink) as obs:
                with (
                    pytest.raises(DBAPIError),
                    obs.span(
                        secret,
                        research_id=nested,
                        run_id=True,
                        task_id=DangerousInt(7),
                        attempt_id=secret,
                        call_id=1 << 90,
                        retry_of=secret,
                    ) as usage,
                ):
                    assert trace.get_current_span() is host
                    usage.input_tokens = nested
                    usage.output_tokens = DangerousInt(1)
                    try:
                        raise DriverError(nested)
                    except DriverError as cause:
                        error = DBAPIError(f"SELECT '{secret}'", nested, ValueError(secret))
                        error.add_note(secret)
                        raise error from cause
    finally:
        ambient.reset(token)
    (span,) = sink.spans
    assert span.name == "other" and span.parent is None
    assert set(span.attributes) == {"result", "duration_ms", "module", "error_type"}
    assert dict(span.resource.attributes) == {"service.name": "agentx"}
    assert span.attributes["error_type"] == "Exception" and not sink.inherited
    assert not span.context.trace_state
    captured = capsys.readouterr()
    assert (
        secret
        not in span.to_json() + stream.getvalue() + caplog.text + captured.out + captured.err
    )


async def test_level_filter_idempotent_start_shutdown_and_host_configuration():
    root, host = logging.getLogger(), logging.getLogger("agentx")
    saved = (list(root.handlers), root.level, list(host.handlers), host.level, host.propagate)
    provider = trace.get_tracer_provider()
    rng = random.getstate()
    sink, stream = MemoryExporter(), StringIO()
    obs = Observability(Settings(log_level="ERROR"), stream=stream, exporter=sink)
    async with obs:
        assert obs.start() is obs.start() is obs
        with obs.span("research.run"):
            with pytest.raises(RuntimeError), obs.span("fake_tool"):
                raise RuntimeError
    await obs.close()
    with obs.start().span("query_data"):
        pass
    assert rng == random.getstate()
    assert trace.get_tracer_provider() is provider
    assert saved == (
        list(root.handlers),
        root.level,
        list(host.handlers),
        host.level,
        host.propagate,
    )
    assert sink.closed and not stream.closed
    assert len(sink.spans) == 2 and len(records(stream)) == 1


async def test_disabled_no_side_effects_and_preserves_business_result():
    sink, stream = MemoryExporter(), StringIO()
    before = set(asyncio.all_tasks())
    async with Observability(
        Settings(observability_enabled=False), stream=stream, exporter=sink
    ) as obs:
        with obs.span("fake_model_call") as usage:
            usage.input_tokens = 3
            value = 40 + 2
        with pytest.raises(LookupError), obs.span("query_data"):
            raise LookupError
    assert value == 42 and stream.getvalue() == "" and not sink.spans
    assert set(asyncio.all_tasks()) == before


async def test_nested_lifetime_and_host_record_factory_are_isolated():
    sink, stream = MemoryExporter(), StringIO()
    obs = Observability(Settings(), exporter=sink, stream=stream)
    previous = logging.getLogRecordFactory()

    def inject(*args, **kwargs):
        record = previous(*args, **kwargs)
        record.msg = "synthetic-private-host-label"
        return record

    logging.setLogRecordFactory(inject)
    try:
        async with obs:
            async with obs:
                with obs.span("load_context"):
                    pass
            assert not sink.closed
            with obs.span("query_data"):
                pass
    finally:
        logging.setLogRecordFactory(previous)
    assert sink.closed and len(sink.spans) == len(records(stream)) == 2
    assert "synthetic-private-host-label" not in stream.getvalue()


class _Clock:
    """Script only Observability's clocks, never asyncio's scheduler or the SDK."""

    epoch = 1_700_000_000_000_000_000
    tick = 0
    shift = 0
    samples = 0

    def time_ns(self):
        self.samples += 1
        return self.epoch + self.tick + self.shift

    def monotonic_ns(self):
        return self.tick


@pytest.mark.parametrize("jump", [4_200_000, -120_000_000_000])
async def test_trace_uses_one_epoch_across_long_spans_and_clock_jumps(monkeypatch, jump):
    clock = _Clock()
    monkeypatch.setattr("agentx.observability.time", clock)
    sink, stream = MemoryExporter(), StringIO()
    async with Observability(Settings(), stream=stream, exporter=sink) as obs:
        with obs.span("study.run"):
            with obs.span("evidence.extract"):
                clock.tick += 110_000_000_000
                clock.shift = jump
                with pytest.raises(ValueError), obs.span("evidence.validate"):
                    clock.tick += 1_000_000
                    raise ValueError
                clock.tick += 20_000
            with obs.span("study.archive"):
                clock.tick += 5_000_000
            clock.tick += 30_333

    validation, extraction, archive, root = sink.spans
    assert validation.start_time == clock.epoch + 110_000_000_000
    assert validation.end_time == extraction.end_time - 20_000
    assert validation.events[0].timestamp == validation.end_time
    assert extraction.end_time == archive.start_time
    assert archive.end_time == root.end_time - 30_333
    assert root.end_time == clock.epoch + clock.tick
    assert clock.samples == 1
    for row, span in zip(records(stream), sink.spans, strict=True):
        assert row["time"] == datetime.fromtimestamp(span.end_time / 1e9, UTC).isoformat()
        assert row["duration_ms"] == round((span.end_time - span.start_time) / 1e6, 3)


async def test_overlap_and_expired_context_take_independent_clock_samples(monkeypatch):
    clock, sink = _Clock(), MemoryExporter()
    monkeypatch.setattr("agentx.observability.time", clock)
    entered, proceed, expired = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def second():
        with obs.span("study.run", run_id=2):
            clock.shift = -9_000_000_000
            entered.set()
            await proceed.wait()
            with obs.span("study.archive"):
                clock.tick += 2_000_000

    async def late():
        await expired.wait()
        with obs.span("query_data"):
            clock.tick += 3_000_000

    async with Observability(Settings(), stream=StringIO(), exporter=sink) as obs:
        task = asyncio.create_task(second())
        with obs.span("study.run", run_id=1):
            after = asyncio.create_task(late())
            clock.shift = 7_000_000_000
            await entered.wait()
            with obs.span("study.archive"):
                clock.tick += 1_000_000
            proceed.set()
            await task
        expired.set()
        await after

    first_child, second_child, second_root, first_root, late_root = sink.spans
    assert first_child.start_time == first_root.start_time == clock.epoch
    assert second_root.start_time == clock.epoch + 7_000_000_000
    assert second_child.start_time == second_root.start_time + 1_000_000
    assert late_root.parent is None and late_root.start_time == clock.epoch - 8_997_000_000
    assert clock.samples == len({s.context.trace_id for s in sink.spans}) == 3


async def test_child_that_really_outlives_parent_keeps_its_full_duration(monkeypatch):
    clock, sink = _Clock(), MemoryExporter()
    monkeypatch.setattr("agentx.observability.time", clock)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def child():
        with obs.span("query_data"):
            entered.set()
            await finish.wait()
            clock.tick += 9_000_000

    async with Observability(Settings(), stream=StringIO(), exporter=sink) as obs:
        with obs.span("research.run"):
            clock.shift = -5_000_000_000
            task = asyncio.create_task(child())
            await entered.wait()
            clock.tick += 1_000_000
        finish.set()
        await task

    parent, longer = sink.spans
    assert longer.parent == parent.context
    assert longer.end_time - parent.end_time == 9_000_000
    assert longer.attributes["duration_ms"] == 10
