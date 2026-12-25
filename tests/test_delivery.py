"""Exporter faults, bounded retention, shutdown and cancellation."""

import asyncio
import json
import threading
from io import StringIO

import pytest

from agentx.config import Settings
from agentx.observability import MemoryExporter, Observability

pytestmark = pytest.mark.asyncio


async def test_log_and_export_exceptions_never_change_business_or_print_sensitive_details(
    capsys, caplog
):
    secret = "synthetic-private-exporter-canary"

    class BrokenStream(StringIO):
        def write(self, message):
            raise OSError(secret)

    class Faults(MemoryExporter):
        calls = 0

        async def export(self, spans):
            self.calls += 1
            match self.calls:
                case 1:
                    raise ValueError(secret)
                case 2:
                    return False
                case 3:
                    raise asyncio.CancelledError(secret)
                case 4:
                    await asyncio.Event().wait()
            return await super().export(spans)

        async def shutdown(self):
            await super().shutdown()
            raise RuntimeError(secret)

    sink = Faults()
    async with Observability(
        Settings(trace_export_timeout_ms=5), stream=BrokenStream(), exporter=sink
    ) as obs:
        results = []
        for i in range(5):
            with obs.span("query_data", task_id=i + 1):
                results.append(i * 2)
        error = LookupError("business-error")
        with pytest.raises(LookupError) as raised, obs.span("fake_tool"):
            raise error
    assert results == [0, 2, 4, 6, 8] and raised.value is error
    assert sink.calls == 6 and sink.closed
    assert obs.stats.export_errors == 3
    assert obs.stats.export_timeouts == obs.stats.close_errors == 1
    assert obs.stats.log_errors == 6
    assert obs.stats.exported == len(sink.spans) == 2
    out, err = capsys.readouterr()
    assert secret not in out + err + caplog.text + str(obs.stats)


async def test_capacity_is_hard_and_submission_does_not_wait_for_export():
    entered = asyncio.Event()
    release = asyncio.Event()

    class Blocked(MemoryExporter):
        async def export(self, spans):
            entered.set()
            await release.wait()
            return await super().export(spans)

    sink = Blocked(capacity=2)
    async with Observability(
        Settings(trace_queue_capacity=2, trace_export_timeout_ms=5000),
        stream=StringIO(),
        exporter=sink,
    ) as obs:
        with obs.span("load_context", task_id=1):
            pass
        await asyncio.wait_for(entered.wait(), timeout=1)
        for i in range(2, 102):
            with obs.span("query_data", task_id=i):
                pass
        assert obs.stats.dropped == 98 and obs.stats.exported == 0
        release.set()
    assert obs.stats.exported == 3 and sink.evicted == 1
    assert [s.attributes["task_id"] for s in sink.spans] == [2, 3]
    assert sink.closed


@pytest.mark.parametrize("stage", ["export", "shutdown", "cancel_close"])
async def test_bound_shutdown_leaves_no_cooperative_workers(stage):
    entered = asyncio.Event()

    class Stalled(MemoryExporter):
        async def export(self, spans):
            if stage != "shutdown":
                entered.set()
                await asyncio.Event().wait()
            return await super().export(spans)

        async def shutdown(self):
            try:
                if stage != "export":
                    await asyncio.Event().wait()
            finally:
                await super().shutdown()

    sink = Stalled()
    before = set(asyncio.all_tasks())
    threads = set(threading.enumerate())
    obs = Observability(
        Settings(trace_export_timeout_ms=30_000, trace_close_timeout_ms=40),
        stream=StringIO(),
        exporter=sink,
    ).start()
    for _ in range(3):
        with obs.span("fake_tool"):
            pass
    if stage != "shutdown":
        await asyncio.wait_for(entered.wait(), timeout=1)
    async with asyncio.timeout(1):
        if stage == "cancel_close":
            task = asyncio.create_task(obs.close())
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await obs.close()
        await obs.close()
    assert sink.closed and obs.stats.close_errors >= 1
    assert obs.stats.dropped == (0 if stage == "shutdown" else 3)
    assert set(asyncio.all_tasks()) == before
    assert set(threading.enumerate()) == threads


async def test_cancellation_resistant_adapter_cannot_extend_the_callers_deadline():
    entered, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Resistant(MemoryExporter):
        async def export(self, spans):
            entered.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            return False

        async def shutdown(self):
            await super().shutdown()
            stopped.set()

    sink = Resistant()
    before = set(asyncio.all_tasks())
    obs = Observability(
        Settings(trace_export_timeout_ms=5, trace_close_timeout_ms=30),
        stream=StringIO(),
        exporter=sink,
    ).start()
    try:
        with obs.span("fake_tool"):
            result = 42
        await asyncio.wait_for(entered.wait(), timeout=1)
        await asyncio.wait_for(obs.close(), timeout=1)
        assert obs.stats.close_errors and result == 42
        assert len(set(asyncio.all_tasks()) - before) == 1
    finally:
        # A foreign coroutine that suppresses cancellation must cooperate to actually stop.
        release.set()
        await asyncio.wait_for(stopped.wait(), timeout=1)
    assert sink.closed and set(asyncio.all_tasks()) == before


async def test_sdk_failure_still_allows_logs(monkeypatch, capsys):
    monkeypatch.setenv("OTEL_PYTHON_CONTEXT", "synthetic-sensitive-context")
    stream, sink = StringIO(), MemoryExporter()
    async with Observability(Settings(), stream=stream, exporter=sink) as obs:
        with obs.span("research.run", research_id=1):
            answer = 42
    assert answer == 42 and obs.stats.trace_errors == 1
    assert sink.closed and not sink.spans
    row = json.loads(stream.getvalue())
    assert row["trace_id"] is None and row["span_id"] is None
    assert row["result"] == "ok" and row["research_id"] == 1
    assert not capsys.readouterr().err


async def test_sync_exporter_is_never_started_on_the_business_loop():
    class SyncExporter:
        def export(self, spans):
            pytest.fail("A synchronous adapter could block the event loop")

        def shutdown(self):
            pytest.fail("This adapter should remain caller-owned")

    stream = StringIO()
    async with Observability(Settings(), stream=stream, exporter=SyncExporter()) as obs:
        with obs.span("research.run"):
            answer = 42
    assert answer == 42 and obs.stats.export_errors == 1
    assert json.loads(stream.getvalue())["result"] == "ok"


@pytest.mark.parametrize("blocked_export", [False, True])
async def test_async_cleanup_finishes_before_context_exit_even_if_shutdown_stalls(
    blocked_export,
):
    class NeedsCleanup(MemoryExporter):
        async def export(self, spans):
            if blocked_export:
                await asyncio.Event().wait()
            return True

        async def shutdown(self):
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.001)
                await super().shutdown()

    sink = NeedsCleanup()
    before = set(asyncio.all_tasks())
    settings = Settings(trace_export_timeout_ms=5000, trace_close_timeout_ms=80)
    async with asyncio.timeout(1):
        async with Observability(settings, stream=StringIO(), exporter=sink) as obs:
            with obs.span("query_data"):
                answer = 42
        assert answer == 42 and sink.closed
        assert set(asyncio.all_tasks()) == before
    assert obs.stats.close_errors >= 1 and obs.stats.dropped == int(blocked_export)


@pytest.mark.parametrize("cancel", ["leader", "follower", "neither"])
async def test_concurrent_close_waits_for_one_shutdown_and_isolates_cancellation(cancel):
    entered, release = asyncio.Event(), asyncio.Event()

    class Paused(MemoryExporter):
        shutdown_calls = 0

        async def shutdown(self):
            self.shutdown_calls += 1
            entered.set()
            await release.wait()
            await super().shutdown()

    sink = Paused()
    obs = Observability(Settings(), stream=StringIO(), exporter=sink).start()
    async with asyncio.timeout(2):
        leader = asyncio.create_task(obs.close())
        await entered.wait()
        follower = asyncio.create_task(obs.close())
        await asyncio.sleep(0)
        try:
            assert not leader.done() and not follower.done() and not sink.closed
            if cancel == "leader":
                leader.cancel()
                await asyncio.sleep(0)
                assert not follower.done()
            elif cancel == "follower":
                follower.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await follower
                assert not leader.done()
        finally:
            release.set()
        results = await asyncio.gather(leader, follower, return_exceptions=True)
    for name, result in zip(("leader", "follower"), results, strict=True):
        if name == cancel:
            assert isinstance(result, asyncio.CancelledError)
        else:
            assert result is None
    assert sink.closed and sink.shutdown_calls == 1
    assert obs.stats.close_errors == 0


async def test_self_cancelled_exporter_has_a_deadline_even_before_close_starts():
    entered = asyncio.Event()

    class SelfCancelling(MemoryExporter):
        async def export(self, spans):
            asyncio.current_task().cancel()
            await asyncio.sleep(0)

        async def shutdown(self):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.001)
                await super().shutdown()

    sink = SelfCancelling()
    before = set(asyncio.all_tasks())
    settings = Settings(trace_close_timeout_ms=80)
    async with Observability(settings, stream=StringIO(), exporter=sink) as obs:
        with obs.span("query_data"):
            result = 42
        await asyncio.wait_for(entered.wait(), timeout=1)
        # No spans may be stranded in the queue once the consumer starts shutdown.
        with obs.span("validate_result"):
            assert result == 42
    assert result == 42 and sink.closed
    assert obs.stats.close_errors >= 1 and obs.stats.dropped == 2
    assert set(asyncio.all_tasks()) == before


@pytest.mark.parametrize("export_ms", [50, 60, 70, 150])
async def test_request_cleanup_holds_lock_until_released_when_deadlines_overlap(export_ms):
    entered = asyncio.Event()
    lock = asyncio.Lock()

    class Request(MemoryExporter):
        calls = 0

        async def export(self, spans):
            self.calls += 1
            await lock.acquire()
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.015)
                lock.release()

    sink = Request()
    before = set(asyncio.all_tasks())
    settings = Settings(trace_export_timeout_ms=export_ms, trace_close_timeout_ms=100)
    async with Observability(settings, stream=StringIO(), exporter=sink) as obs:
        with obs.span("query_data"):
            result = 42
        await asyncio.wait_for(entered.wait(), timeout=1)
        # Drain is capped at 60 ms. No new request should start after that point.
        with obs.span("validate_result"):
            assert result == 42
    assert sink.closed and sink.calls == 1
    assert not lock.locked()
    assert obs.stats.dropped + obs.stats.export_timeouts == 2
    assert set(asyncio.all_tasks()) == before


@pytest.mark.parametrize("export_ms", [10, 20])
async def test_export_timeout_does_not_recancel_an_already_cancelling_request(export_ms):
    entered = asyncio.Event()
    lock = asyncio.Lock()

    class SelfCancelling(MemoryExporter):
        async def export(self, spans):
            await lock.acquire()
            entered.set()
            asyncio.current_task().cancel()
            try:
                await asyncio.sleep(0)
            finally:
                await asyncio.sleep(0.015)
                lock.release()

    sink = SelfCancelling()
    settings = Settings(trace_export_timeout_ms=export_ms, trace_close_timeout_ms=100)
    async with Observability(settings, stream=StringIO(), exporter=sink) as obs:
        with obs.span("query_data"):
            result = 42
        await asyncio.wait_for(entered.wait(), timeout=1)
        await asyncio.sleep(0.035)
    assert result == 42 and sink.closed and not lock.locked()
    assert obs.stats.dropped == 1


async def test_timeout_cancellation_is_consumed_before_next_request():
    counts = []

    class TwoCalls(MemoryExporter):
        async def export(self, spans):
            counts.append(asyncio.current_task().cancelling())
            if len(counts) == 1:
                await asyncio.Event().wait()
            return await super().export(spans)

    sink = TwoCalls()
    settings = Settings(trace_export_timeout_ms=10)
    async with Observability(settings, stream=StringIO(), exporter=sink) as obs:
        with obs.span("query_data"):
            pass
        with obs.span("validate_result"):
            pass
    assert counts == [0, 0] and sink.closed
    assert obs.stats.export_timeouts == obs.stats.exported == 1


async def test_close_starting_inside_timed_out_cleanup_never_rearms_cancellation():
    cleaning = asyncio.Event()
    lock = asyncio.Lock()

    class Finishing(MemoryExporter):
        async def export(self, spans):
            await lock.acquire()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                # The first timer has fired. Cleanup outlives the 60 ms drain window.
                await asyncio.sleep(0.070)
                lock.release()

    sink = Finishing()
    settings = Settings(trace_export_timeout_ms=10, trace_close_timeout_ms=100)
    async with Observability(settings, stream=StringIO(), exporter=sink) as obs:
        with obs.span("query_data"):
            pass
        await asyncio.wait_for(cleaning.wait(), timeout=1)
    assert sink.closed and not lock.locked()
    assert obs.stats.export_timeouts == 1 and not obs.stats.close_errors


async def test_queued_requests_obey_the_same_drain_deadline():
    lock = asyncio.Lock()

    class Drain(MemoryExporter):
        calls = 0

        async def export(self, spans):
            self.calls += 1
            if self.calls == 1:
                return await super().export(spans)
            await lock.acquire()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.005)
                lock.release()

    sink = Drain()
    settings = Settings(trace_export_timeout_ms=5000, trace_close_timeout_ms=100)
    async with Observability(settings, stream=StringIO(), exporter=sink) as obs:
        for i in range(1, 5):
            with obs.span("fake_tool", task_id=i):
                pass
        # All four spans are queued when the owner starts closing.
        assert not sink.calls
    assert sink.closed and not lock.locked() and sink.calls == 2
    assert obs.stats.exported == 1 and obs.stats.dropped == 3


@pytest.mark.parametrize(
    "outcome", ["success", "failure", "error", "cancel", "yield", "uncancel", "soon"]
)
async def test_export_self_cancellation_is_delivered_before_shutdown(outcome):
    lock = asyncio.Lock()

    class CancelsAtReturn(MemoryExporter):
        calls = 0

        async def export(self, spans):
            self.calls += 1
            await lock.acquire()
            await asyncio.sleep(0.002)
            task = asyncio.current_task()
            if outcome == "soon":
                asyncio.get_running_loop().call_soon(task.cancel)
            else:
                task.cancel()
            if outcome == "uncancel":
                task.uncancel()  # Python 3.12 still delivers the scheduled cancellation
            if outcome == "yield":
                await asyncio.sleep(0)
            if outcome == "cancel":
                raise asyncio.CancelledError
            if outcome == "error":
                raise RuntimeError
            return outcome == "success"

        async def shutdown(self):
            await asyncio.sleep(0.001)
            lock.release()
            await super().shutdown()

    before = set(asyncio.all_tasks())
    sink = CancelsAtReturn()
    settings = Settings(trace_close_timeout_ms=100)
    async with Observability(settings, stream=StringIO(), exporter=sink) as obs:
        with obs.span("fake_tool"):
            answer = 42
        with obs.span("validate_result"):
            assert answer == 42
    assert answer == 42 and not lock.locked() and sink.closed
    assert sink.calls == 1 and obs.stats.dropped == 2 and obs.stats.close_errors == 0
    assert set(asyncio.all_tasks()) == before
