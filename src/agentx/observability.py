"""Explicit, instance-scoped JSON logging and OpenTelemetry for one asyncio loop."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, TextIO

from agentx._export import AsyncSpanExporter, Delivery, Diagnostics, MemoryExporter
from agentx._tracing import Tracing
from agentx.config import Settings, load_settings

if TYPE_CHECKING:
    from opentelemetry.trace import Span

__all__ = ["AsyncSpanExporter", "MemoryExporter", "Observability", "Usage"]

# Only code-reviewed names, never dynamic labels, caller paths, messages or payloads.
_MODULES = {
    "session.create": "agentx.sessions",
    "session.enqueue": "agentx.sessions",
    "session.advance": "agentx.sessions",
    "session.control": "agentx.sessions",
    "runtime.run": "agentx.runtime",
    "runtime.task": "agentx.runtime",
    "runtime.context": "agentx.runtime",
    "runtime.model": "agentx.runtime",
    "runtime.step_review": "agentx.runtime",
    "runtime.global_review": "agentx.runtime",
    "runtime.stalled_review": "agentx.runtime",
    "runtime.tool": "agentx.runtime",
    "runtime.recall": "agentx.runtime",
    "runtime.human": "agentx.runtime",
    "memory.authorize": "agentx.memory",
    "memory.audit": "agentx.memory",
    "memory.recall": "agentx.memory",
    "memory.rank": "agentx.memory",
    "memory.trim": "agentx.memory",
    "memory.write": "agentx.memory",
    "memory.commit": "agentx.memory",
    "memory.model": "agentx.memory",
    "memory.erase": "agentx.memory",
    "research.run": "agentx.demo",
    "research.update": "agentx.research",
    "research.read": "agentx.research",
    "research.validate": "agentx.research",
    "research.commit": "agentx.research",
    "study.run": "agentx.study",
    "study.archive": "agentx.study",
    "load_context": "agentx.demo",
    "query_data": "agentx.demo",
    "calculate_metric": "agentx.demo",
    "fake_model_call": "agentx.demo",
    "validate_result": "agentx.demo",
    "fake_tool": "agentx.demo",
    "export_probe": "agentx.demo",
    "llm.generate": "agentx.llm",
    "evidence.read": "agentx.evidence",
    "evidence.validate": "agentx.evidence",
    "evidence.register": "agentx.evidence",
    "evidence.review": "agentx.evidence",
    "evidence.assess": "agentx.evidence",
    "evidence.extract": "agentx.evidence",
}
_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}
_IDS = ("research_id", "run_id", "task_id", "attempt_id", "call_id")


@dataclass(slots=True)
class Usage:
    """Optional synthetic or approved counts. Absence is not zero."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    business_decision: str | None = None
    algorithm: str | None = None
    fallback: str | None = None
    eligible: int | None = None
    filtered: int | None = None
    returned: int | None = None


@dataclass(slots=True)
class _Frame:
    span: Span | None
    ids: dict[str, int]
    epoch_offset_ns: int
    active: bool = True


def _ids(parent: _Frame | None, values: tuple[int | None, ...]) -> dict[str, int]:
    """An explicit identity starts a scope and clears all inherited lower levels."""
    inherited = parent.ids if parent else {}
    ids = {}
    for name, value in zip(_IDS, values, strict=True):
        if value is None:
            value = inherited.get(name)
        else:
            inherited = {}
        if type(value) is int and 0 < value < 1 << 63:
            ids[name] = value
    return ids


def _failure(error: BaseException) -> tuple[str, str]:
    # No repr, str, __name__, traceback, args, notes, causes or nested exceptions.
    if issubclass(type(error), asyncio.CancelledError):
        return "cancelled", "CancelledError"
    if issubclass(type(error), TimeoutError):
        return "timeout", "TimeoutError"
    if issubclass(type(error), ValueError):
        return "error", "ValueError"
    if issubclass(type(error), RuntimeError):
        return "error", "RuntimeError"
    return "error", "Exception"


class _LocalHandler(logging.Handler):
    """Let stream errors reach our counter, never logging.handleError's traceback."""

    def __init__(self, stream: TextIO):
        super().__init__()
        self.stream = stream

    def emit(self, record: logging.LogRecord) -> None:
        self.stream.write(record.getMessage() + "\n")
        self.stream.flush()


class Observability:
    """Use one async lifetime per instance. The caller retains ownership of its log stream."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        stream: TextIO | None = None,
        exporter: AsyncSpanExporter | None = None,
    ):
        self._settings = settings if settings is not None else load_settings()
        self._stream = stream
        self._exporter = exporter
        self._current: ContextVar[_Frame | None] = ContextVar("agentx.frame", default=None)
        self._logger: logging.Logger | None = None
        self._tracing: Tracing | None = None
        self._delivery: Delivery | None = None
        self._entries = 0
        self._closed = False
        self._close_finished = asyncio.Event()
        self.stats = Diagnostics()

    def start(self) -> Observability:
        if self._closed or self._logger is not None or not self._settings.observability_enabled:
            return self
        if self._exporter is not None:
            # Awaiting a synchronous exporter would still call it on the business loop.
            if all(
                inspect.iscoroutinefunction(getattr(self._exporter, method, None))
                for method in ("export", "shutdown")
            ):
                self._delivery = Delivery(self._exporter, self._settings, self.stats)
            else:
                self.stats.export_errors += 1
        # A private Logger avoids the global registry and inherited handlers.
        self._logger = logging.Logger("agentx", _LEVELS[self._settings.log_level])
        self._logger.propagate = False
        self._logger.addHandler(
            _LocalHandler(sys.stderr if self._stream is None else self._stream)
        )
        try:
            self._tracing = Tracing(self._delivery)
        except Exception:
            self.stats.trace_errors += 1
        return self

    async def __aenter__(self) -> Observability:
        self.start()
        self._entries += 1
        return self

    async def __aexit__(self, *exc_info) -> None:
        self._entries -= 1
        if not self._entries:
            await self.close()

    async def close(self) -> None:
        if self._closed:
            # Cancelling a follower only cancels its own wait.
            await self._close_finished.wait()
            return
        self._closed = True
        try:
            if self._logger is not None:
                for handler in self._logger.handlers[:]:
                    self._logger.removeHandler(handler)
                    handler.close()
            if self._tracing is not None:
                try:
                    self._tracing.shutdown()
                except Exception:
                    self.stats.trace_errors += 1
            if self._delivery is not None:
                await self._delivery.close()
        finally:
            self._close_finished.set()

    @contextmanager
    def span(
        self,
        operation: str,
        *,
        research_id: int | None = None,
        run_id: int | None = None,
        task_id: int | None = None,
        attempt_id: int | None = None,
        call_id: int | None = None,
        retry_of: int | None = None,
    ) -> Iterator[Usage]:
        usage = Usage()
        if self._closed or self._logger is None:
            yield usage
            return

        if type(operation) is not str or len(operation) > 64 or operation not in _MODULES:
            operation = "other"
        parent = self._current.get()
        # A spawned task can retain a copy of a context after its scope has ended.
        if parent is not None and not parent.active:
            parent = None
        ids = _ids(parent, (research_id, run_id, task_id, attempt_id, call_id))
        fields = {"module": _MODULES.get(operation, "agentx"), **ids}
        if type(retry_of) is int and 0 < retry_of < 1 << 63:
            fields["retry_of"] = retry_of

        # Sample wall time once per active tree. Independent wall-clock adjustments
        # must not shift a nested span relative to its parent or siblings.
        before = time.monotonic_ns()
        offset = parent.epoch_offset_ns if parent else time.time_ns() - before
        started_ns = before + offset
        frame = _Frame(None, ids, offset)
        if self._tracing is not None:
            try:
                frame.span = self._tracing.start(
                    operation, parent.span if parent else None, started_ns
                )
            except Exception:
                self.stats.trace_errors += 1

        token = self._current.set(frame)
        result = "ok"
        try:
            yield usage
        except BaseException as error:
            result, fields["error_type"] = _failure(error)
            raise
        finally:
            frame.active = False
            self._current.reset(token)
            if not self._closed:
                elapsed_ns = time.monotonic_ns() - before
                fields["result"] = result
                fields["duration_ms"] = round(elapsed_ns / 1_000_000, 3)
                for name in ("input_tokens", "output_tokens"):
                    count = getattr(usage, name, None)
                    if type(count) is int and 0 <= count < 1 << 31:
                        fields[name] = count
                decision = getattr(usage, "business_decision", None)
                if (
                    operation.startswith("evidence.")
                    and type(decision) is str
                    and decision
                    in (
                        "accepted",
                        "rejected",
                        "insufficient",
                        "irrelevant",
                        "mixed",
                        "no_candidates",
                        "duplicate",
                    )
                ):
                    fields["business_decision"] = decision
                if operation == "memory.recall":
                    for name in ("eligible", "filtered", "returned"):
                        count = getattr(usage, name, None)
                        if type(count) is int and 0 <= count < 1 << 31:
                            fields[name] = count
                    algorithm = getattr(usage, "algorithm", None)
                    if type(algorithm) is str and algorithm in (
                        "rules-v1",
                        "baseline-v1",
                        "bm25-v1",
                        "embedding-v1",
                        "hybrid-v1",
                    ):
                        fields["algorithm"] = algorithm
                    fallback = getattr(usage, "fallback", None)
                    if type(fallback) is str and fallback in (
                        "unknown_ranker",
                        "invalid_scores",
                        "missing_dependency",
                        "scoring_error",
                    ):
                        fields["fallback"] = fallback
                self._finish(operation, frame.span, fields, started_ns + elapsed_ns)

    def _finish(self, operation: str, span: Span | None, fields: dict, ended_ns: int) -> None:
        trace_id = span_id = None
        if span is not None:
            try:
                context = span.get_span_context()
                trace_id = f"{context.trace_id:032x}"
                span_id = f"{context.span_id:016x}"
                self._tracing.finish(span, fields, ended_ns)
            except Exception:
                self.stats.trace_errors += 1

        level = {"ok": "INFO", "cancelled": "WARNING"}.get(fields["result"], "ERROR")
        if _LEVELS[level] < self._logger.level:
            return
        try:
            record = {
                "time": datetime.fromtimestamp(ended_ns / 1e9, UTC).isoformat(),
                "level": level,
                "operation": operation,
                "trace_id": trace_id,
                "span_id": span_id,
                **fields,
            }
            # Host LogRecord factories can enrich arbitrary messages with sensitive context.
            payload = json.dumps(record, separators=(",", ":"))
            self._logger.handle(
                logging.LogRecord("agentx", _LEVELS[level], "", 0, payload, (), None)
            )
        except (Exception, asyncio.CancelledError):
            self.stats.log_errors += 1
