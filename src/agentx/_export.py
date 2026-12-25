"""One bounded, serial asyncio consumer for completed OpenTelemetry spans."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from contextvars import Context
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from agentx.config import Settings

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan


class AsyncSpanExporter(Protocol):
    """Trusted, nonblocking, cancellation-cooperative adapters. No implicit retries."""

    async def export(self, spans: Sequence[ReadableSpan]) -> bool: ...

    async def shutdown(self) -> None: ...


class MemoryExporter:
    """Bounded local inspection. Keep the most recent spans even after shutdown."""

    def __init__(self, capacity: int = 64) -> None:
        if type(capacity) is not int or not 1 <= capacity <= 4096:
            raise ValueError("Invalid memory capacity")
        self._spans: deque[ReadableSpan] = deque(maxlen=capacity)
        self.closed = False
        self.evicted = 0

    @property
    def spans(self) -> tuple[ReadableSpan, ...]:
        return tuple(self._spans)

    async def export(self, spans: Sequence[ReadableSpan]) -> bool:
        if self.closed:
            return False
        for span in spans:
            self.evicted += len(self._spans) == self._spans.maxlen
            self._spans.append(span)
        return True

    async def shutdown(self) -> None:
        self.closed = True


@dataclass(slots=True)
class Diagnostics:
    """Local health signals only. Never use these counters as business receipts."""

    exported: int = 0
    dropped: int = 0
    export_errors: int = 0
    export_timeouts: int = 0
    close_errors: int = 0
    trace_errors: int = 0
    log_errors: int = 0


class Delivery:
    def __init__(self, exporter: AsyncSpanExporter, settings: Settings, stats: Diagnostics):
        self._exporter = exporter
        self._stats = stats
        self._timeout = settings.trace_export_timeout_ms / 1000
        self._close_timeout = settings.trace_close_timeout_ms / 1000
        self._queue: deque[ReadableSpan] = deque(maxlen=settings.trace_queue_capacity)
        self._wake = asyncio.Event()
        self._closing = self._in_shutdown = False
        self._shutdown_deadline: float | None = None
        self._loop = asyncio.get_running_loop()
        # Do not copy ambient baggage, user context, or an active business scope.
        self._worker = self._loop.create_task(
            self._run(), name="agentx.span-export", context=Context()
        )

    def offer(self, span: ReadableSpan) -> None:
        """Synchronous SDK hook. Never block, retry or call the exporter here."""
        # SDK processors can print raw exception chains if their hooks raise.
        try:
            if (
                self._closing
                or self._worker.done()
                or len(self._queue) == self._queue.maxlen
                or self._loop is not asyncio.get_running_loop()
            ):
                self._stats.dropped += 1
                return
            self._queue.append(span)
            self._wake.set()
        except Exception:
            self._stats.dropped += 1

    async def _send(self, span: ReadableSpan) -> None:
        try:
            async with asyncio.timeout(self._timeout) as budget:
                success = await self._exporter.export((span,))
            if budget.expired():
                self._stats.export_timeouts += 1
            elif success is True:
                self._stats.exported += 1
            else:
                self._stats.export_errors += 1
        except TimeoutError:
            self._stats.export_timeouts += 1
        except asyncio.CancelledError:
            if self._worker.cancelling():
                self._stats.dropped += 1
                raise
            self._stats.export_errors += 1
        except Exception:
            self._stats.export_errors += 1

    async def _run(self) -> None:
        try:
            while True:
                if self._queue:
                    await self._send(self._queue.popleft())
                elif self._closing:
                    return
                else:
                    self._wake.clear()
                    await self._wake.wait()
        finally:
            # A self-cancelling adapter may end the consumer before the owner closes.
            self._closing = True
            self._stats.dropped += len(self._queue)
            self._queue.clear()
            self._in_shutdown = True
            try:
                # Cancel slow shutdown *before* the caller's deadline. The adapter can
                # then await cleanup in finally without being cancelled a second time.
                stop = self._shutdown_deadline
                if stop is None:
                    stop = self._loop.time() + self._close_timeout * 0.8
                async with asyncio.timeout_at(stop):
                    await self._exporter.shutdown()
            except (asyncio.CancelledError, Exception):
                self._stats.close_errors += 1

    async def close(self) -> None:
        """Use one absolute deadline. Reserve time for shutdown and its async cleanup."""
        start = self._loop.time()
        drain_until = start + self._close_timeout * 0.6
        self._shutdown_deadline = start + self._close_timeout * 0.8
        deadline = start + self._close_timeout
        self._closing = True
        self._wake.set()
        cancelled = None
        for until in (drain_until, deadline):
            while not self._worker.done() and (remaining := until - self._loop.time()) > 0:
                try:
                    await asyncio.wait({self._worker}, timeout=remaining)
                except asyncio.CancelledError as exc:
                    # Preserve the caller's cancellation without passing it to the
                    # shared cleanup or giving the next waiter a fresh time budget.
                    cancelled = exc
            if self._worker.done():
                break
            if until == drain_until and not self._in_shutdown:
                self._stats.close_errors += 1
                self._stats.dropped += len(self._queue)
                self._queue.clear()
                self._worker.cancel()
        if not self._worker.done():
            # A foreign coroutine can suppress cancellation. Stop waiting at the limit.
            self._stats.close_errors += 1
        if cancelled is not None:
            raise cancelled
