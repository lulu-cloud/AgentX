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


class _Deadline:
    """One timer per adapter call. Never cancel a request twice during async cleanup."""

    def __init__(self, task: asyncio.Task, when: float):
        self._task = task
        self._baseline = task.cancelling()
        self._timer = task.get_loop().call_at(when, self._expire, context=Context())
        self.expired = False

    def shorten(self, when: float) -> None:
        # The timer may have fired while the request is still releasing resources.
        if self._timer is not None and self._timer.when() > when:
            self._timer.cancel()
            self._timer = self._task.get_loop().call_at(when, self._expire, context=Context())

    def _expire(self) -> None:
        self._timer = None
        if self._task.cancelling() <= self._baseline:
            self.expired = self._task.cancel()

    def finish(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        if self.expired:
            # Only consume the cancellation issued here. The next operation shares
            # this worker, but it must not inherit a timeout from this request.
            self._task.uncancel()


class Delivery:
    def __init__(self, exporter: AsyncSpanExporter, settings: Settings, stats: Diagnostics):
        self._exporter = exporter
        self._stats = stats
        self._timeout = settings.trace_export_timeout_ms / 1000
        self._close_timeout = settings.trace_close_timeout_ms / 1000
        self._queue: deque[ReadableSpan] = deque(maxlen=settings.trace_queue_capacity)
        self._wake = asyncio.Event()
        self._closing = False
        self._drain_until = float("inf")
        self._active: _Deadline | None = None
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
        request_until = self._loop.time() + self._timeout
        budget = _Deadline(self._worker, min(request_until, self._drain_until))
        self._active = budget
        success = timed_out = False
        try:
            success = await self._exporter.export((span,))
        except TimeoutError:
            timed_out = True
        except (asyncio.CancelledError, Exception):
            # The deadline and the adapter can both raise CancelledError. Check the
            # outstanding cancellation count after removing our own request below.
            pass
        finally:
            budget.finish()
            self._active = None
        # In 3.12, a cancellation requested just before return can still be pending
        # even when cancelling() is zero. Deliver it before the next call or shutdown.
        try:
            await asyncio.sleep(0)
            if self._worker.cancelling():
                raise asyncio.CancelledError
        except asyncio.CancelledError:
            self._stats.dropped += 1
            raise
        if budget.expired and self._drain_until <= request_until:
            self._stats.close_errors += 1
            self._stats.dropped += 1
        elif budget.expired or timed_out:
            self._stats.export_timeouts += 1
        elif success is True:
            self._stats.exported += 1
        else:
            self._stats.export_errors += 1

    def _drop_tail(self) -> None:
        self._stats.dropped += len(self._queue)
        self._queue.clear()

    async def _run(self) -> None:
        try:
            while True:
                if self._queue:
                    if self._loop.time() >= self._drain_until:
                        self._stats.close_errors += 1
                        return
                    await self._send(self._queue.popleft())
                elif self._closing:
                    return
                else:
                    self._wake.clear()
                    await self._wake.wait()
        finally:
            # A self-cancelling adapter may end the consumer before the owner closes.
            self._closing = True
            self._drop_tail()
            stop = self._shutdown_deadline
            if stop is None:
                stop = self._loop.time() + self._close_timeout * 0.8
            budget = _Deadline(self._worker, stop)
            try:
                await self._exporter.shutdown()
            except (asyncio.CancelledError, Exception):
                self._stats.close_errors += 1
            else:
                if budget.expired:
                    self._stats.close_errors += 1
            finally:
                budget.finish()

    async def close(self) -> None:
        """Use one absolute deadline. Reserve time for shutdown and its async cleanup."""
        start = self._loop.time()
        self._drain_until = start + self._close_timeout * 0.6
        self._shutdown_deadline = start + self._close_timeout * 0.8
        deadline = start + self._close_timeout
        self._closing = True
        if self._active is not None:
            self._active.shorten(self._drain_until)
        self._wake.set()
        cancelled = None
        for until in (self._drain_until, deadline):
            while not self._worker.done() and (remaining := until - self._loop.time()) > 0:
                try:
                    await asyncio.wait({self._worker}, timeout=remaining)
                except asyncio.CancelledError as exc:
                    # Preserve the caller's cancellation without passing it to the
                    # shared cleanup or giving the next waiter a fresh time budget.
                    cancelled = exc
            if self._worker.done():
                break
            if self._queue:
                self._stats.close_errors += 1
                self._drop_tail()
        if not self._worker.done():
            # A foreign coroutine can suppress cancellation. Stop waiting at the limit.
            self._stats.close_errors += 1
        if cancelled is not None:
            raise cancelled
