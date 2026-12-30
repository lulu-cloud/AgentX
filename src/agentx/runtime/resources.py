"""Process admission for a host sharing one event loop. No database or chat dependencies."""

import asyncio
import inspect
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic

from agentx.runtime.contracts import _number, _text

type Observer = Callable[[str, str], None]
type RunKey = tuple[str, int]


class QueueExpired(Exception):
    """Time to obtain a permit ran out. Check the authoritative deadline."""


class QueueCancelled(Exception):
    """The host observed a terminal run while this invocation was in a queue."""


class WaitGroup:
    """All queues of one recovery pass, registered before its first suspended read.

    Cancellation or lost ownership also covers late arrivals with a stale snapshot.
    Never interrupt adapters already sent, which may still settle their usage.
    """

    def __init__(self):
        self.pending: set[asyncio.Future[bool]] = set()
        self.stopped: type[Exception] | None = None

    def stop(self, reason=QueueCancelled):
        self.stopped = reason
        for future in self.pending:
            if not future.done():
                future.set_result(False)

    def check(self):
        if self.stopped is not None:
            raise self.stopped("queue interrupted")


class _Gate:
    """A counting semaphore with FIFO handoff to the oldest *eligible* waiter.

    Only the run gate has a user quota. Taking two separate semaphores could leave
    a run permit idle behind an already saturated user. All accounting and handoff
    are synchronous on the same loop, including a grant racing with Task.cancel().
    """

    def __init__(self, kind: str, limit: int, observe: Observer | None, per_user=0):
        _number(limit)
        self.kind, self.limit, self.observe = kind, limit, observe
        self.per_user = per_user
        self.held: dict[str, int] = {}
        self.user_peak = 0
        self.pending: dict[asyncio.Future[bool], str] = {}
        self.active = self.peak = self.admitted = self.queued = 0
        self.wait_s = self.max_wait_s = 0.0

    def snapshot(self):
        return dict(
            limit=self.limit,
            active=self.active,
            peak=self.peak,
            admitted=self.admitted,
            waiting=len(self.pending),
            queued=self.queued,
            wait_s=self.wait_s,
            max_wait_s=self.max_wait_s,
        )

    def event(self, status: str):
        if self.observe is not None:
            try:
                result = self.observe(self.kind, status)
                if inspect.iscoroutine(result):
                    result.close()
            except (Exception, asyncio.CancelledError):
                pass  # Observers are diagnostic and cannot decide admission.

    def available(self, user: str):
        return self.active < self.limit and (
            not self.per_user or self.held.get(user, 0) < self.per_user
        )

    def _take(self, user: str):
        self.active += 1
        self.peak = max(self.peak, self.active)
        if self.per_user:
            self.held[user] = self.held.get(user, 0) + 1
            self.user_peak = max(self.user_peak, self.held[user])

    def drop(self, user: str):
        self.active -= 1
        if self.per_user:
            self.held[user] -= 1
            if not self.held[user]:
                del self.held[user]
        for future, other in self.pending.items():
            if not future.done() and self.available(other):
                break
        else:
            return
        del self.pending[future]
        self._take(other)  # A newcomer cannot steal the handoff.
        future.set_result(True)

    async def acquire(self, user: str, group: WaitGroup | None, remaining: float | None):
        if group is not None:
            group.check()
        if self.available(user):
            self._take(user)
            waited = False
        else:
            waited = True
            start = monotonic()
            future = asyncio.get_running_loop().create_future()
            self.pending[future] = user
            if group is not None:
                group.pending.add(future)
            self.queued += 1
            try:
                self.event("queued")
                try:
                    async with asyncio.timeout(remaining):
                        await future
                        if group is not None:
                            group.check()
                except TimeoutError:
                    raise QueueExpired from None
                delay = monotonic() - start
                if remaining is not None and delay >= remaining:
                    raise QueueExpired
            except BaseException:
                self.pending.pop(future, None)
                if future.done() and not future.cancelled() and future.result():
                    self.drop(user)  # Granted but not yet observed by the waiting task.
                self.event("cancelled")
                raise
            finally:
                if group is not None:
                    group.pending.discard(future)
            self.wait_s += delay
            self.max_wait_s = max(self.max_wait_s, delay)
        self.admitted += 1
        self.event("admitted")
        return waited


@dataclass(frozen=True, slots=True)
class Permit:
    gate: _Gate
    user: str
    group: WaitGroup | None
    timeout: float | None

    async def acquire(self):
        return await self.gate.acquire(self.user, self.group, self.timeout)

    def release(self):
        self.gate.drop(self.user)
        self.gate.event("released")

    __aenter__ = acquire

    async def __aexit__(self, *exc):
        self.release()


class Resources:
    """Inject one instance across all trusted hosts in a process on one asyncio loop.

    snapshot() contains only aggregate counters. wait_s sums successful queue delays
    in seconds, queued includes abandoned attempts. Peak permit counts include reserved
    handoffs and the checks around a call, so measure actual I/O separately.
    on_change(kind, event) executes synchronously in the requesting coroutine's context.
    A kind is runs/tasks/models/tools, with events queued/admitted/released/cancelled.
    Use a unique trusted scope for each durable partition sharing these gates.
    """

    def __init__(
        self,
        *,
        max_runs: int = 8,
        max_tasks: int = 16,
        max_models: int = 4,
        max_tools: int = 8,
        per_user: int | None = None,
        on_change: Observer | None = None,
    ):
        per_user = max_runs if per_user is None else per_user
        _number(per_user)
        if on_change is not None and (
            not callable(on_change) or inspect.iscoroutinefunction(on_change)
        ):
            raise ValueError("synchronous observer required")
        self._loop = None
        self._groups: dict[RunKey, set[WaitGroup]] = {}
        self._gates = {
            "runs": _Gate("runs", max_runs, on_change, per_user),
            "tasks": _Gate("tasks", max_tasks, on_change),
            "models": _Gate("models", max_models, on_change),
            "tools": _Gate("tools", max_tools, on_change),
        }

    def snapshot(self):
        runs = self._gates["runs"]
        return {key: gate.snapshot() for key, gate in self._gates.items()} | {
            "per_user": dict(limit=runs.per_user, peak=runs.user_peak)
        }

    def bind(self):
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("one event loop required")

    def _available(self, user: str):
        return self._gates["runs"].available(user)

    def _permit(self, kind: str, *, user="", group=None, timeout=None):
        self.bind()
        return Permit(self._gates[kind], user, group, timeout)

    @contextmanager
    def _register(self, key: RunKey):
        self.bind()
        group = WaitGroup()
        pending = self._groups.setdefault(key, set())
        pending.add(group)
        try:
            yield group
        finally:
            pending.remove(group)
            if not pending:
                del self._groups[key]

    def _cancel(self, key: RunKey):
        self.bind()
        for group in self._groups.get(key, ()):
            group.stop()


def configured(resources, resource_user, max_runs, max_tasks, max_tools) -> Resources:
    if resource_user is not None:
        _text(resource_user)
    if resources is not None:
        if type(resources) is not Resources:
            raise ValueError("invalid resources")
        if any(n is not None for n in (max_runs, max_tasks, max_tools)):
            raise ValueError("choose shared resources or instance limits")
        return resources
    # Original 5A/5B gateways had no separate model cap beyond runnable tasks.
    tasks = 4 if max_tasks is None else max_tasks
    return Resources(
        max_runs=1 if max_runs is None else max_runs,
        max_tasks=tasks,
        max_models=tasks,
        max_tools=4 if max_tools is None else max_tools,
    )
