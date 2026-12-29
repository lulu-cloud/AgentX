"""In-process state. Events describe changes, never authorize them."""

import asyncio
import secrets
from collections.abc import Awaitable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from itertools import count
from time import monotonic

from agentx.observability import Observability
from agentx.runtime.budget import Budget, Exhausted, Ledger
from agentx.runtime.contracts import Limits, Task, _text


async def call_once[T](operation: Awaitable[T]) -> T:
    """Deliver at most one cancellation to a cooperative adapter.

    A per-call timeout and a run cancellation may overlap. Keep the adapter
    alive through its async cleanup. Eager entry keeps the dispatch adjacent
    to the admission check, without changing the loop's task factory.
    """

    async def invoke():
        return await operation

    job = asyncio.eager_task_factory(asyncio.get_running_loop(), invoke())
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        if not job.done() and not job.cancelling():
            job.cancel()
        while not job.done():
            try:
                # Unlike gather, wait never forwards a second cancellation.
                await asyncio.wait((job,))
            except asyncio.CancelledError:
                continue
        if not job.cancelled():
            job.exception()
        raise


class Status(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING_HUMAN = "waiting_human"
    COMPLETED = "completed"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient_information"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    EXHAUSTED = "budget_exhausted"
    NO_PROGRESS = "no_progress"


ACTIVE = {Status.QUEUED, Status.RUNNING, Status.WAITING_HUMAN}


@dataclass(frozen=True, slots=True)
class Event:
    kind: str
    at: datetime
    run_id: int
    task_id: int | None
    attempt_id: int | None
    iteration: int
    budget: Budget
    call_id: int | None = None
    tool: str = ""
    fingerprint: str = ""
    request_id: int | None = None
    reason: str = ""
    elapsed_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    count: int | None = None
    input_bytes: int | None = None
    candidate_bytes: int | None = None
    retry_of: int | None = None


@dataclass(frozen=True, slots=True)
class Question:
    request_id: int
    run_id: int
    task_id: int
    attempt_id: int
    iteration: int
    kind: str
    scope: str = field(repr=False)
    budget: Budget
    question: str = field(repr=False)
    options: tuple[str, ...] = field(default=(), repr=False)
    reason: str = field(default="", repr=False)
    tool: str = ""
    arguments: str = field(default="", repr=False)
    version: str = ""
    grant: str = field(default="", repr=False)
    cost_micros: int = 0
    fingerprint: str = ""
    call_id: int | None = None


@dataclass(frozen=True, slots=True)
class TaskResult:
    key: str
    task_id: int
    attempt_id: int
    iteration: int
    status: Status
    reason: str
    answer: str = field(repr=False)
    refs: tuple[str, ...] = field(repr=False)
    started_at: datetime | None
    ended_at: datetime | None


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: int
    status: Status
    reason: str
    started_at: datetime
    ended_at: datetime | None
    budget: Budget
    tasks: tuple[TaskResult, ...]
    events: tuple[Event, ...]


def now():
    return datetime.now(UTC)


class Step:
    def __init__(self, task: Task, task_id: int, attempt_id: int):
        self.key = task.key
        self.task_id = task_id
        self.attempt_id = attempt_id
        self.iteration = 0
        self.status = Status.QUEUED
        self.reason = self.answer = ""
        self.refs = ()
        self.started = self.ended = None

    def snapshot(self):
        return TaskResult(
            self.key,
            self.task_id,
            self.attempt_id,
            self.iteration,
            self.status,
            self.reason,
            self.answer,
            self.refs,
            self.started,
            self.ended,
        )


class Run:
    def __init__(
        self,
        run_id: int,
        tasks: tuple[Task, ...],
        limits: Limits,
        operator: str,
        obs: Observability,
    ):
        self.run_id = run_id
        self.operator = operator
        self.obs = obs
        self.limits = limits
        self.ledger = Ledger(limits)
        self.started = now()
        self.deadline = monotonic() + limits.timeout_s
        self.ended = None
        self.cancelled = False
        self.driving = False
        self.status = Status.QUEUED
        self.reason = ""
        self.ids = count(1)
        self.steps = {t.key: Step(t, next(self.ids), next(self.ids)) for t in tasks}
        self.events: list[Event] = []
        self.changed = asyncio.Event()
        self.waiting: dict[int, tuple[Question, asyncio.Future, float]] = {}
        self.job: asyncio.Task
        self.emit("run.queued")

    def check(self):
        if self.cancelled or asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        if monotonic() >= self.deadline:
            raise Exhausted("time")
        self.ledger.check()

    def emit(self, kind, step=None, **fields):
        self.events.append(
            Event(
                kind,
                now(),
                self.run_id,
                step.task_id if step else None,
                step.attempt_id if step else None,
                step.iteration if step else 0,
                self.ledger.snapshot(),
                **fields,
            )
        )
        self.changed.set()

    def snapshot(self):
        status = self.status
        if status == Status.RUNNING and self.waiting:
            status = Status.WAITING_HUMAN
        return RunResult(
            self.run_id,
            status,
            self.reason,
            self.started,
            self.ended,
            self.ledger.snapshot(),
            tuple(s.snapshot() for s in self.steps.values()),
            tuple(self.events),
        )

    def finish_task(self, step: Step, status: Status, reason: str):
        if step.status not in ACTIVE:
            return
        step.status = status
        step.reason = reason
        step.ended = now()
        if status == Status.EXHAUSTED:
            self.emit("budget.exhausted", step, reason=reason)
        self.emit(f"task.{status}", step, reason=reason)

    def finish(self, status: Status, reason: str):
        if self.ended is not None:
            return
        for step in self.steps.values():
            if step.status in ACTIVE:
                self.finish_task(step, status, reason)
        self.status = status
        self.reason = reason
        self.ended = now()
        self.emit(f"run.{status}", reason=reason)

    def pending(self, operator: str) -> tuple[Question, ...]:
        if type(operator) is not str or operator != self.operator:
            raise PermissionError("operator")
        return tuple(
            q
            for q, future, end in self.waiting.values()
            if not self.cancelled and not future.done() and monotonic() < end
        )

    def respond(
        self, request_id: int, operator: str, approved: bool | None, answer: str | None
    ):
        questions = self.pending(operator)
        if type(request_id) is not int or not any(
            q.request_id == request_id for q in questions
        ):
            raise ValueError("not pending")
        question, future, _ = self.waiting[request_id]
        if question.kind == "approval":
            if type(approved) is not bool or answer is not None:
                raise ValueError("boolean decision required")
            future.set_result(approved)
        else:
            if approved is not None:
                raise ValueError("only clarification allowed")
            _text(answer, 4096)
            future.set_result(answer)

    async def ask(self, step: Step, task: Task, kind: str, **fields):
        self.check()
        self.ledger.question()
        rid = secrets.randbits(63) or 1
        question = Question(
            rid,
            self.run_id,
            step.task_id,
            step.attempt_id,
            step.iteration,
            kind,
            task.scope,
            self.ledger.snapshot(),
            **fields,
        )
        future = asyncio.get_running_loop().create_future()
        end = min(self.deadline, monotonic() + self.limits.human_timeout_s)
        self.waiting[rid] = (question, future, end)
        step.status = Status.WAITING_HUMAN
        ids = dict(
            request_id=rid,
            call_id=question.call_id,
            tool=question.tool,
            fingerprint=question.fingerprint,
        )
        self.emit("human.requested", step, reason=kind, **ids)
        try:
            with self.obs.span("runtime.human", call_id=question.call_id):
                async with asyncio.timeout(end - monotonic()):
                    result = await future
                    self.check()
                    if monotonic() >= end:
                        raise TimeoutError
            outcome = (
                "answered" if kind == "clarification" else "approved" if result else "denied"
            )
            self.emit("human.responded", step, reason=outcome, **ids)
            return result
        except TimeoutError:
            self.emit("human.expired", step, reason=kind, **ids)
            raise Exhausted("human_timeout") from None
        except asyncio.CancelledError:
            self.emit("human.cancelled", step, reason=kind, **ids)
            raise
        finally:
            step.status = Status.RUNNING
            self.waiting.pop(rid)
            future.cancel()
