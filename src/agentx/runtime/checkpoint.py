"""Versioned, bounded recovery state. No Python object graph, prompts or trace replay."""

from dataclasses import asdict, replace
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from agentx.llm import Reply, fingerprint
from agentx.runtime.assessment import Round, consistent
from agentx.runtime.budget import Exhausted, Ledger
from agentx.runtime.contracts import Call, Limits
from agentx.runtime.planning.records import Journal
from agentx.runtime.receipts import Ticket
from agentx.runtime.routing import PLANNING_ROLES, Destination, Role
from agentx.runtime.store import InvalidCheckpoint

type Stop = Literal[
    "completed",
    "partial",
    "insufficient_information",
    "no_progress",
    "cancelled",
    "blocked",
    "budget_exhausted",
    "failed",
    "manual_review",
]
type Phase = Literal["queued", "running", "waiting_human", "waiting_receipt"] | Stop
OPEN = {"queued", "running", "waiting_human", "waiting_receipt"}


class Busy(RuntimeError):
    """The caller does not own this run generation."""


class _Data(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )


class Invocation(_Data):
    call_id: PositiveInt
    task_id: PositiveInt
    attempt_id: PositiveInt
    iteration: PositiveInt
    kind: Literal["model", "tool"]
    name: str
    role: Role | None = Field(default=None, exclude_if=lambda value: value is None)
    operation: str
    fingerprint: str
    retry_of: PositiveInt | None = None
    stage: Literal["prepared", "released", "sent", "unknown", "received", "applied"] = (
        "prepared"
    )
    created_us: int
    sent_us: int = 0
    received_us: int = 0
    review_us: int
    reserved_tokens: int = 0
    reserved_micros: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    metered_us: int = 0
    error: str = ""
    result: dict | None = Field(default=None, repr=False)
    result_digest: str = ""
    late_digest: str = ""
    # External proof may differ from an internal refusal (timeout, permission, size).
    receipt_digest: str = ""
    result_refs: list[str] = Field(default_factory=list, repr=False)
    review_target: str = Field(default="", exclude_if=lambda value: not value)

    def ticket(self, run_id: int) -> Ticket:
        return Ticket(
            run_id,
            self.task_id,
            self.attempt_id,
            self.call_id,
            self.kind,
            self.name,
            self.operation,
            self.fingerprint,
        )

    @property
    def owed(self):
        return (self.stage in ("sent", "unknown") and not self.late_digest) or (
            self.kind == "model" and bool(self.sent_us) and not self.metered_us
        )


class Proposal(_Data):
    """An already validated or rejected member of a single model-proposed batch."""

    index: int
    call: Call = Field(repr=False)
    call_id: PositiveInt
    name: str
    key: str
    status: str
    revision: str = ""
    retries: int = 0
    retry_of: PositiveInt | None = None
    items: list[dict] = Field(default_factory=list, repr=False)


class Interaction(_Data):
    run_id: PositiveInt
    request_id: PositiveInt
    task_id: PositiveInt
    attempt_id: PositiveInt
    iteration: PositiveInt
    kind: Literal["approval", "clarification"]
    scope: str
    created_us: int
    expires_us: int
    question: str = Field(repr=False)
    options: list[str] = Field(default_factory=list, repr=False)
    reason: str = Field(default="", repr=False)
    tool: str = ""
    version: str = ""
    arguments: str = Field(default="", repr=False)
    cost_micros: int = 0
    operation: str = ""
    fingerprint: str = ""
    binding: str
    grant: str = Field(default="", repr=False)
    status: Literal["pending", "answered", "consumed", "expired", "cancelled"] = "pending"
    responded_us: int = 0
    responded_by: str = Field(default="", repr=False)
    approved: bool | None = None
    answer: str | None = Field(default=None, repr=False)
    consumed_us: int = 0
    call_id: PositiveInt | None = None


class TaskState(_Data):
    task_id: PositiveInt
    attempt_id: PositiveInt
    # The plan contains only constructor data and flags for host callbacks.
    plan: dict = Field(repr=False)
    status: Phase = "queued"
    reason: str = ""
    started_us: int = 0
    ended_us: int = 0
    iteration: int = 0
    recovery: str = ""
    work: dict | None = Field(default=None, repr=False)
    visible: dict[str, str] = Field(default_factory=dict, repr=False)
    current: PositiveInt | None = None
    question: PositiveInt | None = None
    proposals: list[Proposal] = Field(default_factory=list, repr=False)
    answer: str = Field(default="", repr=False)
    refs: list[str] = Field(default_factory=list, repr=False)
    result_call: PositiveInt | None = None
    reviews: list[Round] = Field(
        default_factory=list, repr=False, exclude_if=lambda rows: not rows
    )

    def finish(self, status: Stop, reason: str, now: int):
        self.status, self.reason, self.ended_us = status, reason, now

    def ready(self):
        return next((p for p in self.proposals if p.status == "ready"), None)


class Checkpoint(_Data):
    format_version: Literal["agentx.run/1", "agentx.run/2"]
    scope: str
    run_id: PositiveInt
    binding: str
    adapter: str
    routes: dict[Role, Destination] = Field(default_factory=dict, exclude_if=lambda v: not v)
    limits: dict
    created_us: int
    deadline_us: int
    reconcile_us: int
    status: Phase = "queued"
    reason: str = ""
    ended_us: int = 0
    epoch: int = 0
    lease_until_us: int = 0
    sequence: int
    checkpoint: str = "run.created"
    revision: int = 1
    active: bool = True
    unsettled: bool = False
    frozen: bool = False
    tasks: list[TaskState]
    planning: Journal | None = Field(default=None, exclude_if=lambda v: v is None, repr=False)
    retired: TaskState | None = Field(default=None, exclude_if=lambda v: v is None, repr=False)
    calls: list[Invocation] = Field(default_factory=list)
    humans: list[Interaction] = Field(default_factory=list)

    def allocate(self) -> int:
        self.sequence += 1
        return self.sequence

    @property
    def authority(self):
        """Keep old tickets stable. Bind execution tickets to the accepted V1."""
        return self.planning.approval.digest if self.retired else self.binding

    def task(self, task_id: int) -> TaskState:
        if self.retired and task_id == self.retired.task_id:
            return self.retired
        return next(t for t in self.tasks if t.task_id == task_id)

    def invocation(self, call_id: int) -> Invocation:
        return next(c for c in self.calls if c.call_id == call_id)

    def interaction(self, request_id: int) -> Interaction:
        try:
            return next(q for q in self.humans if q.request_id == request_id)
        except StopIteration:
            raise ValueError("not pending") from None

    def mark(self, label: str):
        self.revision += 1
        self.checkpoint = label
        self.unsettled = any(c.owed for c in self.calls)
        self.active = self.status in OPEN

    def operation(self, task: TaskState, index: int | None):
        # A new transport attempt gets a new call id, not a new business operation.
        return fingerprint(
            [
                self.scope,
                self.run_id,
                *([self.authority] if self.retired else []),
                task.task_id,
                task.attempt_id,
                task.iteration + int(index is None),
                index,
            ]
        )

    def owned(self, epoch: int, now: int):
        if self.epoch != epoch or self.lease_until_us <= now or not self.active:
            raise Busy("no current lease")

    def ledger(self) -> Ledger:
        """Fold one row per invocation. There is no second mutable budget counter."""
        ledger = Ledger(Limits(**self.limits))
        ledger.questions = len(self.humans)
        ledger.frozen = self.frozen
        for c in self.calls:
            if c.stage == "released":
                continue
            if c.kind == "tool":
                # A prepared fixed fee is held, not yet earned. Both reduce availability.
                ledger.cost += c.reserved_micros
                ledger.tools += 1
                ledger.retries += int(c.retry_of is not None)
                continue
            ledger.iterations += 1
            ledger.calls += 1
            ledger.pending.add(c.call_id)
            if c.role and self.routes[c.role].subscription:
                ledger.subscriptions.add(c.call_id)
            if c.metered_us:
                try:
                    ledger.settle(c.call_id, Reply("", None, c.input_tokens, c.output_tokens))
                except Exhausted:
                    ledger.frozen = True
        return ledger

    def budget(self):
        snapshot = self.ledger().snapshot()
        held = sum(
            c.reserved_micros for c in self.calls if c.kind == "tool" and c.stage == "prepared"
        )
        return replace(
            snapshot,
            cost_micros=snapshot.cost_micros - held,
            held_micros=snapshot.held_micros + held,
        )

    def view(self, now: int):
        """Operational data only. Candidate content requires separate authorization."""
        limits = Limits(**self.limits)
        calls = []
        budget = asdict(self.budget())
        unpriced = []
        for c in self.calls:
            row = c.model_dump(exclude={"result", "result_refs"})
            row["metered"] = bool(c.metered_us)
            row["reconciliation"] = (
                "manual" if c.owed and c.review_us <= now else "pending" if c.owed else "clear"
            )
            dest = self.routes[c.role] if c.role else None
            if dest:
                row.update(requested_model=dest.model, subscription=dest.subscription)
                if dest.subscription and c.sent_us:
                    unpriced.append(c.call_id)
            if c.kind == "tool":
                row["cost_micros"] = c.reserved_micros if c.sent_us else 0
            else:
                row["cost_micros"] = (
                    c.input_tokens * limits.input_micros
                    + c.output_tokens * limits.output_micros
                    if c.metered_us and not (dest and dest.subscription)
                    else None
                )
            calls.append(row)
        if self.routes:
            budget.update(known_cost_micros=budget["cost_micros"], unpriced_calls=unpriced)
            if unpriced or budget["unanswered_calls"]:
                budget["cost_micros"] = None
        return {
            **self.model_dump(
                exclude={
                    "tasks",
                    "planning",
                    "retired",
                    "calls",
                    "humans",
                    "binding",
                    "scope",
                    "limits",
                    "adapter",
                    "routes",
                }
            ),
            **({"planning": self.planning.status()} if self.planning else {}),
            "tasks": [
                t.model_dump(
                    exclude={
                        "plan",
                        "work",
                        "proposals",
                        "visible",
                        "answer",
                        "refs",
                        "reviews",
                    }
                )
                for t in self.tasks
            ],
            "calls": calls,
            "humans": [
                q.model_dump(
                    include={
                        "request_id",
                        "task_id",
                        "attempt_id",
                        "kind",
                        "status",
                        "created_us",
                        "expires_us",
                        "responded_us",
                        "consumed_us",
                        "call_id",
                    }
                )
                for q in self.humans
            ],
            "budget": budget,
        }

    def detach(self, task: TaskState):
        """Prepared is the only positive proof of non-dispatch in this protocol."""
        if not task.current:
            return
        c = self.invocation(task.current)
        if c.stage == "prepared":
            c.stage, task.current = "released", None
            task.recovery = "not_sent"
        elif c.stage == "sent":
            c.stage, task.status = "unknown", "waiting_receipt"
            task.recovery = "check_receipt"
        elif c.stage == "received":
            task.recovery = "reuse_receipt"

    def close_task(self, t: TaskState, status: Stop, reason: str, now: int):
        self.detach(t)
        if t.current and (call := self.invocation(t.current)).stage == "unknown":
            # On closure there is no body left to consume. A proof obtained
            # before cancellation is as good as one obtained afterwards. The
            # separate metering liability remains until the usage is known.
            call.late_digest = call.receipt_digest
        if t.question:
            q = self.interaction(t.question)
            q.status = "expired" if now >= q.expires_us else "cancelled"
            t.question = None
        t.finish(status, reason, now)

    def close(self, status: Stop, reason: str, now: int):
        if not self.active:
            return
        for t in self.tasks:
            if t.status in OPEN:
                self.close_task(t, status, reason, now)
        self.status, self.reason, self.ended_us = status, reason, now
        self.lease_until_us = 0
        self.mark("run." + status)

    def check_time(self, now: int):
        if not self.active:
            return
        if self.frozen:
            self.close("budget_exhausted", "overspend", now)
        elif any(
            c.stage == "unknown" and not c.late_digest and now >= c.review_us
            for c in self.calls
        ):
            self.close("manual_review", "unconfirmed_dispatch", now)
        elif now >= self.deadline_us:
            self.close("budget_exhausted", "time", now)

    @classmethod
    def load(cls, raw: dict, scope: str, run_id: int):
        try:
            state = cls.model_validate(raw)
            if (
                state.scope == scope
                and state.run_id == run_id
                and state.model_dump() == raw
                and state.consistent()
            ):
                return state
        except Exception:
            pass
        raise InvalidCheckpoint("incompatible run checkpoint")

    def consistent(self):
        """Reject incomplete/mislinked snapshots rather than inventing missing progress."""
        ledger = self.ledger()
        limits = ledger.limits
        if (
            not self.tasks
            or (self.format_version == "agentx.run/2") != bool(self.planning)
            or (self.planning is None and self.retired is not None)
            or (
                self.planning
                and (
                    set(self.routes) != set(get_args(Role))
                    or not self.planning.consistent(self)
                )
            )
            or (
                not self.planning
                and self.routes
                and set(self.routes)
                not in (set(get_args(Role)), set(get_args(Role)) - PLANNING_ROLES)
            )
            or self.limits != asdict(limits)
            or self.deadline_us != self.created_us + micros(limits.timeout_s)
            or self.active != (self.status in OPEN)
            or self.active == bool(self.ended_us)
            or self.unsettled != any(c.owed for c in self.calls)
            or ledger.calls > limits.max_calls
            or ledger.iterations > limits.max_iterations
            or ledger.tools > limits.max_tools
            or ledger.retries > limits.max_retries
            or ledger.questions > limits.max_questions
            or self.frozen != ledger.frozen
            or (
                not self.frozen
                and (
                    self.budget().remaining_tokens < 0
                    or (self.budget().remaining_micros or 0) < 0
                )
            )
        ):
            return False
        steps = [*self.tasks, self.retired] if self.retired else self.tasks
        ids = [i for t in steps for i in (t.task_id, t.attempt_id)]
        ids.extend(c.call_id for c in self.calls)
        if len({q.request_id for q in self.humans}) != len(self.humans):
            return False
        if len(set(ids)) != len(ids) or max(ids) > self.sequence:
            return False
        for c in self.calls:
            t = self.task(c.task_id)
            expected = ledger.ceiling
            if self.routes and c.kind == "model":
                role = (
                    next((r.level for r in t.reviews if r.target == c.review_target), None)
                    if c.review_target
                    else "executor"
                )
                if self.planning and c.task_id == 1:
                    role = c.role  # independently derived by Journal.consistent
                if not role or c.role != role or c.name != self.routes[role].name:
                    return False
                if self.routes[role].subscription:
                    expected = 0
            elif c.role:
                return False
            if (
                t.attempt_id != c.attempt_id
                or bool(c.sent_us) != (c.stage not in ("prepared", "released"))
                or bool(c.received_us) != (c.stage in ("received", "applied"))
                or (c.stage in ("prepared", "sent", "unknown", "received"))
                != (t.current == c.call_id)
                or (c.stage == "received") != (c.result is not None)
                or (c.result is not None and fingerprint(c.result) != c.result_digest)
                or (
                    c.late_digest
                    and (
                        c.stage != "unknown"
                        or not t.ended_us
                        or c.late_digest != c.receipt_digest
                    )
                )
                or (not c.sent_us and c.metered_us)
                or (
                    c.kind == "model"
                    and (
                        c.reserved_tokens != limits.call_tokens
                        or c.reserved_micros != expected
                        or (
                            not c.metered_us
                            and (c.input_tokens is not None or c.output_tokens is not None)
                        )
                    )
                )
                or c.reserved_micros < 0
            ):
                return False
        for q in self.humans:
            t = self.task(q.task_id)
            if (
                q.run_id != self.run_id
                or t.attempt_id != q.attempt_id
                or self.binding != q.binding
                or q.scope != t.plan["scope"]
                or q.expires_us
                != min(self.deadline_us, q.created_us + micros(limits.human_timeout_s))
                or (
                    q.status in ("answered", "consumed")
                    and (
                        not q.responded_us
                        or not q.responded_by
                        or (q.kind == "approval") != (q.approved is not None)
                        or (q.kind == "clarification") != (q.answer is not None)
                    )
                )
                or (
                    q.call_id is not None
                    and (
                        q.status != "consumed"
                        or q.approved is not True
                        or self.invocation(q.call_id).operation != q.operation
                        or self.invocation(q.call_id).fingerprint != q.fingerprint
                    )
                )
                or (q.status in ("pending", "answered")) != (t.question == q.request_id)
                or (q.status == "consumed") != bool(q.consumed_us)
                or (q.responded_us and not q.created_us <= q.responded_us < q.expires_us)
                or (q.consumed_us and not q.responded_us <= q.consumed_us < q.expires_us)
            ):
                return False
        for t in steps:
            if (
                not consistent(self, t)
                or (t.status in OPEN) == bool(t.ended_us)
                or bool(t.started_us) != (t.work is not None)
                or (t.work is not None and t.work.get("version") != "work.v1")
                or (t.iteration and not t.started_us)
                or (
                    t.status in ("completed", "insufficient_information")
                    and (
                        not t.answer
                        or not t.result_call
                        or self.invocation(t.result_call).stage != "applied"
                        or self.invocation(t.result_call).task_id != t.task_id
                        or self.invocation(t.result_call).result_refs != t.refs
                    )
                )
                or (not self.active and t.status in OPEN)
                or (t.current and self.invocation(t.current).task_id != t.task_id)
                or (t.question and self.interaction(t.question).task_id != t.task_id)
                or t.iteration
                != sum(
                    1
                    for c in self.calls
                    if c.kind == "model" and c.task_id == t.task_id and c.sent_us
                )
            ):
                return False
        return True


def micros(seconds: float) -> int:
    return max(1, int(seconds * 1_000_000))
