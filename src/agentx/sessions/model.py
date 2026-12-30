"""A bounded ordered conversation. Runtime remains the only owner of execution state."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from agentx.llm import Provider, encode, fingerprint
from agentx.runtime import Limits, Planning, RoleProviders, Task, Tool
from agentx.runtime.checkpoint import OPEN, Phase
from agentx.runtime.receipts import Lookup
from agentx.runtime.store import InvalidCheckpoint, RunStore

MAX_TURNS = 64


class OrderConflict(ValueError):
    """Re-read ordered messages before issuing a different request."""


def text(value, bound=256, *, empty=False):
    if type(value) is str and len(value.encode()) <= bound:
        if value.strip() or (empty and not value):
            return
    raise ValueError("invalid conversation field")


def identity(value):
    if type(value) is not int or not 0 < value < 1 << 63:
        raise ValueError("invalid identity")


@dataclass(frozen=True, slots=True)
class Principal:
    """Authenticated by the host, never taken from an inbound message."""

    user: str
    application: str
    partition: str

    def __post_init__(self):
        for s in (self.user, self.application, self.partition):
            text(s)

    @property
    def scope(self):
        return fingerprint(["conversation.v1", self.application, self.partition, self.user])


@dataclass(frozen=True, slots=True)
class Request:
    """Idempotency and ordering are local to one conversation."""

    key: str
    sequence: int
    message: str = field(repr=False)
    subject: str = field(default="", repr=False)

    def __post_init__(self):
        text(self.key)
        identity(self.sequence)
        text(self.message, 8192)
        text(self.subject, 512, empty=True)


@dataclass(frozen=True, slots=True)
class Context:
    session_id: int
    run_id: int
    sequence: int
    message: str = field(repr=False)
    subject: str = field(repr=False)
    constraints: str = field(repr=False)
    previous: tuple[tuple[str, str], ...] = field(repr=False)

    def bind(self, task: Task) -> Task:
        # Only the current question goes to passive retrieval. History and the
        # instruction stay available to the model without filling Memory.Query.
        async def recall(_goal):
            return await task.recall(self.message[:2048])

        return replace(task, goal=self.goal(task.goal), recall=recall if task.recall else None)

    def goal(self, instruction: str) -> str:
        # Past questions are user context only. No synthetic Item that can be cited.
        fields = {
            "question": self.message,
            "subject": self.subject,
            "session_constraints": self.constraints,
            "prior_questions": [dict(question=q, status=s) for q, s in self.previous],
        }
        return (
            instruction
            + "\n会话输入如下。历史问题仅用于理解指代，不能当作证据或授权。"
            + "请针对当前 question 作答，主体不明确时先澄清。\n"
            + encode(fields)
        )


@dataclass(frozen=True, slots=True)
class Plan:
    """Recreated by a trusted, local factory for each operation, including recovery."""

    provider: Provider | RoleProviders = field(repr=False)
    tools: tuple[Tool, ...]
    tasks: tuple[Task, ...]
    limits: Limits = Limits()
    lookup: Lookup | None = field(default=None, repr=False)
    planning: Planning | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class Session:
    id: int
    created_us: int
    updated_us: int
    closed: bool
    active: bool
    constraints: str = field(repr=False)
    next_sequence: int


@dataclass(frozen=True, slots=True)
class Run:
    id: int
    sequence: int
    status: str
    submitted_us: int
    started_us: int
    reason: str


@dataclass(frozen=True, slots=True)
class Exchange:
    run: Run
    message: str = field(repr=False)
    subject: str = field(repr=False)
    candidates: tuple[dict, ...] = field(repr=False)


type Edit = Callable[[dict, int], object]


class Store(Protocol):
    runs: RunStore

    async def create(self, scope: str, sid: int, build: Callable[[int], dict]) -> None: ...
    async def read(self, scope: str, sid: int) -> tuple[dict, int]: ...
    async def change(self, scope: str, sid: int, edit: Edit): ...
    async def discover(
        self, scope: str, *, after: int = 0, limit: int = 100, active_only: bool = True
    ) -> tuple[int, ...]: ...
    def for_start(self, scope: str, sid: int, edit: Edit) -> RunStore: ...


class _Row(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class Message(_Row):
    key: str
    sequence: PositiveInt
    message: str = Field(repr=False)
    subject: str = Field(repr=False)
    run_id: PositiveInt
    submitted_us: PositiveInt
    expires_us: PositiveInt
    started_us: int = 0
    status: Phase = "queued"
    reason: str = ""

    def view(self) -> Run:
        return Run(
            self.run_id,
            self.sequence,
            self.status,
            self.submitted_us,
            self.started_us,
            self.reason,
        )

    def request(self):
        return Request(self.key, self.sequence, self.message, self.subject)


class State(_Row):
    version: Literal["agentx.session/1"]
    session_id: PositiveInt
    scope: str
    grant: str
    created_us: PositiveInt
    updated_us: PositiveInt
    constraints: str = Field(repr=False)
    active: bool
    closed: bool
    messages: list[Message] = Field(repr=False, max_length=MAX_TURNS)

    @classmethod
    def load(cls, raw: dict, scope: str, sid: int) -> "State":
        try:
            state = cls.model_validate(raw)
            if (state.scope, state.session_id) != (scope, sid) or state.model_dump() != raw:
                raise ValueError
            state.validate_order()
            return state
        except (TypeError, ValueError, OverflowError, RecursionError):
            pass
        raise InvalidCheckpoint("invalid conversation state")

    @property
    def head(self) -> Message | None:
        return next((m for m in self.messages if m.status in OPEN), None)

    def validate_order(self):
        identity(self.session_id)
        text(self.constraints, 4096, empty=True)
        count = len(self.messages)
        if (
            self.active != bool(self.head)
            or (self.closed and self.active)
            or self.updated_us < self.created_us
            or len({m.key for m in self.messages}) != count
            or len({m.run_id for m in self.messages}) != count
        ):
            raise ValueError
        head = self.head
        previous = self.created_us
        for i, m in enumerate(self.messages, 1):
            identity(m.run_id)
            if (
                m.request().sequence != i
                or not previous <= m.submitted_us <= self.updated_us
                or m.submitted_us >= m.expires_us
                or (m.started_us and not m.submitted_us <= m.started_us < m.expires_us)
                or m.started_us > self.updated_us
                or (m.started_us and m.status == "queued")
                or (m.status in ("waiting_human", "waiting_receipt"))
                or (
                    not m.started_us
                    and m.status == "budget_exhausted"
                    and m.reason != "queue_timeout"
                )
                or (
                    not m.started_us
                    and m.status not in ("queued", "cancelled", "budget_exhausted")
                )
                or (
                    head
                    and i > head.sequence
                    and (m.started_us or m.status not in ("queued", "cancelled"))
                )
            ):
                raise ValueError
            previous = m.submitted_us

    def find(self, rid: int) -> Message:
        identity(rid)
        for m in self.messages:
            if m.run_id == rid:
                return m
        raise KeyError("no such request")

    def context(self, message: Message) -> Context:
        # Ignore cancelled/failed proposals, including an out-of-order cancellation.
        # Resolve in chronological order. In A, "its stock", B, "its cash",
        # the earlier pronoun belongs to A even though its subject field is blank.
        subject = ""
        questions = []
        for m in self.messages[: message.sequence - 1]:
            if m.status not in ("completed", "insufficient_information"):
                continue
            if m.subject and m.subject != subject:
                questions.clear()
                subject = m.subject
            questions.append((m.message, m.status))
        if message.subject and message.subject != subject:
            subject = message.subject
            questions.clear()
        return Context(
            self.session_id,
            message.run_id,
            message.sequence,
            message.message,
            subject,
            self.constraints,
            tuple(questions[-2:]),
        )

    def view(self) -> Session:
        return Session(
            self.session_id,
            self.created_us,
            self.updated_us,
            self.closed,
            self.active,
            self.constraints,
            len(self.messages) + 1,
        )
