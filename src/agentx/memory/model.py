"""Domain-neutral, immutable inputs. Only the application may issue Access and source pins."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC
from typing import Annotated, Literal, Protocol, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from agentx.llm import Attempt, fingerprint


class Conflict(RuntimeError):
    """Check the original operation before retrying. Contains no business text."""


class Frozen(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        revalidate_instances="always",
        hide_input_in_errors=True,
    )

    def data(self) -> dict:
        return self.model_dump(mode="json")

    @property
    def digest(self) -> str:
        return fingerprint(self.data())


type Key = Annotated[str, Field(pattern=r"^[a-zA-Z0-9._:-]{1,160}$")]
type Label = Annotated[str, Field(pattern=r"\S", max_length=160)]
type Text = Annotated[str, Field(pattern=r"\S", max_length=800)]
type Positive = Annotated[int, Field(ge=1, lt=1 << 63)]
type Moment = Annotated[AwareDatetime, AfterValidator(lambda d: d.astimezone(UTC))]
type Kind = Literal["identity", "experience", "research", "hypothesis", "factual"]
type Action = Literal[
    "extract",
    "consolidate",
    "forget",
    "propose",
    "declare",
    "register",
    "approve",
    "reject",
    "invalidate",
    "archive",
    "use",
]
type Status = Literal["pending", "conflict", "active", "archived", "invalid", "rejected"]


class Scope(Frozen):
    user: Key
    app: Key
    space: Key
    grant: Key
    simulation: bool = False


class Access(Frozen):
    scope: Scope
    actor: Key
    role: Literal["owner", "reviewer", "editor", "reader"]
    model: bool = False
    automate: bool = False


class Slot(Frozen):
    """Stable subject/property plus exact applicability. A change needs an expected version."""

    kind: Kind
    topic: Label
    scene: Label | None = None
    subject: Label | None = None
    since: Moment | None = None
    until: Moment | None = None

    @model_validator(mode="after")
    def interval(self) -> Self:
        if self.since and self.until and self.since >= self.until:
            raise ValueError("empty interval")
        return self


class Ref(Frozen):
    kind: Key
    key: Key
    version: Positive
    binding: Key


class Content(Frozen):
    text: Text
    background: Text
    applies: Text
    limits: Text
    support: Text
    counterexamples: Text | None


class Command(Frozen):
    key: Key
    slot: Slot
    expected: Annotated[int, Field(ge=0, lt=(1 << 63) - 1)]
    action: Action
    reason: Text
    refs: Annotated[tuple[Ref, ...], Field(max_length=12)] = ()
    content: Content | None = None
    protect: bool = False

    @model_validator(mode="after")
    def shape(self) -> Self:
        sources = self.action in {"declare", "register", "extract", "consolidate", "propose"}
        if (
            sources != bool(self.refs)
            or len(set(self.refs)) != len(self.refs)
            or (self.action == "propose" and not self.content)
            or (self.content and self.action not in ("propose", "approve"))
            or (self.protect and self.action != "approve")
        ):
            raise ValueError("incompatible command fields")
        return self


class Extraction(Frozen):
    kind: Literal["none", "experience", "identity", "factual", "research", "hypothesis"]
    content: Content | None
    reason: Text
    risk: Text


class Consolidation(Frozen):
    relation: Literal[
        "duplicate",
        "similar",
        "supplement",
        "correction",
        "contradiction",
        "different_scope",
        "supersede",
        "independent",
    ]
    content: Content | None
    reason: Text
    risk: Text


class Forgetting(Frozen):
    choice: Literal["keep", "demote", "merge", "revise", "invalidate", "archive"]
    reason: Text


type Advice = Extraction | Consolidation | Forgetting


class Call(Frozen):
    scope: Scope
    slot: Slot
    key: Key
    actor: Key
    previous: Key | None
    at: Moment
    request: Key
    refs: tuple[Ref, ...]
    attempt: Attempt
    advice: Advice | None


class Event(Frozen):
    scope: Scope
    slot: Slot
    version: Positive
    previous: Key | None
    key: Key
    request: Key
    at: Moment
    actor: Key
    action: Action
    reason: Text
    decision: Key
    proposed_by: Literal["user", "reviewer", "program", "model"]
    decided_by: Literal["user", "reviewer", "program"]
    advice: Advice | None
    status: Status
    content: Content | None
    refs: tuple[Ref, ...]
    inputs: tuple[Ref, ...]
    protected: bool
    demoted: bool
    uses: int
    last_use: Moment | None
    approved_at: Moment | None


class Result(Frozen):
    event: Event
    duplicate: bool


@dataclass(frozen=True)
class Verified:
    """A single-use projection and live permission checks. Only Ref is persisted."""

    ref: Ref
    text: str
    current: bool
    check: Callable[[], None]
    lock: Callable[[object], Awaitable[None]] | None = None
    declaration: bool = False
    subjects: tuple[str, ...] = ()
    replaces: tuple[str, ...] = ()
    allowed_kinds: tuple[Kind, ...] | None = None


class Authority(Protocol):
    def authorize(self, access: Access) -> None: ...
    async def resolve(self, access: Access, ref: Ref, *, share: bool) -> Verified: ...


@dataclass(frozen=True)
class Guard:
    authorize: Callable[[], None]
    proofs: tuple[Verified, ...] = ()

    def check(self):
        self.authorize()
        for proof in self.proofs:
            proof.check()

    async def fence(self, tx: object):
        for proof in self.proofs:
            if proof.lock:
                await proof.lock(tx)
        self.check()


class Store(Protocol):
    async def events(self, scope: Scope, slot: Slot | None = None) -> tuple[Event, ...]: ...
    async def calls(self, scope: Scope, key: str) -> tuple[Call, ...]: ...
    async def record(self, call: Call, guard: Guard | None) -> None: ...
    async def preflight(self, intent: Call, guard: Guard) -> None: ...
    async def append(self, event: Event, guard: Guard) -> None: ...
    async def verify(
        self, scope: Scope, heads: tuple[Event, ...], guard: Guard, *, complete: bool = False
    ) -> None: ...
    async def erase(self, scope: Scope, slot: Slot, guard: Guard) -> None: ...
