"""Public review vocabulary. Neither a verdict nor a proposal grants any authority."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agentx.llm import encode

if TYPE_CHECKING:
    from agentx.runtime.contracts import Item

type Level = Literal["step", "global", "stalled"]
type Ref = Annotated[str, StringConstraints(min_length=1, max_length=512, pattern=r"\S")]
type Text = Annotated[str, StringConstraints(min_length=1, max_length=4096, pattern=r"\S")]
type Point = Annotated[int, Field(ge=1, le=24)]
type Disposition = Literal["PASS", "WAIT", "REJECT", "NEED_REVISION", "NEED_MORE_EVIDENCE"]


class _Object(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", hide_input_in_errors=True, allow_inf_nan=False, frozen=True
    )


def _unique(values):
    if len(set(values)) != len(values):
        raise ValueError("duplicate link")


class Claim(_Object):
    """Claims and criteria are numbered from 1 in input order. No unchecked answer tail."""

    kind: Literal[
        "fact",
        "evidence",
        "inference",
        "hypothesis",
        "forecast",
        "uncertainty",
        "counterevidence",
    ]
    text: Text = Field(repr=False)
    refs: list[Ref] = Field(max_length=32, repr=False)
    covers: list[Point] = Field(min_length=1, max_length=24)
    # Optional assertions about actual successful reads, never requests to make them.
    reads: list[Ref] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def links(self):
        for values in (self.refs, self.covers, self.reads):
            _unique(values)
        return self


class Draft(_Object):
    claims: list[Claim] = Field(min_length=1, max_length=32, repr=False)

    def refs(self) -> list[str]:
        return list(dict.fromkeys(r for c in self.claims for r in c.refs))


class Issue(_Object):
    code: Literal[
        "UNSUPPORTED",
        "MISSING",
        "CONTRADICTION",
        "SCOPE",
        "CAUSALITY",
        "MISREAD",
        "METHOD",
        "PLAN",
        "LIMITATION",
        "CITATION",
    ]
    criterion: Point
    claim: int = Field(ge=0, le=32)
    refs: list[Ref] = Field(max_length=32, repr=False)
    reason: Text = Field(repr=False)
    suggestion: Text = Field(repr=False)
    anchor: str = Field(default="", max_length=1024, repr=False)

    @model_validator(mode="after")
    def links(self):
        _unique(self.refs)
        if (
            min(len(self.reason.strip()), len(self.suggestion.strip())) < 6
            or self.reason.strip() == self.suggestion.strip()
        ):
            raise ValueError("specify both the gap and a concrete response")
        return self


class Verdict(_Object):
    verdict: Disposition
    basis: Text = Field(repr=False)
    issues: list[Issue] = Field(max_length=12, repr=False)

    @model_validator(mode="after")
    def semantics(self):
        if (self.verdict == "PASS") == bool(self.issues):
            raise ValueError("inconsistent findings")
        return self


@dataclass(frozen=True, slots=True)
class Read:
    name: str
    refs: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class Inspection:
    """Application checks run locally on the actual projection, never in the provider."""

    draft: Draft
    complete: bool
    items: tuple["Item", ...] = field(repr=False)
    expanded: frozenset[str]
    reads: tuple[Read, ...]


type Check = Callable[[Inspection], tuple[Issue, ...]]


@dataclass(frozen=True, slots=True, kw_only=True)
class ReviewPolicy:
    objective: str = field(repr=False)
    criteria: tuple[str, ...] = field(repr=False)
    level: Literal["step", "global"] = "step"
    required_tools: tuple[str, ...] = ()
    context_tools: tuple[str, ...] = ()
    # None requires some substantive support. () explicitly permits only unknowns.
    support: tuple[int, ...] | None = None
    check: Check | None = field(default=None, repr=False)
    revision: str = "1"
    guided: bool = False

    def __post_init__(self):
        if self.support is not None:
            if type(self.support) is not tuple or any(
                type(n) is not int or not 1 <= n <= len(self.criteria) for n in self.support
            ):
                raise ValueError("invalid support criteria")
            _unique(self.support)
        for values in (self.criteria, self.required_tools, self.context_tools):
            if type(values) is not tuple:
                raise ValueError("immutable policy required")
            _unique(values)
        if (
            type(self.guided) is not bool
            or type(self.level) is not str
            or self.level not in ("step", "global")
            or not 1 <= len(self.criteria) <= 24
            or any(
                type(x) is not str or not x.strip() or len(x.encode()) > 4096
                for x in (
                    self.revision,
                    *self.criteria,
                    *self.required_tools,
                    *self.context_tools,
                )
            )
            or type(self.objective) is not str
            or not self.objective.strip()
            or len(self.objective.encode()) > 16384
            or (self.check is not None and not callable(self.check))
        ):
            raise ValueError("invalid review policy")

    def definition(self):
        return dict(
            version="critic/4" if self.guided else "critic/3",
            objective=self.objective,
            criteria=list(self.criteria),
            level=self.level,
            required_tools=list(self.required_tools),
            context_tools=list(self.context_tools),
            support=None if self.support is None else list(self.support),
            check=self.check is not None,
            revision=self.revision,
        )


def _action(name: str, answer: str, refs: list[str]) -> dict:
    return dict(
        action=name, calls=[], answer=answer, refs=refs, question="", options=[], reason=""
    )


def candidate_action(draft: Draft, *, complete=True) -> dict:
    """Transport bridge for providers which already speak the runtime action protocol."""
    return _action(
        "finish" if complete else "insufficient", encode(draft.model_dump()), draft.refs()
    )


def decision_action(decision: Verdict) -> dict:
    return _action("finish", encode(decision.model_dump()), [])
