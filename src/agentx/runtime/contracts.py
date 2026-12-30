"""Host-controlled inputs and the model's much narrower action vocabulary."""

import re
from collections.abc import Awaitable, Callable
from dataclasses import KW_ONLY, dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from agentx.llm import decode, encode
from agentx.runtime.critic import ReviewPolicy


class Policy(StrEnum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


def _number(value: object, minimum: int = 1, *, seconds=False) -> None:
    if (type(value) is not int and not (seconds and type(value) is float)) or not (
        minimum <= value < 1 << 62
    ):
        raise ValueError("invalid limit")
    if seconds and (not isfinite(value) or value <= 0):
        raise ValueError("invalid seconds")


def _text(value: str, cap: int = 256) -> None:
    if type(value) is not str or not value.strip() or len(value.encode()) > cap:
        raise ValueError("invalid field")


def _names(values: tuple[str, ...]) -> None:
    if type(values) is not tuple:
        raise ValueError("immutable sequence required")
    for value in values:
        _text(value)
    if len(values) != len(set(values)):
        raise ValueError("duplicate entry")


@dataclass(frozen=True, slots=True, kw_only=True)
class Limits:
    """Limits are shared across one run. Prices in integer micro-CNY per token."""

    max_calls: int = 8
    max_iterations: int = 8
    max_tools: int = 16
    max_retries: int = 2
    timeout_s: float = 300.0
    model_timeout_s: float = 90.0
    human_timeout_s: float = 90.0
    input_bytes: int = 32_000
    output_tokens: int = 2048
    call_tokens: int = 65_536
    tokens: int = 524_288
    max_cost_micros: int | None = None
    input_micros: int = 0
    output_micros: int = 0
    allow_unreported_model: bool = False
    max_stalls: int = 3
    max_questions: int = 3

    def __post_init__(self):
        for n in (
            self.max_calls,
            self.max_iterations,
            self.max_tools,
            self.max_retries,
            self.tokens,
            self.max_questions,
            self.input_micros,
            self.output_micros,
        ):
            _number(n, 0)
        for n in (self.timeout_s, self.model_timeout_s, self.human_timeout_s):
            _number(n, 0, seconds=True)
        for n in (self.input_bytes, self.output_tokens, self.call_tokens, self.max_stalls):
            _number(n)
        if self.max_cost_micros is not None:
            _number(self.max_cost_micros, 0)
        elif self.input_micros or self.output_micros:
            raise ValueError("priced calls require a cost cap")
        if type(self.allow_unreported_model) is not bool:
            raise ValueError("invalid model policy")
        if self.call_tokens < self.input_bytes + self.output_tokens:
            raise ValueError("reserve the input and output together")


@dataclass(frozen=True, slots=True)
class Item:
    """Versioned reference. Put *all* facts, caveats and limits to preserve in summary."""

    ref: str
    summary: str = field(repr=False)
    detail: str = field(default="", repr=False)
    version: str = "1"

    def __post_init__(self):
        _text(self.ref, 512)
        _text(self.version, 512)
        _text(self.summary, 131_072)
        if type(self.detail) is not str or len(self.detail.encode()) > 262_144:
            raise ValueError("invalid detail")


type Read = Callable[[BaseModel], Awaitable[tuple[Item, ...]]]
type Recall = Callable[[str], Awaitable[tuple[Item, ...]]]
type Verify = Callable[[tuple[Item, ...]], Awaitable[bool]]


class RetryableToolError(RuntimeError):
    """Explicitly transient, safe-to-retry failure from a read-only tool."""


def _static() -> str:
    return "static"


def _strip_defaults(schema):
    """Schema annotations can contain host-only defaults, including nested ones."""
    if type(schema) is list:
        for entry in schema:
            _strip_defaults(entry)
    if type(schema) is dict:
        schema.pop("default", None)
        for key, subschema in schema.items():
            if key in ("properties", "$defs", "patternProperties"):
                for prop in subschema.values():
                    _strip_defaults(prop)
            else:
                _strip_defaults(subschema)


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str = field(repr=False)
    parameters: type[BaseModel]
    invoke: Read = field(repr=False)
    _: KW_ONLY
    version: str = "1"
    permission: str = "read"
    policy: Policy = Policy.ALLOW
    read_only: bool = True
    timeout_s: float = 10.0
    max_bytes: int = 24_000
    retries: int = 0
    cost_micros: int = 0
    # Dynamic source tools cannot safely reload cached projections without Task.verify.
    requires_verify: bool = False
    # A trusted grant generation including scope, data and permission revisions.
    # Static applications may omit this. Dynamic sources must check inside invoke too.
    authorize: Callable[[], str | None] = field(default=_static, repr=False)

    def __post_init__(self):
        _text(self.name)
        if not re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]{0,63}", self.name) or self.name in {
            "finish",
            "insufficient",
            "ask_human",
            "tools",
        }:
            raise ValueError("invalid tool name")
        _text(self.description, 8192)
        _text(self.version)
        _text(self.permission)
        if (
            not issubclass(self.parameters, BaseModel)
            or not callable(self.invoke)
            or not callable(self.authorize)
            or type(self.policy) is not Policy
            or type(self.read_only) is not bool
            or type(self.requires_verify) is not bool
        ):
            raise ValueError("invalid tool")
        _number(self.timeout_s, 0, seconds=True)
        _number(self.max_bytes)
        _number(self.retries, 0)
        _number(self.cost_micros, 0)
        if not self.read_only and (self.policy is Policy.ALLOW or self.retries):
            raise ValueError("writes require single, approved calls")

    def describe(self) -> dict:
        schema = self.parameters.model_json_schema()
        if schema.get("type") != "object":
            raise ValueError("tool arguments must be objects")
        schema["additionalProperties"] = False
        _strip_defaults(schema)
        return {
            "name": self.name,
            "description": self.description,
            "parameters": schema,
            "output": "items[ref, version, summary, detail]",
            "version": self.version,
            "policy": self.policy.value,
            "read_only": self.read_only,
        }


@dataclass(frozen=True, slots=True)
class Task:
    key: str
    goal: str = field(repr=False)
    tools: tuple[str, ...]
    _: KW_ONLY
    depends_on: tuple[str, ...] = ()
    # Scheduling an ordinary dependency does not grant access to its result.
    # The host must explicitly approve these inputs and reverify their sources.
    receives: tuple[str, ...] = ()
    require_refs: bool = False
    permissions: tuple[str, ...] = ("read",)
    scope: str = "default"
    initial: tuple[Item, ...] = field(default=(), repr=False)
    recall: Recall | None = field(default=None, repr=False)
    verify: Verify | None = field(default=None, repr=False)
    review: ReviewPolicy | None = field(default=None, repr=False)

    def __post_init__(self):
        _text(self.key)
        _text(self.goal, 65536)
        _text(self.scope)
        _names(self.tools)
        _names(self.depends_on)
        _names(self.receives)
        _names(self.permissions)
        checked_items(self.initial, 1_048_576)
        if self.review is not None and (
            type(self.review) is not ReviewPolicy
            or not set(self.review.required_tools + self.review.context_tools)
            <= set(self.tools)
        ):
            raise ValueError("invalid review")
        if self.receives and (
            self.key in self.receives
            or not set(self.receives) <= set(self.depends_on)
            or self.verify is None
            or self.review is None
        ):
            raise ValueError("result inputs require verified, reviewed dependencies")
        if type(self.require_refs) is not bool:
            raise ValueError("invalid citation policy")
        for fn in (self.verify, self.recall):
            if fn is not None and not callable(fn):
                raise ValueError("invalid callback")


class _Object(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class Call(_Object):
    name: str
    arguments: str


class Action(_Object):
    action: Literal["tools", "finish", "insufficient", "ask_human"]
    calls: list[Call]
    answer: str
    refs: list[str]
    question: str
    options: list[str]
    reason: str

    @model_validator(mode="after")
    def semantics(self):
        tools = self.action == "tools"
        ask = self.action == "ask_human"
        final = self.action in ("finish", "insufficient")
        if (
            tools != bool(self.calls)
            or ask != bool(self.question)
            or ask != bool(self.reason)
            or final != bool(self.answer)
            or not ask
            and self.options
            or not final
            and self.refs
        ):
            raise ValueError("mixed action")
        if len(self.calls) > 8 or len(self.options) > 10:
            raise ValueError("too many requests")
        _names(tuple(self.options))
        for ref in self.refs:
            _text(ref, 512)
        if len(set(self.refs)) != len(self.refs):
            raise ValueError("duplicate reference")
        if ask:
            _text(self.question, 4096)
            _text(self.reason, 2048)
        if final:
            _text(self.answer, 65536)
        return self


def parse_action(text: str) -> Action:
    if type(text) is not str or len(text.encode()) > 131_072:
        raise ValueError("invalid output")
    return Action.model_validate(decode(text))


def action_schema() -> dict:
    """Generate a fresh object so a provider cannot mutate the next request."""
    return Action.model_json_schema()


def checked_items(items: tuple[Item, ...], max_bytes: int) -> tuple[Item, ...]:
    if type(items) is not tuple or len(items) > 256:
        raise ValueError("invalid tool result")
    size = 2
    if size > max_bytes:
        raise ValueError("tool result too large")
    seen = set()
    for item in items:
        if type(item) is not Item or item.ref in seen:
            raise ValueError("invalid item")
        size += bool(seen)
        seen.add(item.ref)
        size += len(
            encode(
                dict(
                    ref=item.ref,
                    summary=item.summary,
                    detail=item.detail,
                    version=item.version,
                )
            ).encode()
        )
        if size > max_bytes:
            raise ValueError("tool result too large")
    return items
