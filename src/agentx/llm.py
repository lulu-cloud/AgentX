"""Bounded structured calls. Domain validation and durable metering belong to the caller."""

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field

from agentx.observability import Observability


def encode(value: object) -> str:
    return json.dumps(
        value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def fingerprint(value: object) -> str:
    return sha256(encode(value).encode()).hexdigest()


def decode(text: str) -> dict:
    """Pydantic and common decoders otherwise accept repeated keys."""

    def reject(_):
        raise ValueError("nonfinite")

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate field")
        return result

    result = json.loads(text, object_pairs_hook=unique, parse_constant=reject)
    if type(result) is not dict:
        raise ValueError("object required")
    encode(result).encode()  # also reject invalid surrogates and floating point overflow
    return result


class ModelError(RuntimeError):
    """Only controlled error categories cross the adapter boundary."""

    def __init__(self, code: str):
        super().__init__(
            code
            if code
            in {
                "budget",
                "overspend",
                "context",
                "timeout",
                "transport",
                "unavailable",
                "rate_limited",
                "configuration",
                "refusal",
                "incomplete",
                "response",
                "invalid_output",
                "rejected",
                "cancelled",
                "denied",
            }
            else "transport"
        )


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
    max_calls: int = Field(default=6, ge=1, le=30)
    max_attempts: int = Field(default=2, ge=1, le=3)
    input_bytes: int = Field(default=24_000, ge=1, le=128_000)
    output_tokens: int = Field(default=6_000, ge=16, le=16_000)
    tokens: int = Field(default=90_000, ge=1, le=1_000_000)
    timeout_s: float = Field(default=60, gt=0, le=180)
    # CLI sessions may add runner context and omit a resolved model identifier.
    overhead_tokens: int = Field(default=512, ge=512, le=64_000, exclude_if=lambda n: n == 512)
    allow_unreported_model: bool = Field(default=False, exclude_if=lambda flag: not flag)


@dataclass(frozen=True)
class Prompt[T: BaseModel]:
    name: str
    version: str
    schema_version: str
    instructions: str
    result: type[T]

    @property
    def identity(self) -> str:
        return fingerprint(
            [
                self.name,
                self.version,
                self.instructions,
                self.schema_version,
                self.result.model_json_schema(),
            ]
        )


@dataclass(frozen=True)
class Request:
    name: str
    instructions: str = field(repr=False)
    data: str = field(repr=False)
    schema: dict = field(repr=False)
    output_tokens: int


@dataclass(frozen=True)
class Reply:
    text: str = field(repr=False)
    model: str | None
    input_tokens: int | None
    output_tokens: int | None
    status: str = "completed"


class Provider(Protocol):
    name: str
    model: str

    async def generate(self, request: Request) -> Reply: ...


class FakeModel:
    """An explicit script supplied by the example or test. Never invokes a real model."""

    name = "fake"
    model = "scripted-v1"

    def __init__(self, answer: Callable[[Request], dict]):
        self.answer = answer

    async def generate(self, request: Request) -> Reply:
        text = encode(self.answer(request))
        # Artificial counts for the metering exercise, not a tokenizer.
        return Reply(text, self.model, len(request.data), len(text))


_MODEL_ID = r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}"
type ModelId = Annotated[str, Field(pattern=f"^{_MODEL_ID}$")]


class Attempt(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        revalidate_instances="always",
        hide_input_in_errors=True,
        allow_inf_nan=False,
    )
    call_id: int
    retry_of: int | None
    provider: str
    requested_model: ModelId
    operation: str
    prompt: str
    schema_version: str
    input_digest: str
    context: tuple[str, ...]
    reserved: int
    outcome: str = "pending"
    response_model: ModelId | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    elapsed_ms: float | None = None


type Record = Callable[[Attempt], Awaitable[None]]


class Session:
    """One bounded study invocation. No I/O on construction, no cross-run shared budget."""

    def __init__(
        self,
        provider: Provider,
        obs: Observability,
        limits: Limits,
        record: Record,
        *,
        prior_calls: int = 0,
    ):
        self._prior_calls = prior_calls
        self.provider = provider
        self.obs = obs
        self.limits = limits
        self.record = record
        self.remaining = limits.tokens
        self.attempts: list[Attempt] = []
        self._calls = 0

    async def complete[T: BaseModel](
        self,
        prompt: Prompt[T],
        data: dict,
        context: tuple[str, ...],
        authorize: Callable[[], None],
        check: Callable[[T], str | None],
    ) -> T:
        """check returns a trusted correction instruction or None. No output is echoed."""
        feedback = ""
        previous = self._prior_calls or None
        for _ in range(self.limits.max_attempts):
            request = Request(
                prompt.name,
                prompt.instructions + feedback,
                encode(data),
                prompt.result.model_json_schema(),
                self.limits.output_tokens,
            )
            authorize()
            # No external tokenizer. Bound the actual UTF-8 payload, reserve conservatively,
            # and separately ask the provider to limit generated tokens.
            wire = encode([request.instructions, request.data, request.schema])
            size = len(wire.encode())
            if size > self.limits.input_bytes:
                raise ModelError("context")
            reserved = size + self.limits.overhead_tokens + request.output_tokens
            if self._calls >= self.limits.max_calls or self.remaining < reserved:
                raise ModelError("budget")
            self._calls += 1
            self.remaining -= reserved
            attempt = Attempt(
                call_id=self._prior_calls + self._calls,
                retry_of=previous,
                provider=self.provider.name,
                requested_model=self.provider.model,
                operation=prompt.name,
                prompt=prompt.version,
                schema_version=prompt.schema_version,
                context=context,
                reserved=reserved,
                input_digest=fingerprint([prompt.identity, wire, request.output_tokens]),
            )
            previous = attempt.call_id
            # Keep the durable intent transaction separate from the HTTP request.
            await self.record(attempt)
            started = time.monotonic_ns()
            outcome = "transport"
            response_model = input_tokens = output_tokens = None
            try:
                authorize()  # permission may have changed while persisting the intent
                with self.obs.span(
                    "llm.generate",
                    attempt_id=attempt.call_id,
                    call_id=attempt.call_id,
                    retry_of=attempt.retry_of,
                ) as usage:
                    async with asyncio.timeout(self.limits.timeout_s):
                        reply = await self.provider.generate(request)
                    if type(reply) is not Reply:
                        raise ModelError("response")
                    if type(reply.model) is str and re.fullmatch(_MODEL_ID, reply.model):
                        response_model = reply.model
                    # Meter independently. An invalid envelope can still carry valid usage.
                    counts = (reply.input_tokens, reply.output_tokens)
                    if all(type(n) is int and 0 <= n < 1 << 31 for n in counts):
                        input_tokens, output_tokens = counts
                        usage.input_tokens, usage.output_tokens = counts
                        self.remaining += reserved - sum(counts)
                        if sum(counts) > reserved or counts[1] > request.output_tokens:
                            self.remaining = 0
                            raise ModelError("overspend")
                    elif any(n is not None for n in counts):
                        raise ModelError("response")
                    if (
                        (
                            response_model is None
                            and not (self.limits.allow_unreported_model and reply.model is None)
                        )
                        or type(reply.text) is not str
                        or type(reply.status) is not str
                        or reply.status
                        not in ("completed", "refusal", "incomplete", "response")
                    ):
                        raise ModelError("response")
                    if reply.status != "completed":
                        raise ModelError(reply.status)
                authorize()
                try:
                    if len(reply.text.encode()) > 131_072:
                        raise ValueError
                    candidate = prompt.result.model_validate_json(
                        encode(decode(reply.text)), strict=True
                    )
                except (ValueError, RecursionError, OverflowError):
                    outcome = "invalid_output"
                    feedback = "\n上次输出不符合结构。请仅返回满足 Schema 的单个 JSON 对象。"
                else:
                    correction = check(candidate)
                    if correction is None:
                        outcome = "accepted"
                        return candidate
                    outcome = "rejected"
                    feedback = "\n上次校验未通过。" + correction
                if input_tokens is None:
                    raise ModelError(outcome)  # missing usage is never a free retry
            except asyncio.CancelledError:
                outcome = "cancelled"
                raise
            except TimeoutError:
                outcome = "timeout"
                raise ModelError(outcome) from None
            except PermissionError:
                outcome = "denied"
                raise
            except ModelError as error:
                outcome = error.args[0]
                if outcome not in ("unavailable", "rate_limited"):
                    raise
            except Exception:
                raise ModelError("transport") from None
            finally:
                done = Attempt.model_validate(
                    {
                        **attempt.model_dump(),
                        "outcome": outcome,
                        "elapsed_ms": round((time.monotonic_ns() - started) / 1e6, 3),
                        "response_model": response_model,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    }
                )
                self.attempts.append(done)
                await self.record(done)
        raise ModelError(outcome)
