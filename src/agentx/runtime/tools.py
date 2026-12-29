"""Validate a proposal, optionally ask, then dispatch under the current grant and budget."""

import asyncio
from dataclasses import dataclass
from time import monotonic

from pydantic import BaseModel

from agentx.llm import decode, encode, fingerprint
from agentx.runtime.budget import Exhausted
from agentx.runtime.context import WorkingMemory, grant
from agentx.runtime.contracts import (
    Call,
    Item,
    Policy,
    RetryableToolError,
    Tool,
    checked_items,
)
from agentx.runtime.lifecycle import Run, Step, call_once


@dataclass(frozen=True, slots=True)
class _Prepared:
    source: Call
    tool: Tool
    params: BaseModel
    arguments: str
    revision: str
    key: str
    call_id: int


def _public(value):
    """Phase 5A tools accept only JSON-shaped, completely visible parameters.

    Two dumps (or two model parses) may agree while *both* hide a changing
    default. Check the actual nested fields independently of Pydantic serialization.
    """
    if isinstance(value, BaseModel):
        fields = vars(value)
        if (
            value.__pydantic_private__ is not None
            or value.__pydantic_extra__
            or fields.keys() != type(value).model_fields.keys()
            or any(
                c.__dict__.get("__slots__")
                for c in type(value).__mro__
                if c is not BaseModel and issubclass(c, BaseModel)
            )
        ):
            raise ValueError("hidden tool state")
        return {key: _public(v) for key, v in fields.items()}
    if type(value) is dict and all(type(k) is str for k in value):
        return {key: _public(v) for key, v in value.items()}
    if type(value) is list:
        return [_public(v) for v in value]
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise ValueError("not a plain tool parameter")


def _parse(tool: Tool, call: Call, scope: str, revision: str, call_id: int) -> _Prepared:
    args = decode(call.arguments)
    model = tool.parameters.model_validate(args, strict=True, extra="forbid")
    normalized = _public(model)
    canonical = encode(normalized)
    if canonical != encode(model.model_dump(mode="json", by_alias=True)):
        raise ValueError("lossy parameters")
    # Dispatch the complete arguments, including defaults seen by the approver.
    complete = tool.parameters.model_validate(decode(canonical), strict=True, extra="forbid")
    if encode(complete.model_dump(mode="json", by_alias=True)) != canonical or (
        encode(_public(complete)) != canonical
    ):
        raise ValueError("unstable parameters")
    key = fingerprint(
        [
            scope,
            tool.name,
            tool.version,
            tool.permission,
            tool.policy,
            tool.read_only,
            tool.cost_micros,
            tool.describe(),
            revision,
            normalized,
        ]
    )
    return _Prepared(call, tool, complete, canonical, revision, key, call_id)


@dataclass(slots=True)
class _Receipt:
    call_id: int
    name: str
    status: str
    key: str
    arguments: str | None = None
    items: tuple[Item, ...] = ()

    def feedback(self):
        return dict(
            call_id=self.call_id,
            name=self.name,
            status=self.status,
            arguments=decode(self.arguments) if self.arguments else None,
            refs=[i.ref for i in self.items],
        )


class ToolExecutor:
    def __init__(
        self,
        run: Run,
        step: Step,
        work: WorkingMemory,
        tools: dict[str, Tool],
        slots: asyncio.Semaphore,
    ):
        self.run = run
        self.step = step
        self.work = work
        self.task = work.task
        self.tools = tools
        self.slots = slots

    def _reject(self, call_id, code, name="", key=""):
        self.run.emit(
            "tool.rejected", self.step, call_id=call_id, tool=name, reason=code, fingerprint=key
        )
        return _Receipt(call_id, name, code, key or fingerprint([code, name]))

    def _prepare(self, call: Call, visible: dict[str, str], batch: bool):
        call_id = next(self.run.ids)
        tool = self.tools.get(call.name)
        if tool is None or call.name not in visible:
            return self._reject(call_id, "not_available")
        revision = visible[call.name]
        if grant(tool, self.task) != revision:
            return self._reject(call_id, "denied", tool.name)
        if batch and (tool.policy is not Policy.ALLOW or not tool.read_only):
            return self._reject(call_id, "single_required", tool.name)
        try:
            return _parse(tool, call, self.task.scope, revision, call_id)
        except Exception:
            return self._reject(call_id, "invalid_arguments", tool.name)

    async def execute(self, calls: list[Call], visible: dict[str, str], ask):
        batch = [self._prepare(c, visible, len(calls) > 1) for c in calls]
        seen = set()
        for i, entry in enumerate(batch):
            if isinstance(entry, _Prepared):
                if entry.key in seen:
                    batch[i] = self._reject(
                        entry.call_id, "duplicate", entry.tool.name, entry.key
                    )
                seen.add(entry.key)
        # Admissions and budget checks are repeated *after* the human wait.
        if (
            len(batch) == 1
            and isinstance(p := batch[0], _Prepared)
            and (p.tool.policy is Policy.REQUIRE_APPROVAL)
        ):
            self.run.ledger.check_tool(p.tool.cost_micros, False)
            approved = await ask(
                "approval",
                question=p.tool.description,
                tool=p.tool.name,
                arguments=p.arguments,
                version=p.tool.version,
                grant=p.revision,
                cost_micros=p.tool.cost_micros,
                fingerprint=p.key,
                call_id=p.call_id,
            )
            if approved is not True:
                batch[0] = self._reject(p.call_id, "approval_declined", p.tool.name, p.key)

        # asyncio.gather alone propagates the first exception while siblings keep running.
        # Drain all dispatched calls before handing a terminal task to the scheduler.
        async def process(entry):
            if isinstance(entry, _Receipt):
                return entry
            return await self._invoke(entry)

        results = await asyncio.gather(*(process(p) for p in batch), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        self.work.feedback_for(
            [r.feedback() for r in results],
            [item for r in results for item in r.items],
            tuple(r.key for r in results),
        )

    async def _invoke(self, proposal: _Prepared) -> _Receipt:
        tool = proposal.tool
        run = self.run
        previous = None
        for attempt in range(tool.retries + 1):
            call_id = proposal.call_id if not attempt else next(run.ids)
            async with self.slots:
                await self.work.verify(run)
                # Never rely on an earlier check across a slot or human wait.
                current = grant(tool, self.task)
                try:
                    ready = _parse(tool, proposal.source, self.task.scope, current, call_id)
                except Exception:
                    ready = None
                if (
                    not current
                    or not ready
                    or ready.key != proposal.key
                    or ready.arguments != proposal.arguments
                    or encode(_public(proposal.params)) != ready.arguments
                    or encode(_public(ready.params)) != ready.arguments
                ):
                    return self._reject(call_id, "stale_or_denied", tool.name, proposal.key)
                run.check()
                run.ledger.tool(tool.cost_micros, bool(attempt))
                result = await self._once(ready, previous)
                if result.status != "retryable" or attempt == tool.retries:
                    return result
                previous = call_id
        raise AssertionError

    async def _once(self, ready: _Prepared, previous: int | None):
        run, tool = self.run, ready.tool
        ids = dict(
            tool=tool.name, call_id=ready.call_id, fingerprint=ready.key, retry_of=previous
        )
        run.emit("tool.started", self.step, **ids)
        outcome = "failed"
        rows = ()
        started = monotonic()
        try:
            with run.obs.span("runtime.tool", call_id=ready.call_id, retry_of=previous):
                async with asyncio.timeout(tool.timeout_s) as timeout:
                    raw = await call_once(tool.invoke(ready.params))
                if timeout.expired() or monotonic() - started >= tool.timeout_s:
                    raise TimeoutError
                run.check()
                if grant(tool, self.task) != ready.revision:
                    raise PermissionError
                outcome = "invalid_result"
                rows = checked_items(raw, tool.max_bytes)
                self.work.grants[tool.name] = (tool, ready.revision)
                outcome = "ok"
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exhausted:
            outcome = "budget"
            raise
        except TimeoutError:
            outcome = "timeout"
        except PermissionError:
            outcome = "denied"
        except RetryableToolError:
            outcome = (
                "retryable" if tool.read_only and tool.policy is Policy.ALLOW else "failed"
            )
        except Exception:
            # Never forward arbitrary exception strings into a context or a trace.
            pass
        finally:
            run.emit(
                "tool.completed",
                self.step,
                reason=outcome,
                count=len(rows),
                **ids,
                elapsed_ms=round((monotonic() - started) * 1000, 3),
            )
        # Server-supplied defaults belong to the approver. Never forward them
        # to the model, even when a failed call returned no items.
        arguments = ready.source.arguments if outcome == "ok" else None
        return _Receipt(ready.call_id, tool.name, outcome, ready.key, arguments, rows)
