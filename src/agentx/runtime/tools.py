"""Validate a proposal, optionally ask, then dispatch under the current grant and budget."""

import asyncio
from collections.abc import Iterable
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
    Task,
    Tool,
    checked_items,
)
from agentx.runtime.lifecycle import Run, Step, call_once
from agentx.runtime.resources import Permit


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


def _prepare(
    task: Task,
    tools: dict[str, Tool],
    call: Call,
    visible: dict[str, str],
    batch: bool,
    call_id: int,
) -> _Prepared | _Receipt:
    tool = tools.get(call.name)
    if tool is None or call.name not in task.tools or call.name not in visible:
        return _Receipt(call_id, "", "not_available", fingerprint(["not_available", ""]))
    revision = visible[call.name]
    if not revision or grant(tool, task) != revision:
        return _Receipt(call_id, tool.name, "denied", fingerprint(["denied", tool.name]))
    if batch and (tool.policy is not Policy.ALLOW or not tool.read_only):
        return _Receipt(
            call_id, tool.name, "single_required", fingerprint(["single_required", tool.name])
        )
    try:
        return _parse(tool, call, task.scope, revision, call_id)
    except Exception:
        # Distinguish changing invalid inputs without storing or echoing the bad values.
        try:
            key = fingerprint(["invalid_arguments", tool.name, decode(call.arguments)])
        except Exception:
            key = fingerprint(["invalid_arguments", tool.name, call.arguments])
        return _Receipt(call_id, tool.name, "invalid_arguments", key)


def prepare_batch(
    task: Task,
    tools: dict[str, Tool],
    calls: list[Call],
    visible: dict[str, str],
    call_ids: Iterable[int],
) -> list[_Prepared | _Receipt]:
    """Both gateways use the same checks, including deduplication after defaults."""
    seen = set()
    batch = []
    ids = iter(call_ids)
    for call in calls:
        entry = _prepare(task, tools, call, visible, len(calls) > 1, next(ids))
        if isinstance(entry, _Prepared):
            if entry.key in seen:
                entry = _Receipt(entry.call_id, entry.tool.name, "duplicate", entry.key)
            seen.add(entry.key)
        batch.append(entry)
    return batch


def revalidate(task: Task, proposal: _Prepared, call_id: int) -> _Prepared | None:
    tool = proposal.tool
    current = grant(tool, task)
    if not current or current != proposal.revision or tool.name not in task.tools:
        return None
    try:
        ready = _parse(tool, proposal.source, task.scope, current, call_id)
        if (
            ready.key == proposal.key
            and ready.arguments == proposal.arguments
            and encode(_public(proposal.params)) == ready.arguments
            and encode(_public(ready.params)) == ready.arguments
        ):
            return ready
    except Exception:
        pass
    return None


class ToolExecutor:
    def __init__(
        self,
        run: Run,
        step: Step,
        work: WorkingMemory,
        tools: dict[str, Tool],
        slots: asyncio.Semaphore | Permit,
    ):
        self.run = run
        self.step = step
        self.work = work
        self.task = work.task
        self.tools = tools
        self.slots = slots

    def _reject(self, receipt: _Receipt):
        self.run.emit(
            "tool.rejected",
            self.step,
            call_id=receipt.call_id,
            tool=receipt.name,
            reason=receipt.status,
            fingerprint=receipt.key
            if receipt.status in {"duplicate", "approval_declined", "stale_or_denied"}
            else "",
        )
        return receipt

    async def execute(self, calls: list[Call], visible: dict[str, str], ask):
        batch = prepare_batch(self.task, self.tools, calls, visible, self.run.ids)
        expires = None
        # Admissions and budget checks are repeated *after* the human wait.
        if (
            len(batch) == 1
            and isinstance(p := batch[0], _Prepared)
            and (p.tool.policy is Policy.REQUIRE_APPROVAL)
        ):
            self.run.ledger.check_tool(p.tool.cost_micros, False)
            expires = monotonic() + self.run.limits.human_timeout_s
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
                batch[0] = _Receipt(p.call_id, p.tool.name, "approval_declined", p.key)
        for entry in batch:
            if isinstance(entry, _Receipt):
                self._reject(entry)

        # asyncio.gather alone propagates the first exception while siblings keep running.
        # Drain all dispatched calls before handing a terminal task to the scheduler.
        async def process(entry):
            if isinstance(entry, _Receipt):
                return entry
            return await self._invoke(entry, expires)

        results = await asyncio.gather(*(process(p) for p in batch), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        self.work.feedback_for(
            [r.feedback() for r in results],
            [item for r in results for item in r.items],
            tuple(r.key for r in results),
        )

    async def _invoke(self, proposal: _Prepared, expires: float | None) -> _Receipt:
        tool = proposal.tool
        run = self.run
        previous = None
        for attempt in range(tool.retries + 1):
            call_id = proposal.call_id if not attempt else next(run.ids)
            async with self.slots:
                await self.work.verify(run)
                # Never rely on an earlier check across a slot or human wait.
                ready = revalidate(self.task, proposal, call_id)
                if not ready:
                    return self._reject(
                        _Receipt(call_id, tool.name, "stale_or_denied", proposal.key)
                    )
                run.check()
                # An on-time reply can still expire in a run, task or tool queue.
                if expires is not None and monotonic() >= expires:
                    raise Exhausted("human_timeout")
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
