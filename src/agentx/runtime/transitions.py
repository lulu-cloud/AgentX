"""Apply a committed action once. These transitions do no I/O."""

import secrets

from agentx.llm import decode
from agentx.runtime import review
from agentx.runtime.budget import Exhausted
from agentx.runtime.checkpoint import (
    Checkpoint,
    Interaction,
    Invocation,
    Proposal,
    TaskState,
    micros,
)
from agentx.runtime.context import WorkingMemory
from agentx.runtime.contracts import Action, Item, Policy, Task, Tool
from agentx.runtime.settlement import items_of
from agentx.runtime.store import InvalidCheckpoint
from agentx.runtime.tools import _Prepared, _Receipt, prepare_batch, revalidate
from agentx.runtime.work_state import dump_work

type Batch = list[_Prepared | _Receipt]


def _ask(state: Checkpoint, task: TaskState, now: int, **values):
    ledger = state.ledger()
    ledger.question()
    q = Interaction(
        run_id=state.run_id,
        # Local sequence numbers from two runs are interchangeable at a UI boundary.
        request_id=secrets.randbits(63) or 1,
        task_id=task.task_id,
        attempt_id=task.attempt_id,
        iteration=task.iteration,
        scope=task.plan["scope"],
        created_us=now,
        expires_us=min(state.deadline_us, now + micros(ledger.limits.human_timeout_s)),
        binding=state.binding,
        **values,
    )
    task.question = q.request_id
    state.humans.append(q)
    task.status = "waiting_human"


def _ack(q: Interaction, now: int):
    if now >= q.expires_us:
        raise Exhausted("human_timeout")
    if q.status != "answered" or not q.responded_us:
        raise PermissionError("not approved")
    q.status = "consumed"
    q.consumed_us = now


def prepare_tool(task: Task, tools: dict[str, Tool], t: TaskState) -> _Prepared:
    proposal = t.ready()
    if not proposal:
        raise InvalidCheckpoint("missing proposal")
    (entry,) = prepare_batch(task, tools, [proposal.call], t.visible, [proposal.call_id])
    if (
        not isinstance(entry, _Prepared)
        or entry.key != proposal.key
        or entry.tool.name != proposal.name
        or entry.revision != proposal.revision
    ):
        raise PermissionError("stale proposal")
    verified = revalidate(task, entry, proposal.call_id)
    if verified is None:
        raise PermissionError("stale grant")
    return verified


def approved(
    state: Checkpoint, t: TaskState, ready: _Prepared, now: int, *, consume: int | None = None
):
    p = t.ready()
    if ready.tool.policy is Policy.ALLOW and not t.question:
        return
    if ready.tool.policy is not Policy.REQUIRE_APPROVAL or not t.question or not p:
        raise PermissionError("not approved")
    q = state.interaction(t.question)
    if now >= q.expires_us:
        raise Exhausted("human_timeout")
    if not (
        q.kind == "approval"
        and q.status == "answered"
        and q.approved is True
        and q.binding == state.binding
        and q.scope == t.plan["scope"]
        and q.iteration == t.iteration
        and q.operation == state.operation(t, p.index)
        and q.fingerprint == p.key == ready.key
        and q.tool == ready.tool.name
        and q.version == ready.tool.version
        and q.cost_micros == ready.tool.cost_micros
        and q.grant == ready.revision
        and q.arguments == ready.arguments
    ):
        raise PermissionError("not approved")
    if consume:
        _ack(q, now)
        q.call_id = consume
        t.question = None


def use_response(state: Checkpoint, t: TaskState, work: WorkingMemory, now: int):
    q = state.interaction(t.question)
    _ack(q, now)
    if q.kind == "clarification":
        work.human.append(dict(question=q.question, answer=q.answer))
        t.work = dump_work(work)
    elif q.approved is False:
        t.ready().status = "approval_declined"
    else:
        raise InvalidCheckpoint("approval consumed without dispatch")
    t.question = None
    t.status = "running"
    state.mark("human.consumed")


def _model(
    state: Checkpoint,
    t: TaskState,
    call: Invocation,
    work: WorkingMemory,
    now: int,
    batch: Batch,
):
    if call.error:
        t.finish("failed", call.error, now)
        return
    action = Action.model_validate(call.result["action"])
    if call.review_target:
        review.decide(state, t, work, call, action, now)
    elif action.action == "ask_human":
        _ask(
            state,
            t,
            now,
            kind="clarification",
            question=action.question,
            reason=action.reason,
            options=action.options,
        )
    elif action.action == "tools":
        for i, (source, entry) in enumerate(zip(action.calls, batch, strict=True)):
            valid = isinstance(entry, _Prepared)
            p = Proposal(
                index=i,
                call=source,
                call_id=state.allocate(),
                key=entry.key,
                status="ready" if valid else entry.status,
                name=entry.tool.name if valid else entry.name,
                revision=entry.revision if valid else "",
            )
            t.proposals.append(p)
            if valid and entry.tool.policy is Policy.REQUIRE_APPROVAL:
                tool = entry.tool
                state.ledger().check_tool(tool.cost_micros, False)
                _ask(
                    state,
                    t,
                    now,
                    kind="approval",
                    question=tool.description,
                    arguments=entry.arguments,
                    fingerprint=p.key,
                    tool=p.name,
                    grant=p.revision,
                    version=tool.version,
                    cost_micros=tool.cost_micros,
                    operation=state.operation(t, i),
                )
    else:
        complete = action.action == "finish"
        if not work.sent.issuperset(action.refs) or (
            complete and work.task.require_refs and not action.refs
        ):
            t.finish("failed", "invalid_refs", now)
            return
        if work.task.review:
            review.submit(state, t, work, call, action, now)
            return
        t.answer, t.refs, t.result_call = action.answer, action.refs, call.call_id
        call.result_refs = t.refs
        t.finish("completed" if complete else "insufficient_information", action.action, now)


def _tool(
    t: TaskState,
    call: Invocation,
    tools: dict[str, Tool],
    work: WorkingMemory,
):
    p = t.ready()
    if not p or p.key != call.fingerprint or p.call_id != call.call_id:
        raise InvalidCheckpoint("tool mismatch")
    tool = tools[p.name]
    if (
        call.error == "retryable"
        and p.retries < tool.retries
        and tool.read_only
        and tool.policy is Policy.ALLOW
    ):
        p.retries += 1
        p.retry_of = call.call_id
        return
    p.status = call.error or "ok"
    if p.status == "ok":
        p.items = call.result["items"]
        call.result_refs = [i.ref for i in items_of(call.result)]
        work.grants[p.name] = (tool, p.revision)
        t.work = dump_work(work)


def apply_result(
    state: Checkpoint,
    t: TaskState,
    work: WorkingMemory,
    tools: dict[str, Tool],
    now: int,
    batch: Batch,
):
    call = state.invocation(t.current)
    if call.stage != "received":
        raise InvalidCheckpoint("missing receipt")
    if call.error in ("timeout", "permission"):
        t.finish("failed", call.error, now)
    elif call.kind == "model":
        _model(state, t, call, work, now, batch)
    else:
        _tool(t, call, tools, work)
    t.current = None
    call.stage, call.result = "applied", None
    if not t.proposals:
        t.visible.clear()
    if t.status == "waiting_human":
        state.mark("human.requested")
    elif t.ended_us:
        state.mark("task." + t.status)
    else:
        state.mark(f"{call.kind}.applied")


def feedback(state: Checkpoint, t: TaskState, work: WorkingMemory, now: int):
    entries = []
    rows = []
    for p in t.proposals:
        entries.append(
            dict(
                call_id=p.call_id,
                name=p.name,
                status=p.status,
                arguments=decode(p.call.arguments) if p.status == "ok" else None,
                refs=[i["ref"] for i in p.items],
            )
        )
        rows.extend(Item(**i) for i in p.items)
    work.feedback_for(entries, rows, tuple(p.key for p in t.proposals))
    t.proposals.clear()
    t.work = dump_work(work)
    if reason := work.stalled(state.limits["max_stalls"]):
        t.finish("no_progress", reason, now)
    else:
        review.intervene(state, t, work)
    t.visible.clear()
    state.mark("work.updated")
