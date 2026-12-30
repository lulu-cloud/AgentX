"""Initial planning inside the one Run. No private scheduler, retry loop or model client."""

from dataclasses import asdict, replace
from time import monotonic

from agentx.llm import ModelError, encode, fingerprint
from agentx.runtime.budget import Exhausted
from agentx.runtime.checkpoint import Checkpoint, TaskState
from agentx.runtime.contracts import Limits
from agentx.runtime.planning.compiler import check_capacity
from agentx.runtime.planning.context import build_request
from agentx.runtime.planning.records import Approval, Attempt, Version, as_balance, plan_id
from agentx.runtime.planning.validation import InvalidPlan, Validator
from agentx.runtime.store import InvalidCheckpoint
from agentx.runtime.transitions import _ack, _ask
from agentx.runtime.work_state import definition


def request(state: Checkpoint, host, run, provider, share):
    log = state.planning
    previous = log.attempts[-1] if log.attempts and log.attempts[-1].errors else None
    ctx = host.planning.with_answers(state.humans)
    req = build_request(
        log.phase,
        ctx,
        run.limits,
        state.budget(),
        errors=previous.errors if previous else None,
        previous=previous.raw if previous else "",
        remaining_seconds=max(0, int(run.deadline - monotonic())),
    )
    before = fingerprint(asdict(req))
    size = len(encode([req.instructions, req.data, req.schema]).encode())
    share(req)
    try:
        measure = getattr(provider, "input_size", None)
        wire = measure(req) if measure is not None else size
    except ModelError:
        raise
    except Exception:
        raise ModelError("configuration") from None
    if before != fingerprint(asdict(req)):
        raise PermissionError("changed request")
    if type(wire) is not int or wire <= 0 or max(size, wire) > run.limits.input_bytes:
        raise Exhausted("context")
    run.check()
    return req


def _validate(host, state, attempt, budget):
    """Same validation for admission and recovery using the original balance."""
    ctx = host.planning.with_answers(state.humans)
    limits = Limits(**state.limits)
    original = as_balance(budget)
    if host.planning.require_approval and not host.planning.route_only:
        budget = replace(budget, questions=budget.questions + 1)
    validator = Validator(
        ctx,
        limits,
        budget,
        priced_roles=frozenset(r for r, d in state.routes.items() if not d.subscription),
        route_only=host.planning.route_only,
    )
    if attempt.role == "router":
        decision = validator.route(attempt.raw)
        if decision.route != "SINGLE_TASK" or host.planning.route_only:
            return decision, None, ()
        draft = validator.single(decision)
    else:
        decision, draft = None, validator.plan(attempt.raw)
    tasks = host.planning.compile(ctx, draft)
    check_capacity(tasks, host.tools, limits)
    version = Version(
        plan_id=plan_id(state),
        source_call=attempt.call_id,
        definition=draft,
        execution_seal=host.seal(tasks, limits),
        inputs=fingerprint(ctx.snapshot()),
        budget=original,
    )
    return decision, version, tasks


def restore(state: Checkpoint, host):
    """Derive the same executable tasks from the actual accepted receipt."""
    log = state.planning
    if not log.proposed:
        if log.phase == "direct":
            decision, _, _ = _validate(host, state, log.attempts[-1], state.budget())
            if decision.route != "DIRECT_RESPONSE" or log.route_only:
                raise PermissionError("answer not authorized")
        return (host.planning.controller(),)
    budget = log.proposed.balance()
    _, rebuilt, tasks = _validate(host, state, log.attempts[-1], budget)
    if rebuilt != log.proposed:
        raise PermissionError("changed plan")
    if log.approval:
        return tasks
    return (host.planning.controller(),)


def check_balance(state):
    version = state.planning.proposed
    # The question itself consumes one slot. A late usage proof may only
    # settle the exact original tickets within their full reservation.
    original = version.balance()
    expected = replace(original, questions=original.questions + 1)
    if state.frozen:
        raise PermissionError("budget frozen")
    if state.budget() == expected:
        return
    outstanding = set(original.unanswered_calls)
    prior = state.model_copy(
        update={
            "calls": [
                c.model_copy(update={"metered_us": 0}) if c.call_id in outstanding else c
                for c in state.calls
            ]
        }
    )
    if prior.budget() != expected:
        raise PermissionError("approval balance changed")


def _install(state, tasks, now, question=None):
    """Consume consent and allocate the V1 attempts in one existing store transaction."""
    log = state.planning
    if (
        log.approval
        or state.retired
        or not tasks
        or log.needs_approval != bool(question)
        or (question and (question.status != "consumed" or question.approved is not True))
    ):
        raise InvalidCheckpoint("invalid plan transition")
    version = log.proposed
    digest = version.digest(state)
    t = state.tasks[0]
    t.answer, t.result_call = digest, version.source_call
    t.finish("completed", "approved", now)
    state.retired = t
    state.tasks = [
        TaskState(task_id=state.allocate(), attempt_id=state.allocate(), plan=definition(task))
        for task in tasks
    ]
    log.phase = "approved"
    log.approval = Approval(
        digest=digest,
        request_id=question.request_id if question else None,
        approved_us=now,
        tasks=[[task.task_id, task.attempt_id] for task in state.tasks],
    )
    state.mark("plan.approved")


def consume(state: Checkpoint, host, now: int):
    t = state.tasks[0]
    log = state.planning
    q = state.interaction(t.question)
    _ack(q, now)
    t.question, t.status = None, "running"
    if q.kind == "clarification":
        # A clarified goal is routed again in this Run. It has no fresh budget.
        state.mark("route.clarified")
        return
    if q.approved is False:
        log.phase = "rejected"
        state.close("cancelled", "plan_rejected", now)
        return
    check_balance(state)
    _, version, tasks = _validate(host, state, log.attempts[-1], log.proposed.balance())
    if version != log.proposed:
        raise PermissionError("stale confirmation")
    _install(state, tasks, now, q)


def apply(state: Checkpoint, host, now: int):
    log, t = state.planning, state.tasks[0]
    c = state.invocation(t.current)
    if c.stage != "received" or c.role != log.phase:
        raise InvalidCheckpoint("unexpected planning receipt")
    body = c.result
    c.stage, c.result, t.current = "applied", None, None
    if c.error:
        state.close("failed", c.error, now)
        return
    attempt = Attempt(call_id=c.call_id, role=c.role, raw=body["text"])
    log.attempts.append(attempt)
    try:
        decision, version, tasks = _validate(host, state, attempt, state.budget())
    except InvalidPlan as error:
        attempt.errors = error.errors
        if log.repairs > log.max_repairs:
            log.phase = "invalid"
            state.close("failed", "invalid_plan", now)
        else:
            state.mark("plan.repair")
        return
    if log.route_only:
        log.phase = "routed"
        state.close("cancelled", "route_only", now)
    elif decision and decision.route == "DIRECT_RESPONSE":
        log.phase = "direct"
        t.answer, t.result_call = decision.answer, c.call_id
        t.finish("completed", "direct", now)
        state.close("completed", "direct", now)
    elif decision and decision.route == "CLARIFICATION":
        try:
            if len(host.planning.with_answers(state.humans).clarifications) >= 64:
                raise Exhausted("questions")
            _ask(
                state,
                t,
                now,
                kind="clarification",
                question=decision.question,
                reason=decision.reason,
            )
        except Exhausted:
            state.close("budget_exhausted", "questions", now)
            return
        state.mark("route.clarification")
    elif decision and decision.route == "PLANNED_TASK":
        log.phase = "planner"
        state.mark("plan.requested")
    elif log.needs_approval:
        _ask(
            state,
            t,
            now,
            kind="approval",
            question="确认按所示目标、工具范围与预算执行本次固定计划 V1？",
            tool="plan",
            version="1",
            arguments=encode(version.model_dump()),
            operation=version.plan_id,
            fingerprint=version.digest(state),
        )
        log.proposed, log.phase = version, "confirmation"
        state.mark("plan.confirmation")
    else:
        log.proposed = version
        _install(state, tasks, now)
