"""Contract and loop tests. All tasks and model responses here are synthetic."""

import asyncio
import json
from dataclasses import replace
from io import StringIO

import pytest
from pydantic import BaseModel, Field

from agentx.llm import FakeModel, ModelError, Reply, decode, encode
from agentx.observability import MemoryExporter, Observability
from agentx.runtime import (
    Item,
    Limits,
    Policy,
    RetryableToolError,
    Runtime,
    Status,
    Task,
    Tool,
    action_schema,
)


class Args(BaseModel):
    page: int = Field(ge=1)
    section: str = "main"


def action(kind="finish", **fields):
    return {
        "action": kind,
        "calls": [],
        "answer": "candidate" if kind in ("finish", "insufficient") else "",
        "refs": [],
        "question": "",
        "options": [],
        "reason": "",
        **fields,
    }


def read(page=1, name="read", raw=None):
    return dict(name=name, arguments=encode(dict(page=page)) if raw is None else raw)


def batch(*calls):
    return action("tools", calls=list(calls))


class Script(FakeModel):
    def __init__(self, *actions):
        self.requests = []
        self.actions = iter(actions)
        super().__init__(self.turn)

    def turn(self, req):
        self.requests.append(decode(req.data))
        return next(self.actions)


async def manual(args):
    return (Item(f"p{args.page}", "valid at noon, except on Sundays", "原文" * 400),)


BASE = Tool("read", "open a manual page", Args, manual)
PLAN = Task("check", "review the guide", ("read",))


async def execute(script, tool=BASE, plan=PLAN, **limits):
    rt = Runtime(script, (tool,))
    return await rt.wait(rt.submit((plan,), limits=Limits(**limits)))


@pytest.mark.asyncio
async def test_real_loop_chooses_next_page_then_reopens_without_losing_counterexample():
    memory = Item("m.1", "Look for the appendix, not an order")
    extra = Item("m.2", "No exceptions in this edition only")
    locator = Item("index", "Seasonal limits apply")
    verified = []

    async def recall(goal):
        assert goal == PLAN.goal
        return (memory,)

    async def active(args):
        return (memory, extra)

    async def verify(items):
        verified.append(items)
        return True

    provider = Script(
        batch(read()),
        batch(read(2)),
        batch(read(name="search_memory")),
        batch(read()),
        action(refs=["m.2", "p1", "p2"]),
    )
    tools = (BASE, replace(BASE, name="search_memory", invoke=active))
    task = replace(
        PLAN,
        initial=(locator,),
        tools=("read", "search_memory"),
        recall=recall,
        verify=verify,
        require_refs=True,
    )
    rt = Runtime(provider, tools)
    run_id = rt.submit((task,))
    result = await rt.wait(run_id)
    assert result.status == Status.COMPLETED
    assert result.tasks[0].refs == ("m.2", "p1", "p2")
    assert verified and extra in verified[-1]
    assert result.budget.calls == 5 and result.budget.tools == 4
    first, second, third, fourth, last = provider.requests
    assert first["selection"]["memory"] == ["m.1"]
    assert first["selection"]["initial"] == ["index"]
    assert second["feedback"][0]["arguments"] == {"page": 1}
    assert second["feedback"][0]["refs"] == ["p1"]
    assert second["feedback"][0]["call_id"] in [
        e.call_id for e in result.events if e.kind == "tool.completed"
    ]
    assert third["selection"]["trimmed"] == {"p1": "older"}
    assert third["selection"]["candidate_bytes"] > third["selection"]["input_bytes"]
    assert len([r for r in fourth["items"] if r["ref"] == "m.1"]) == 1
    assert last["selection"]["reopened"] == ["p1"]
    assert next(x for x in last["items"] if x["ref"] == "p1")["detail"] == "原文" * 400
    for r in provider.requests[1:]:
        row = next(x for x in r["items"] if x["ref"] == "p1")
        assert "except on Sundays" in row["summary"]
    assert len([e for e in result.events if e.kind == "memory.recalled"]) == 5
    assert tuple([e async for e in rt.watch(run_id)]) == result.events
    assert rt.get_result(run_id) == result
    rt.forget(run_id)
    with pytest.raises(KeyError):
        rt.get_status(run_id)


def test_output_schema_requires_every_field():
    schema = action_schema()
    for obj in (schema, schema["$defs"]["Call"]):
        assert not obj["additionalProperties"]
        assert set(obj["required"]) == obj["properties"].keys()
    schema.clear()
    assert action_schema()["required"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "proposal,reason",
    [
        (action(), "finish"),
        (action("insufficient"), "insufficient"),
        (action(refs=["fiction"]), "invalid_refs"),
        (action("insufficient", refs=["fiction"]), "invalid_refs"),
        (action(answer="   "), "invalid_output"),
        (action("approve"), "invalid_output"),
        (action(approved=True), "invalid_output"),
        (action("tools", calls=[read()], budget=100), "invalid_output"),
        (action(calls=[read()]), "invalid_output"),
        (action(refs=["p", "p"]), "invalid_output"),
        (action("ask_human"), "invalid_output"),
        (batch(), "invalid_output"),
        (batch(*([read()] * 9)), "invalid_output"),
    ],
)
async def test_direct_decisions_and_mixed_or_out_of_scope_actions(proposal, reason):
    result = await execute(Script(proposal))
    assert result.reason == reason
    assert result.status == {
        "finish": Status.COMPLETED,
        "insufficient": Status.INSUFFICIENT,
    }.get(reason, Status.FAILED)
    assert result.budget.calls == 1 and result.budget.tools == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["ask_human", "tools"])
async def test_nonterminal_proposal_with_visible_citation_never_reaches_host_or_tool(kind):
    instructions = []

    def propose(req):
        instructions.append(req.instructions)
        if len(instructions) == 1:
            return batch(read())
        assert decode(req.data)["items"][0]["ref"] == "p1"
        if kind == "ask_human":
            return action(kind, question="Which day?", reason="Check hours", refs=["p1"])
        return action(kind, calls=[read(2)], refs=["p1"])

    result = await execute(FakeModel(propose), human_timeout_s=0.1)
    assert result.status == Status.FAILED and result.reason == "invalid_output"
    assert result.budget.calls == 2 and result.budget.tools == 1
    assert not result.budget.questions and not result.tasks[0].refs
    assert not any(event.kind == "human.requested" for event in result.events)
    assert 'For both ask_human and tools, set refs to [] and answer to ""' in " ".join(
        instructions[-1].split()
    )


@pytest.mark.asyncio
async def test_missing_required_citation_is_not_an_answer():
    plan = replace(PLAN, require_refs=True)
    assert (await execute(Script(action()), plan=plan)).reason == "invalid_refs"
    assert (
        await execute(Script(action("insufficient")), plan=plan)
    ).status == Status.INSUFFICIENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call,allowed,tool,code",
    [
        (read(name="invented"), ("read",), BASE, "not_available"),
        (read(), (), BASE, "not_available"),
        (read(), ("read",), replace(BASE, policy=Policy.DENY), "not_available"),
        (read(), ("read",), replace(BASE, permission="owner"), "not_available"),
        (read(), ("read",), replace(BASE, authorize=lambda: None), "not_available"),
        (read(0), ("read",), BASE, "invalid_arguments"),
        (read("1"), ("read",), BASE, "invalid_arguments"),
        (read(True), ("read",), BASE, "invalid_arguments"),
        (read(raw='{"page":1,"policy":"allow"}'), ("read",), BASE, "invalid_arguments"),
        (read(raw='{"page":1,"page":2}'), ("read",), BASE, "invalid_arguments"),
        (read(raw='{"page":NaN}'), ("read",), BASE, "invalid_arguments"),
        (read(raw="[]"), ("read",), BASE, "invalid_arguments"),
    ],
)
async def test_rejected_calls_are_visible_but_not_executed(call, allowed, tool, code):
    script = Script(batch(call), action("insufficient"))
    result = await execute(script, tool, replace(PLAN, tools=allowed))
    assert result.budget.tools == 0
    assert result.status == Status.INSUFFICIENT
    (feedback,) = script.requests[1]["feedback"]
    assert feedback["status"] == code and feedback["arguments"] is None
    assert any(e.kind == "tool.rejected" and e.reason == code for e in result.events)


@pytest.mark.asyncio
async def test_only_visible_references_currently_valid_are_admitted():
    permitted = True

    async def verify(items):
        return permitted

    def revoke(request):
        nonlocal permitted
        permitted = False
        return action(refs=["index"])

    result = await execute(
        FakeModel(revoke), plan=replace(PLAN, verify=verify, initial=(Item("index", "ok"),))
    )
    assert result.reason == "permission" and not result.tasks[0].answer

    grants = ["v1"]

    class Changed(Script):
        def turn(self, r):
            grants[0] = "v2"
            return super().turn(r)

    changed = Changed(batch(read()), action("insufficient"))
    assert (
        await execute(changed, replace(BASE, authorize=lambda: grants[0]))
    ).budget.tools == 0
    assert changed.requests[-1]["feedback"][0]["status"] == "denied"


@pytest.mark.asyncio
async def test_revoke_between_tool_and_next_model_request():
    grants = ["v1"]

    async def recall(goal):
        if len(provider.requests):
            grants[0] = None
        return ()

    provider = Script(batch(read()), action(refs=["p1"]))
    result = await execute(
        provider, replace(BASE, authorize=lambda: grants[0]), replace(PLAN, recall=recall)
    )
    assert result.reason == "permission" and len(provider.requests) == 1


@pytest.mark.asyncio
async def test_ambiguous_item_does_not_change_a_past_reference():
    plan = replace(PLAN, initial=(Item("p1", "old edition", version="2"),))
    result = await execute(Script(batch(read()), action(refs=["p1"])), plan=plan)
    assert result.reason == "permission" and result.budget.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,expected",
    [
        ("crash", "failed"),
        ("denied", "denied"),
        ("slow", "timeout"),
        ("invalid", "invalid_result"),
        ("duplicate", "invalid_result"),
        ("large", "invalid_result"),
    ],
)
async def test_tool_failure_is_not_an_authoritative_finding(error, expected):
    cleaned = []

    async def bad(args):
        try:
            if error == "crash":
                raise RuntimeError("private")
            if error == "denied":
                raise PermissionError("private")
            if error == "slow":
                await asyncio.Event().wait()
            if error == "invalid":
                return ("private",)
            item = Item("key", "private" * 30)
            return (item, item) if error == "duplicate" else (item,)
        finally:
            cleaned.append(True)

    script = Script(batch(read()), action("insufficient"))
    result = await execute(
        script,
        replace(BASE, invoke=bad, timeout_s=0.05, max_bytes=100 if error == "large" else 1024),
    )
    assert result.status == Status.INSUFFICIENT
    assert result.budget.tools == 1 and cleaned == [True]
    assert script.requests[1]["feedback"][0]["status"] == expected
    assert "private" not in encode(script.requests[1])
    assert not script.requests[1]["items"]


@pytest.mark.asyncio
async def test_transient_read_retry_has_a_distinct_linked_call_and_new_charge():
    count = 0

    async def transient(args):
        nonlocal count
        count += 1
        if count == 1:
            raise RetryableToolError
        return await manual(args)

    tool = replace(BASE, invoke=transient, retries=1, cost_micros=8)
    result = await execute(Script(batch(read()), action(refs=["p1"])), tool, max_cost_micros=16)
    assert result.status == Status.COMPLETED and result.budget.cost_micros == 16
    assert result.budget.tools == 2 and result.budget.retries == 1
    first, second = [e for e in result.events if e.kind == "tool.started"]
    assert first.call_id == second.retry_of != second.call_id
    count = 0
    result = await execute(Script(batch(read())), tool, max_retries=0, max_cost_micros=16)
    assert result.reason == "retries" and count == 1


@pytest.mark.asyncio
async def test_stalls_compare_parameters_stable_refs_and_pagination():
    repeated = Script(
        batch(read()),
        batch(read(raw='{"section":"main", "page":1}')),
        batch(read()),
        batch(read()),
    )
    result = await execute(repeated, input_bytes=4400)
    assert result.status == Status.NO_PROGRESS
    assert repeated.requests[-1]["warning"]
    assert repeated.requests[1]["selection"]["trimmed"] == {"p1": "budget"}
    assert {e.reason for e in result.events if e.kind == "progress.stalled"} == {"action"}

    async def aliases(args):
        return await manual(Args(page=1))

    result = await execute(
        Script(*(batch(read(i)) for i in range(1, 5))), replace(BASE, invoke=aliases)
    )
    assert result.status == Status.NO_PROGRESS
    assert {e.reason for e in result.events if e.kind == "progress.stalled"} == {"result"}
    result = await execute(Script(*(batch(read(i)) for i in (1, 2, 1, 2))))
    assert result.reason == "oscillation"
    pages = Script(*(batch(read(i)) for i in (1, 2, 3, 4)), action(refs=["p4"]))
    assert (await execute(pages, max_stalls=1)).status == Status.COMPLETED


@pytest.mark.asyncio
async def test_fail_closed_on_context_overflow_and_broken_wire_sizing():
    class Oversized(Script):
        def input_size(self, req):
            return 50000

    class Drifting(Script):
        size = 7000

        def input_size(self, req):
            self.size += 1
            return self.size

    for provider in (Oversized(action()), Drifting(action())):
        result = await execute(provider)
        assert result.reason == "context" and not provider.requests

    plan = replace(PLAN, initial=(Item("must", "mandatory" * 1000),))
    assert (await execute(Script(action()), plan=plan, input_bytes=5000)).reason == "context"


@pytest.mark.asyncio
async def test_dynamic_wire_budget_counts_all_inputs():
    class Native(Script):
        def input_size(self, request):
            return (
                len(encode([request.instructions, request.data, request.schema]).encode())
                + 1753
            )

        async def generate(self, request):
            assert self.input_size(request) == decode(request.data)["selection"]["input_bytes"]
            return await super().generate(request)

    result = await execute(Native(batch(read()), action(refs=["p1"])), input_bytes=6500)
    assert result.status == Status.COMPLETED
    assert all(e.input_bytes <= 6500 for e in result.events if e.kind == "context.built")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault,reason,unknown",
    [
        ("transport", "transport", True),
        ("timeout", "timeout", True),
        ("refused", "refusal", False),
        ("bad", "invalid_output", False),
        ("usage", "response", True),
        ("partial", "response", True),
        ("identity", "response", False),
        ("model", "response", False),
        ("overspend", "overspend", False),
        ("budget", "budget", True),
    ],
)
async def test_model_faults_preserve_charges_without_implicit_retries(fault, reason, unknown):
    class Fault(Script):
        async def generate(self, request):
            if fault == "transport":
                raise RuntimeError("private")
            if fault == "timeout":
                await asyncio.Event().wait()
            if fault == "budget":
                raise ModelError("budget")
            return Reply(
                '{"action":"finish","action":"tools"}' if fault == "bad" else encode(action()),
                None if fault == "identity" else "other" if fault == "model" else self.model,
                None if fault == "usage" else 10,
                None if fault in {"usage", "partial"} else 5000 if fault == "overspend" else 8,
                "refusal" if fault == "refused" else "completed",
            )

    result = await execute(Fault(), model_timeout_s=0.03)
    assert result.status == (
        Status.EXHAUSTED if fault in ("overspend", "budget") else Status.FAILED
    )
    assert result.reason == reason and result.budget.calls == 1
    assert bool(result.budget.unanswered_calls) == unknown
    assert result.budget.held_tokens == (65536 if unknown else 0)
    if not unknown:
        assert result.budget.input_tokens == 10


@pytest.mark.asyncio
async def test_private_values_and_export_failure_do_not_reach_diagnostics():
    secret = "synthetic-private-marker"

    class Broken(MemoryExporter):
        async def export(self, spans):
            await super().export(spans)
            raise RuntimeError(secret)

    async def fail(args):
        raise ValueError(secret)

    stream = StringIO()
    export = Broken()
    async with Observability(stream=stream, exporter=export) as obs:
        provider = Script(
            batch(read(raw=encode(dict(page=1, section=secret)))),
            action("insufficient", answer=secret),
        )
        rt = Runtime(provider, (replace(BASE, invoke=fail),), obs=obs)
        result = await rt.wait(rt.submit((replace(PLAN, goal=secret),)))
    assert obs.stats.export_errors and result.status == Status.INSUFFICIENT
    assert result.tasks[0].answer == secret
    assert secret not in stream.getvalue() + repr(result) + repr(
        [s.to_json() for s in export.spans]
    )
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert {r["operation"] for r in rows} == {
        "runtime.run",
        "runtime.task",
        "runtime.context",
        "runtime.model",
        "runtime.tool",
    }
    assert {r["run_id"] for r in rows} == {result.run_id}
    assert len({r["trace_id"] for r in rows}) == 1
    assert result.budget.calls == 2 and result.budget.tools == 1


@pytest.mark.asyncio
async def test_one_batch_does_not_spend_two_calls_on_equal_effective_parameters():
    model = Script(batch(read(), read(raw='{"section":"main","page":1}')), action(refs=["p1"]))
    result = await execute(model, max_tools=1)
    assert result.status == Status.COMPLETED and result.budget.tools == 1
    assert [i["status"] for i in model.requests[1]["feedback"]] == ["ok", "duplicate"]


@pytest.mark.asyncio
async def test_falsey_verifier_is_never_skipped():
    class Denied:
        def __bool__(self):
            return False

        async def __call__(self, items):
            return False

    result = await execute(Script(action()), plan=replace(PLAN, verify=Denied()))
    assert result.reason == "permission" and not result.budget.calls
