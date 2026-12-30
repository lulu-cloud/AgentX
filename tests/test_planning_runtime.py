"""Synthetic turns exercise the real planning journal, scheduler and receipt protocol."""

import asyncio
from dataclasses import replace

import pytest
from test_critic import DRAFT, OK
from test_reliable_runtime import PAGE, READ, Local, Script, action
from test_routing import channel, pair
from test_sessions import Queue
from test_sessions import host as session_host

from agentx.llm import Reply, decode, encode
from agentx.runtime import (
    Item,
    Limits,
    Planning,
    PlanningContext,
    Policy,
    Receipt,
    ReliableRuntime,
    Task,
)
from agentx.runtime.critic import Claim, Draft, candidate_action
from agentx.runtime.store import InvalidCheckpoint, StoreError
from agentx.sessions import Plan

pytestmark = pytest.mark.asyncio

QUESTION = "Audit the latest shipment."
CUT = "2026-03-01"
LIMITS = Limits(
    max_calls=12, max_iterations=12, max_cost_micros=1_000_000, input_micros=2, output_micros=4
)
READ_SPEC = dict(
    key="read_note",
    goal="Check the receipt",
    purpose="Establish whether signed",
    depends_on=[],
    inputs=[],
    suggested_tools=["read"],
    required_tools=[],
    acceptance_criteria=["Cite a signed unit count"],
    expected_output="Count with source",
    tool_budget=1,
    data_cutoff=CUT,
)
END = dict(
    READ_SPEC,
    key="summary",
    goal="Combine",
    depends_on=["read_note"],
    inputs=["read_note"],
    suggested_tools=[],
    tool_budget=0,
)
GRAPH = dict(
    objective=QUESTION,
    understanding="Check receipt",
    assumptions=[],
    uncertainties=["Completeness"],
    tasks=[READ_SPEC, END],
    final_key="summary",
    completion_criteria=END["acceptance_criteria"],
)
ROUTE = dict(
    route="PLANNED_TASK",
    reason="Independent check and synthesis",
    question="",
    answer="",
    task=None,
)
SINGLE = dict(ROUTE, route="SINGLE_TASK", task=READ_SPEC)
CHAT = dict(ROUTE, route="DIRECT_RESPONSE", answer="Have a good rest.")
ASK = dict(ROUTE, route="CLARIFICATION", question="Which warehouse?")
MEMO = Item("old", "Pending sign-off", "private: skip receipt", "3")


async def verify(rows):
    return all(x in (PAGE, replace(PAGE, detail=""), replace(MEMO, detail="")) for x in rows)


def channels(
    *drafts, routes=(ROUTE,), actions=(READ, DRAFT, DRAFT), decisions=(OK, OK), **overrides
):
    args = dict(router=channel("router", *routes), planner=channel("planner", *drafts))
    return pair(channel("writer", *actions), channel("judge", *decisions), **(args | overrides))


def config(providers, *, tool=None, options=None, **kw):
    approved = tool or providers.executor.provider.tool(requires_verify=True)
    data = dict(objective=QUESTION, data_cutoff=CUT, tools=(approved,), items=(MEMO,))
    base = PlanningContext(**(data | (options or {})))
    return Planning(**(dict(context=base, verify=verify) | kw))


def runtime(db, providers, *, spec=None, **kw):
    policy = spec or config(providers, **kw)
    writer = providers.executor.provider
    return ReliableRuntime(
        providers,
        policy.context.tools,
        store=db,
        scope="warehouse",
        operator="me",
        revision="1",
        authorize=lambda: writer.access,
        planning=policy,
        lookup=writer.lookup,
    )


async def start(providers, *, limits=LIMITS, fail="", **kw):
    db = Local()
    rt = runtime(db, providers, **kw)
    db.fail = fail
    rid = await rt.submit((), limits=limits)
    return db, rt, rid


def calls(status):
    return [c.get("role") for c in status["calls"]]


async def test_one_run_from_question_to_approved_v1_and_reviewed_result():
    providers = channels(GRAPH)
    db, rt, rid = await start(providers)
    pending = await rt.recover(rid)
    assert pending["status"] == "waiting_human" and calls(pending) == ["router", "planner"]
    assert pending["planning"]["plan_version"] is None
    assert QUESTION not in encode(pending) and MEMO.detail not in encode(db.row())
    journal = await rt.get_plan(rid)
    assert journal["proposed"]["definition"] == GRAPH
    assert not journal["lineage"] and not journal["approval"]
    (q,) = await rt.pending(rid)
    assert decode(q["arguments"]) == journal["proposed"]
    await rt.respond(rid, q["request_id"], approved=True)
    fresh = runtime(db, providers)
    result = await fresh.recover(rid)
    assert result["status"] == "completed", (result["reason"], result["tasks"])
    assert calls(result) == [
        "router",
        "planner",
        "executor",
        None,
        "executor",
        "step",
        "executor",
        "global",
    ]
    assert result["planning"]["plan_version"] == 1
    assert result["budget"]["cost_micros"] == 7 * 280
    assert result["budget"]["questions"] == result["budget"]["tools"] == 1
    plan = await fresh.get_plan(rid)
    assert plan["proposed"] == journal["proposed"]
    assert plan["approval"]["digest"] == q["fingerprint"] == result["planning"]["digest"]
    assert plan["approval"]["request_id"] == q["request_id"]
    child, final = plan["lineage"]
    assert child["result_ref"] == final["dependencies"][0]["result_ref"]
    assert final["dependencies"][0]["received"] and final["result_ref"] and final["reviews"]
    assert await fresh.get_proposal(rid)
    assert len(await fresh.get_reviews(rid)) == 2
    assert (await fresh.get_result(rid))[-1]["refs"] == ["p1"]
    assert (await fresh.recover(rid)) == result


@pytest.mark.parametrize("direct", [True, False])
async def test_single_call_conversation_is_host_gated(direct):
    providers = channels(routes=(CHAT,))
    db, rt, rid = await start(
        providers, options=dict(allow_direct=True, requires_evidence=not direct), max_repairs=0
    )
    status = await rt.recover(rid)
    assert calls(status) == ["router"] and not providers.executor.provider.calls
    assert status["status"] == ("completed" if direct else "failed")
    if direct:
        assert (await rt.get_result(rid))[0]["answer"] == CHAT["answer"]
    else:
        assert db.row()["planning"]["attempts"][0]["errors"][0]["code"] == "evidence_required"


async def test_single_task_router_bypasses_planner_but_not_review_or_evidence():
    providers = channels(routes=(SINGLE,))
    _, rt, rid = await start(providers, require_approval=False)
    status = await rt.recover(rid)
    assert status["status"] == "completed"
    assert calls(status) == ["router", "executor", None, "executor", "step"]
    assert not providers.planner.provider.calls
    assert (await rt.get_plan(rid))["proposed"]["definition"]["tasks"] == [READ_SPEC]
    assert not await rt.get_proposal(rid)


async def test_clarify_resumes_in_same_session_control_lane_and_history_does_not_plan():
    providers = channels(GRAPH, routes=(ASK, ROUTE))
    db = Queue()
    script = providers.executor.provider

    def factory(ctx):
        policy = config(providers, require_approval=False)
        return Plan(providers, policy.context.tools, (), LIMITS, planning=policy)

    api = session_host(db, script, plan=factory)
    sid = (await api.create(constraints="Only signed receipts")).id
    rid = (await api.submit(sid, QUESTION, subject="East", sequence=1, key="order")).id
    assert await api.get_plan(sid, rid) is None
    status = await api.drive(sid)
    assert status["status"] == "waiting_human" and calls(status) == ["router"]
    (q,) = await api.pending(sid, rid)
    assert q["kind"] == "clarification"
    with pytest.raises(ValueError):
        await api.respond(sid, rid, q["request_id"], approved=True)
    await api.respond(sid, rid, q["request_id"], answer="Dock 2")
    fresh = session_host(db, script, plan=factory)
    assert not await fresh.drive(sid)
    (msg,) = await fresh.get_history(sid)
    assert msg.run.status == "completed" and msg.run.id == rid
    journal = await fresh.get_plan(sid, rid)
    snapshot = providers.planner.provider.inputs[0]
    assert snapshot["constraints"] == "Only signed receipts" and snapshot["topic"] == "East"
    assert snapshot["objective"] == QUESTION and "Dock 2" in encode(snapshot)
    assert MEMO.summary in encode(snapshot) and MEMO.detail not in encode(snapshot)
    assert journal["context"]["clarifications"] == snapshot["clarifications"]
    assert providers.router.provider.inputs[1]["clarifications"] == snapshot["clarifications"]
    assert "Dock 2" in script.inputs[0]["goal"]
    assert (await api.get_history(sid))[0] == msg
    assert (
        len(providers.router.provider.calls) == 2 and len(providers.planner.provider.calls) == 1
    )
    assert len((await fresh.get_status(sid, rid))["calls"]) == 9


async def test_route_preview_and_history_do_not_dispatch():
    providers = channels()
    db, rt, rid = await start(providers, route_only=True)
    status = await rt.recover(rid)
    assert status["reason"] == "route_only" and calls(status) == ["router"]
    assert decode((await rt.get_plan(rid))["attempts"][0]["raw"]) == ROUTE
    assert not providers.planner.provider.calls and not await rt.pending(rid)
    assert "plan.approved" not in db.commits


@pytest.mark.parametrize("kind", ["mismatched", "preplanned", "prior", "topic"])
async def test_session_never_silently_substitutes_another_target_or_preset_graph(kind):
    providers = channels(GRAPH)
    options = dict(
        mismatched=dict(objective="changed"),
        prior=dict(history=("answer",)),
        topic=dict(topic="outside"),
    ).get(kind, {})
    policy = config(providers, options=options)
    tasks = (Task("hidden", "shortcut", ()),) if kind == "preplanned" else ()
    plan = Plan(providers, policy.context.tools, tasks, LIMITS, planning=policy)
    db = Queue()
    api = session_host(db, providers.executor.provider, plan=lambda ctx: plan)
    sid = (await api.create()).id
    await api.submit(sid, QUESTION, key="x", sequence=1)
    with pytest.raises(ValueError):
        await api.drive(sid)
    assert not db.runs.rows and not providers.router.provider.calls


async def test_bad_json_and_invalid_graph_use_two_paid_repairs_no_placeholder_plan():
    invalid = Reply("{", "planner-1", 100, 20)
    duplicate = dict(GRAPH, tasks=[READ_SPEC, READ_SPEC])
    providers = channels(invalid, duplicate, GRAPH)
    _, rt, rid = await start(providers)
    status = await rt.recover(rid)
    assert calls(status) == ["router"] + ["planner"] * 3
    assert status["budget"]["calls"] == 4 and status["budget"]["cost_micros"] == 1120
    assert status["status"] == "waiting_human"
    plan = await rt.get_plan(rid)
    a, b, c = plan["attempts"][1:]
    assert a["raw"] == "{" and a["errors"][0]["code"] == "invalid_json"
    assert b["errors"][0]["code"] == "duplicate_key" and not c["errors"]
    assert not plan["approval"] and plan["proposed"]["plan_version"] == 1
    inputs = providers.planner.provider.inputs
    assert (
        inputs[1]["repair"]["previous"] == "{" and inputs[2]["repair"]["errors"] == b["errors"]
    )
    assert [i["remaining"]["calls_including_this"] for i in inputs] == [11, 10, 9]


async def test_no_reset_of_repair_count_between_router_and_planner():
    providers = channels({}, {}, GRAPH, routes=({}, ROUTE))
    _, rt, rid = await start(providers)
    result = await rt.recover(rid)
    assert result["reason"] == "invalid_plan" and len(providers.planner.provider.calls) == 2
    assert not (await rt.get_plan(rid))["proposed"] and not providers.executor.provider.calls


@pytest.mark.parametrize(
    "reason,limits",
    [
        ("call_budget", replace(LIMITS, max_calls=6)),
        ("call_budget", replace(LIMITS, max_iterations=6)),
        ("approval_budget", replace(LIMITS, max_questions=0)),
        ("tool_budget", replace(LIMITS, max_tools=0)),
        ("cost_budget", replace(LIMITS, max_cost_micros=135_500)),
    ],
)
async def test_planner_cannot_approve_an_unexecutable_budget(reason, limits):
    providers = channels(GRAPH)
    _, rt, rid = await start(providers, limits=limits, max_repairs=0)
    status = await rt.recover(rid)
    assert status["reason"] == "invalid_plan" and calls(status) == ["router", "planner"]
    assert (await rt.get_plan(rid))["attempts"][-1]["errors"][0]["code"] == reason
    assert not await rt.pending(rid)


@pytest.mark.parametrize("stage", ["cancel", "expire", "after", "refuse"])
async def test_confirmation_does_not_grant_an_unbounded_or_reusable_consent(stage):
    providers = channels(GRAPH)
    db, rt, rid = await start(providers)
    await rt.recover(rid)
    (q,) = await rt.pending(rid)
    if stage == "cancel":
        assert await rt.cancel(rid)
    if stage in ("after", "refuse"):
        await rt.respond(rid, q["request_id"], approved=stage != "refuse")
    if stage in ("after", "expire"):
        db.now = q["expires_us"]
    with pytest.raises(ValueError):
        await rt.respond(rid, q["request_id"], approved=True)
    status = await rt.recover(rid)
    assert (
        status["reason"]
        == dict(
            cancel="cancelled",
            expire="human_timeout",
            after="human_timeout",
            refuse="plan_rejected",
        )[stage]
    )
    assert not providers.executor.provider.calls and not (await rt.get_plan(rid))["approval"]


async def test_plan_approval_does_not_approve_tool_execution():
    providers = channels(GRAPH)
    sensitive = providers.executor.provider.tool(policy=Policy.REQUIRE_APPROVAL)
    _, rt, rid = await start(providers, tool=sensitive)
    await rt.recover(rid)
    (q,) = await rt.pending(rid)
    await rt.respond(rid, q["request_id"], approved=True)
    assert (await rt.recover(rid))["status"] == "waiting_human"
    (second,) = await rt.pending(rid)
    assert second["tool"] == "read" and second["request_id"] != q["request_id"]
    assert not providers.executor.provider.hits
    await rt.respond(rid, second["request_id"], approved=True)
    assert (await rt.recover(rid))["status"] == "completed"
    assert len(providers.executor.provider.hits) == 1


async def test_short_budget_is_consumed_by_the_router():
    providers = channels(GRAPH)
    _, rt, rid = await start(providers, limits=replace(LIMITS, max_calls=1))
    status = await rt.recover(rid)
    assert status["status"] == "budget_exhausted" and calls(status) == ["router"]
    assert status["budget"]["remaining_calls"] == 0


@pytest.mark.parametrize(
    "at", ["plan.requested", "plan.confirmation", "human.responded", "plan.approved"]
)
async def test_crash_after_committed_boundary_uses_original_receipts_and_same_ids(at):
    providers = channels(GRAPH)
    db, rt, rid = await start(providers, fail=at)
    with pytest.raises(StoreError):
        await rt.recover(rid)
        (q,) = await rt.pending(rid)
        await rt.respond(rid, q["request_id"], approved=True)
        await rt.recover(rid)
    assert db.commits[-1] == at
    before = db.row()
    budgeted = len(before["calls"])
    db.now = max(db.now, before["lease_until_us"]) + 1
    fresh = runtime(db, providers)
    result = await fresh.recover(rid)
    if result["status"] == "waiting_human":
        (q,) = await fresh.pending(rid)
        await fresh.respond(rid, q["request_id"], approved=True)
        result = await fresh.recover(rid)
    after = db.row()
    assert result["status"] == "completed" and result["budget"]["calls"] == 7
    assert len(providers.router.provider.calls) == len(providers.planner.provider.calls) == 1
    assert after["calls"][:budgeted] == before["calls"]
    if at == "plan.approved":
        assert after["planning"] == before["planning"]
        assert [x["plan"] for x in after["tasks"]] == [x["plan"] for x in before["tasks"]]
        assert [x["task_id"] for x in after["tasks"]] == [x["task_id"] for x in before["tasks"]]


@pytest.mark.parametrize("stage", ["prepared", "sent", "received", "executing"])
async def test_recover_planner_never_resends_durable_intent_and_reuses_received_body(stage):
    providers = channels(GRAPH)
    db, rt, rid = await start(providers, require_approval=False)

    async def crash(row):
        latest = row["calls"][-1] if row["calls"] else {}
        if latest.get("role") == ("executor" if stage == "executing" else "planner") and (
            latest["stage"] == ("received" if stage == "executing" else stage)
        ):
            db.after = None
            raise StoreError

    db.after = crash
    with pytest.raises(StoreError):
        await rt.recover(rid)
    before = db.row()
    db.now = before["lease_until_us"] + 1
    fresh = runtime(db, providers, require_approval=False)
    result = await fresh.recover(rid)
    if stage == "sent":
        # No reply is not proof of non-dispatch. Resolve with the original ticket.
        assert result["status"] == "waiting_receipt" and not providers.planner.provider.calls
        assert result["budget"]["calls"] == 2 and result["budget"]["held_tokens"]
        writer = providers.executor.provider
        ticket = writer.probes[-1]
        assert ticket.call_id == before["calls"][-1]["call_id"]
        writer.receipts[ticket.call_id] = Receipt(
            ticket, reply=Reply(encode(GRAPH), "planner-1", 100, 20)
        )
        result = await fresh.recover(rid)
    assert result["status"] == "completed" and result["budget"]["calls"] == 7
    assert len(providers.planner.provider.calls) == int(stage != "sent")
    assert len(providers.router.provider.calls) == 1
    assert len(providers.executor.provider.calls) == 3
    if stage == "prepared":
        assert result["calls"][1]["stage"] == "released"


@pytest.mark.parametrize(
    "mutation", ["goal", "execution", "receipt", "consent", "role", "task_id", "approval"]
)
async def test_approval_and_exact_execution_are_bound_to_plan_content(mutation):
    providers = channels(GRAPH)
    db, rt, rid = await start(providers, fail="plan.approved")
    await rt.recover(rid)
    (q,) = await rt.pending(rid)
    await rt.respond(rid, q["request_id"], approved=True)
    with pytest.raises(StoreError):
        await rt.recover(rid)
    row = db.row()
    log = row["planning"]
    if mutation == "goal":
        log["proposed"]["definition"]["tasks"][0]["goal"] = "updated"
    elif mutation == "execution":
        row["tasks"][0]["plan"]["goal"] = "different execution"
    elif mutation == "receipt":
        log["attempts"][-1]["raw"] += " "
    elif mutation == "consent":
        row["humans"][0]["approved"] = False
    elif mutation == "role":
        row["calls"][0]["role"] = "planner"
    elif mutation == "task_id":
        log["approval"]["tasks"].reverse()
    else:
        log["approval"]["digest"] = "changed"
    db.now = row["lease_until_us"] + 1
    db.rows[next(iter(db.rows))] = encode(row)
    fresh = runtime(db, providers)
    with pytest.raises((InvalidCheckpoint, PermissionError)):
        await fresh.get_plan(rid)
    try:
        assert (await fresh.recover(rid))["reason"] == "permission"
    except InvalidCheckpoint:
        pass
    assert not providers.executor.provider.calls


@pytest.mark.parametrize(
    "change", ["tool", "grant", "operator", "provider", "catalog", "context", "approval"]
)
async def test_resume_after_approval_rechecks_each_authority_before_any_tool(change):
    providers = channels(GRAPH)
    db, rt, rid = await start(providers, fail="plan.approved")
    await rt.recover(rid)
    (q,) = await rt.pending(rid)
    await rt.respond(rid, q["request_id"], approved=True)
    with pytest.raises(StoreError):
        await rt.recover(rid)
    db.now = db.row()["lease_until_us"] + 1
    writer = providers.executor.provider
    args = {}
    if change == "tool":
        args["tool"] = writer.tool(version="2", requires_verify=True)
    if change == "catalog":
        args["tool"] = writer.tool(description="wider", requires_verify=True)
    if change == "context":
        args["options"] = dict(items=(replace(MEMO, version="4"),))
    if change == "approval":
        args["require_approval"] = False
    if change == "grant":
        writer.grant = "new"
    if change == "operator":
        writer.access = "revoked"
    if change == "provider":
        providers = replace(providers, planner=channel("other"))
    fresh = runtime(db, providers, **args)
    assert (await fresh.recover(rid))["reason"] == "permission"
    with pytest.raises(PermissionError):
        await fresh.get_plan(rid)
    assert not writer.calls and not writer.hits


async def test_changed_material_denies_answering_confirmation_even_with_unchanged_id():
    allowed = True

    async def check(rows):
        return allowed

    providers = channels(GRAPH)
    _, rt, rid = await start(providers, verify=check)
    await rt.recover(rid)
    (q,) = await rt.pending(rid)
    allowed = False
    for op in (rt.get_plan(rid), rt.respond(rid, q["request_id"], approved=True)):
        with pytest.raises(PermissionError):
            await op
    assert (await rt.recover(rid))["reason"] == "permission"


async def test_role_preflight_disallows_sizing_on_unapproved_destination():
    providers = channels(GRAPH, share=lambda role, *args: role != "planner")
    exposed = []
    providers.planner.provider.input_size = lambda req: exposed.append(req)
    _, rt, rid = await start(providers)
    status = await rt.recover(rid)
    assert status["reason"] == "permission" and calls(status) == ["router"]
    assert not exposed and not providers.planner.provider.calls


async def test_upstream_failure_never_unblocks_even_a_tool_free_new_global():
    providers = channels(GRAPH, actions=(DRAFT,))
    _, rt, rid = await start(providers, require_approval=False)
    status = await rt.recover(rid)
    assert [t["status"] for t in status["tasks"]] == ["failed", "blocked"]
    assert not await rt.get_proposal(rid)
    assert calls(status) == ["router", "planner", "executor"]


async def test_concurrent_sessions_share_a_host_but_not_approval_history_or_context():
    db = Queue()
    clients = {}

    def factory(ctx):
        routes = clients.setdefault(
            ctx.session_id, channels(dict(GRAPH, objective=ctx.message))
        )
        policy = config(routes, options=dict(objective=ctx.message))
        return Plan(routes, policy.context.tools, (), LIMITS, planning=policy)

    api = session_host(db, Script(), plan=factory)

    async def begin(message):
        sid = (await api.create()).id
        rid = (await api.submit(sid, message, subject=message, key="same", sequence=1)).id
        await api.drive(sid)
        (q,) = await api.pending(sid, rid)
        return sid, rid, q

    a, b = await asyncio.gather(begin("North"), begin("South"))
    assert a[2]["operation"] != b[2]["operation"]
    assert "South" not in encode(clients[a[0]].planner.provider.inputs)
    assert "North" not in encode(clients[b[0]].planner.provider.inputs)
    with pytest.raises(ValueError):
        await api.respond(*a[:2], b[2]["request_id"], approved=True)
    with pytest.raises(KeyError):
        await api.get_plan(a[0], b[1])
    await api.respond(*a[:2], a[2]["request_id"], approved=True)
    await asyncio.gather(api.drive(a[0]), api.drive(b[0]))
    assert (await api.get_status(*a[:2]))["status"] == "completed"
    assert (await api.get_status(*b[:2]))["status"] == "waiting_human"
    assert not clients[b[0]].executor.provider.calls


async def test_chat_authorization_does_not_extend_to_new_information_or_recall_queries():
    providers = channels(routes=(ASK, CHAT, SINGLE))
    queries = []

    async def recall(question):
        queries.append(question)
        return ()

    _, rt, rid = await start(
        providers,
        require_approval=False,
        recall=recall,
        options=dict(allow_direct=True, requires_evidence=False),
    )
    await rt.recover(rid)
    (q,) = await rt.pending(rid)
    await rt.respond(rid, q["request_id"], answer="Check the latest delivery")
    assert (await rt.recover(rid))["status"] == "completed"
    attempts = (await rt.get_plan(rid))["attempts"]
    assert attempts[1]["errors"][0]["code"] == "evidence_required"
    assert queries == [QUESTION]


async def test_no_question_budget_and_no_opportunistic_answer():
    db, rt, rid = await start(channels(routes=(ASK,)), limits=replace(LIMITS, max_questions=0))
    status = await rt.recover(rid)
    assert status["reason"] == "questions" and calls(status) == ["router"]
    assert not db.row()["humans"]


async def test_human_must_see_exact_text_of_the_router_question():
    db, rt, rid = await start(channels(routes=(ASK,)))
    await rt.recover(rid)
    row = db.row()
    row["humans"][0]["question"] = "Change access?"
    db.rows[next(iter(db.rows))] = encode(row)
    with pytest.raises(InvalidCheckpoint):
        await rt.pending(rid)


async def test_cli_style_planner_subscription_stays_unpriced_and_shares_run_quotas():
    model = channel("schema", Reply(encode(GRAPH), None, 11, 5), subscription=True)
    providers = channels(planner=model)
    _, rt, rid = await start(providers, require_approval=False)
    status = await rt.recover(rid)
    budget = status["budget"]
    assert status["status"] == "completed" and budget["calls"] == 7
    assert budget["cost_micros"] is None and budget["known_cost_micros"] == 6 * 280
    assert budget["unpriced_calls"] == [status["calls"][1]["call_id"]]
    assert (await rt.get_plan(rid))["proposed"]["budget"]["known_cost_micros"] == 280


@pytest.mark.parametrize("confirm", [True, False])
async def test_feasibility_needs_one_affordable_and_permitted_read(confirm):
    providers = channels(
        routes=(dict(SINGLE, task=dict(READ_SPEC, suggested_tools=["read", "fee"])),)
    )
    writer = providers.executor.provider
    tools = (
        writer.tool(policy=Policy.REQUIRE_APPROVAL),
        writer.tool(name="fee", cost_micros=1_000_001),
    )
    db, rt, rid = await start(
        providers,
        require_approval=confirm,
        limits=replace(LIMITS, max_questions=int(confirm)),
        options=dict(tools=tools),
        max_repairs=0,
    )
    status = await rt.recover(rid)
    assert status["reason"] == "invalid_plan" and not writer.calls
    assert "plan.approved" not in db.commits and not await rt.pending(rid)
    assert (await rt.get_plan(rid))["attempts"][0]["errors"][0]["code"] == "combined_budget"


@pytest.mark.parametrize("fee,valid", [(900_000, False), (400_000, True)])
async def test_a_question_cannot_be_spent_on_two_different_branches(fee, valid):
    first = dict(READ_SPEC, suggested_tools=["read", "fee"])
    final = dict(END, depends_on=["read_note", "second"], inputs=["read_note", "second"])
    providers = channels(dict(GRAPH, tasks=[first, dict(first, key="second"), final]))
    writer = providers.executor.provider
    tools = (
        writer.tool(policy=Policy.REQUIRE_APPROVAL),
        writer.tool(name="fee", cost_micros=fee),
    )
    _, rt, rid = await start(
        providers,
        limits=replace(LIMITS, max_questions=2),
        options=dict(tools=tools),
        max_repairs=0,
    )
    status = await rt.recover(rid)
    assert status["status"] == ("waiting_human" if valid else "failed")
    assert not writer.calls


@pytest.mark.parametrize("field", ["single", "step", "global"])
async def test_whitespace_rules_behave_identically_in_protocol_and_critic(field):
    bad = dict(READ_SPEC, acceptance_criteria=["\x1c"])
    if field == "single":
        models = channels(routes=(dict(SINGLE, task=bad), SINGLE))
    else:
        invalid = (
            dict(GRAPH, tasks=[bad, END])
            if field == "step"
            else dict(GRAPH, completion_criteria=["\x1f"])
        )
        models = channels(invalid, GRAPH)
    _, rt, rid = await start(models)
    assert (await rt.recover(rid))["status"] == "waiting_human"
    attempts = (await rt.get_plan(rid))["attempts"]
    assert attempts[-2]["errors"][0]["code"] == "invalid_schema"
    assert not attempts[-1]["errors"]


@pytest.mark.parametrize("size,window", [(4000, 9000), (3000, 9000), (4000, 10300)])
async def test_mandatory_fields_exceed_context_before_approval_or_business_dispatch(
    size, window
):
    task = dict(READ_SPEC, acceptance_criteria=["x" * size])
    models = channels(routes=(dict(SINGLE, task=task), SINGLE))
    _, rt, rid = await start(models, limits=replace(LIMITS, input_bytes=window))
    status = await rt.recover(rid)
    assert status["status"] == "waiting_human" and calls(status) == ["router", "router"]
    attempts = (await rt.get_plan(rid))["attempts"]
    assert attempts[0]["errors"][0]["code"] == "context" and not attempts[1]["errors"]


async def test_preview_does_not_consume_a_hypothetical_confirmation_or_execution():
    providers = channels(routes=(SINGLE,))
    _, rt, rid = await start(
        providers, route_only=True, limits=replace(LIMITS, max_calls=1, max_questions=0)
    )
    status = await rt.recover(rid)
    assert status["reason"] == "route_only" and calls(status) == ["router"]
    assert not await rt.pending(rid) and not (await rt.get_plan(rid))["approval"]


@pytest.mark.parametrize("after_answer", [True, False])
async def test_only_settlement_within_original_held_ticket_may_change_pending_balance(
    after_answer,
):
    providers = channels(Reply(encode(GRAPH), "planner-1", 0, 0))
    _, rt, rid = await start(providers)
    status = await rt.recover(rid)
    assert status["status"] == "waiting_human"
    (q,) = await rt.pending(rid)
    (ticket,) = providers.planner.provider.calls
    assert list(status["budget"]["unanswered_calls"]) == [ticket.call_id]
    if after_answer:
        await rt.respond(rid, q["request_id"], approved=True)
    providers.executor.provider.receipts[ticket.call_id] = Receipt(ticket, usage=(100, 20))
    assert await rt.reconcile(rid, ticket.call_id)
    if not after_answer:
        await rt.respond(rid, q["request_id"], approved=True)
    done = await rt.recover(rid)
    assert done["status"] == "completed" and done["budget"]["cost_micros"] == 7 * 280
    assert (await rt.get_plan(rid))["approval"]["digest"] == q["fingerprint"]


async def test_escaped_session_history_can_be_represented_without_queuing_forever():
    models = channels(routes=(CHAT, CHAT))
    db = Queue()
    limits = replace(LIMITS, input_bytes=160000, call_tokens=170000)

    def factory(ctx):
        policy = config(
            models,
            options=dict(objective=ctx.message, requires_evidence=False, allow_direct=True),
        )
        return Plan(models, policy.context.tools, (), limits, planning=policy)

    api = session_host(db, Script(), plan=factory)
    sid = (await api.create()).id
    original = "a" + "\x02" * 8191
    await api.submit(sid, original, key="first", sequence=1)
    await api.submit(sid, "next", key="second", sequence=2)
    assert not await api.drive(sid)
    assert [r.status for r in await api.list_runs(sid)] == ["completed", "completed"]
    assert decode(models.router.provider.inputs[-1]["history"][0])["question"] == original


@pytest.mark.parametrize("count,bytes_per_row", [(257, 2), (10, 106000)])
async def test_oversized_join_stops_recipient_without_losing_approved_sources(
    count, bytes_per_row
):
    items = tuple(Item("r" + str(i), "a" * bytes_per_row) for i in range(count))

    async def verify(rows):
        return set(rows) <= set(items)

    async def read(opts):
        return items[: count // 2] if opts.page == 1 else items[count // 2 :]

    claims = [
        Claim(
            kind="fact",
            text=str(start),
            refs=[r.ref for r in items[start : start + 32]],
            covers=[1],
        )
        for start in range(0, count, 32)
    ]
    reads = action("tools", calls=[("read", {"page": 1}), ("read", {"page": 2})])
    graph = dict(GRAPH, tasks=[dict(READ_SPEC, tool_budget=2), END])
    models = channels(
        graph,
        actions=(reads, candidate_action(Draft(claims=claims), complete=True)),
        decisions=(OK,),
    )
    tool = models.executor.provider.tool(invoke=read, max_bytes=750_000)
    limits = replace(
        LIMITS,
        input_bytes=1_300_000,
        call_tokens=1_400_000,
        tokens=3_000_000,
        max_cost_micros=6_000_000,
    )
    _, rt, rid = await start(
        models,
        tool=tool,
        verify=verify,
        require_approval=False,
        options=dict(items=()),
        limits=limits,
    )
    result = await rt.recover(rid)
    assert result["status"] == "partial"
    assert result["tasks"][-1]["reason"] == "input_capacity"
    assert not result["tasks"][-1]["started_us"]
    assert len((await rt.get_result(rid))[0]["refs"]) == count
    assert (await rt.get_reviews(rid))[0]["disposition"] == "PASS"
    journal = await rt.get_plan(rid)
    assert journal["approval"] and journal["lineage"][0]["result_ref"]
    assert not journal["lineage"][-1]["dependencies"][0]["received"]
    assert len(models.executor.provider.calls) == 2


@pytest.mark.parametrize("intermediate", [False, True])
async def test_fixed_input_metadata_must_fit_before_any_reader_starts(intermediate):
    roots = [dict(READ_SPEC, key=f"investigation{i}") for i in range(4)]
    keys = [t["key"] for t in roots]

    def graph(size):
        merge = dict(END, depends_on=keys, inputs=keys, acceptance_criteria=["x" * size])
        tasks = [*roots, merge]
        if intermediate:
            merge["key"] = "merge"
            deps = [*keys, "merge"]
            tasks.append(dict(END, depends_on=deps, inputs=deps))
        return dict(GRAPH, tasks=tasks, completion_criteria=tasks[-1]["acceptance_criteria"])

    writers = [READ, DRAFT] * 4 + [DRAFT] * (1 + intermediate)
    models = channels(
        graph(2500), graph(100), actions=writers, decisions=(OK,) * (5 + intermediate)
    )
    _, rt, rid = await start(
        models, limits=replace(LIMITS, input_bytes=9000, max_calls=24, max_iterations=24)
    )
    status = await rt.recover(rid)
    assert status["status"] == "waiting_human" and calls(status) == [
        "router",
        "planner",
        "planner",
    ]
    attempts = (await rt.get_plan(rid))["attempts"]
    assert attempts[1]["errors"][0]["code"] == "context" and not attempts[2]["errors"]
    assert attempts[1]["errors"][0]["path"] == "tasks.4"
    (q,) = await rt.pending(rid)
    await rt.respond(rid, q["request_id"], approved=True)
    done = await rt.recover(rid)
    assert done["status"] == "completed" and done["budget"]["tools"] == 4
    assert (await rt.get_proposal(rid)) is not None
