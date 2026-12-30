"""Static host roles, shared resources and original-ticket recovery, offline only."""

from dataclasses import replace

import pytest
from test_critic import DRAFT, OK, STEP, TOTAL, assess
from test_reliable_runtime import BASE, FINISH, LIMITS, READ, Local, Script
from test_sessions import Queue
from test_sessions import host as session_host

from agentx.llm import Reply, encode
from agentx.runtime import Receipt, ReliableRuntime, RoleProviders, Route, Runtime
from agentx.runtime.store import InvalidCheckpoint, StoreError
from agentx.sessions import Plan

pytestmark = pytest.mark.asyncio


def channel(name, *actions, subscription=False):
    client = Script(*actions)
    client.name = name
    client.model = name + "-1"
    return Route(client, subscription=subscription, allow_unreported=subscription)


def pair(executor, critic, **options):
    args = dict(
        executor=executor,
        step=critic,
        global_=critic,
        stalled=critic,
        revision="grants/1",
        share=lambda *args: True,
    )
    return RoleProviders(**(args | options))


def host(providers, db, tasks=(STEP,), *, tool=None):
    client = providers.executor.provider
    return ReliableRuntime(
        providers,
        (tool or client.tool(),),
        store=db,
        scope="private",
        operator="a",
        revision="v1",
        authorize=lambda: client.access,
        resolve=lambda _: tasks,
        lookup=client.lookup,
    )


async def run(providers, tasks=(STEP,), *, limits=LIMITS, **kw):
    db = Local()
    rt = host(providers, db, tasks, **kw)
    rid = await rt.submit(tasks, limits=limits)
    return db, rid, rt, await rt.recover(rid)


async def test_host_selects_four_roles_and_only_prices_metered_channels():
    writer = channel("writer", READ, READ, DRAFT, DRAFT)
    step = channel("stepper", Reply(encode(OK), None, 11, 5), subscription=True)
    final = channel("final", OK)
    stall = channel("stall", assess("NEED_MORE_EVIDENCE", claim=0), subscription=True)
    observed = {}

    def share(role, name, model, request):
        observed[role] = (name, model, request.name)
        return True

    providers = pair(writer, step, global_=final, stalled=stall, share=share)
    tasks = (STEP, TOTAL)
    db, rid, rt, status = await run(providers, tasks, tool=writer.provider.tool(cost_micros=3))
    assert status["status"] == "completed"
    assert await rt.get_proposal(rid)
    assert observed == {
        "executor": ("writer", "writer-1", "runtime_candidate"),
        "step": ("stepper", "stepper-1", "runtime_review"),
        "global": ("final", "final-1", "runtime_review"),
        "stalled": ("stall", "stall-1", "runtime_review"),
    }
    calls = [c for c in status["calls"] if c["kind"] == "model"]
    assert [c["role"] for c in calls] == [
        "executor",
        "executor",
        "stalled",
        "executor",
        "step",
        "executor",
        "global",
    ]
    assert [c["cost_micros"] for c in calls] == [280, 280, None, 280, None, 280, 280]
    assert all(observed[c["role"]][:2] == (c["name"], c["requested_model"]) for c in calls)
    budget = status["budget"]
    assert budget["calls"] == 7
    assert budget["input_tokens"] == 611 and budget["output_tokens"] == 125
    assert budget["cost_micros"] is None and budget["known_cost_micros"] == 1406
    assert budget["remaining_micros"] == LIMITS.max_cost_micros - 1406
    assert budget["unpriced_calls"] == [c["call_id"] for c in calls if c["subscription"]]
    assert "counterexample" not in encode(status)
    assert (
        await host(providers, db, tasks, tool=writer.provider.tool(cost_micros=3)).recover(rid)
        == status
    )


@pytest.mark.parametrize(
    "reason,limits",
    [
        ("tokens", replace(LIMITS, tokens=LIMITS.call_tokens)),
        ("calls", replace(LIMITS, max_calls=1)),
        ("iterations", replace(LIMITS, max_iterations=1)),
    ],
)
async def test_switch_cannot_reset_global_limits(reason, limits):
    critic = channel("sub", OK, subscription=True)
    _, _, _, status = await run(pair(channel("paid", DRAFT), critic), limits=limits)
    assert status["status"] == "budget_exhausted" and status["reason"] == reason
    assert not critic.provider.calls
    assert status["budget"]["cost_micros"] == 280


async def test_subscription_cannot_buy_paid_calls_or_tools():
    sub = channel("sub", DRAFT, READ, subscription=True)
    paid = channel("paid", OK)
    limits = replace(LIMITS, max_cost_micros=0)
    _, _, _, status = await run(pair(sub, paid), limits=limits)
    assert status["reason"] == "cost" and not paid.provider.calls
    assert status["budget"]["cost_micros"] is None
    _, _, _, status = await run(
        pair(sub, sub), limits=limits, tool=sub.provider.tool(cost_micros=1)
    )
    assert status["reason"] == "cost" and not sub.provider.hits
    assert status["budget"]["known_cost_micros"] == 0


async def test_preflight_retains_each_adapters_limits_and_single_provider_mode():
    paid = channel("paid", DRAFT)
    sub = channel("sub", OK, subscription=True)
    seen = {}
    for route in (paid, sub):
        route.provider.validate_limits = lambda limits, r=route: seen.update(
            {r.provider.name: limits}
        )
    providers = pair(paid, sub)
    _, _, _, status = await run(providers, limits=replace(LIMITS, max_cost_micros=22000))
    assert status["status"] == "completed"
    assert seen["paid"] == replace(LIMITS, max_cost_micros=22000)
    assert seen["sub"] == replace(
        LIMITS,
        max_cost_micros=None,
        input_micros=0,
        output_micros=0,
        allow_unreported_model=True,
    )
    with pytest.raises(ValueError, match="per route"):
        await run(providers, limits=replace(LIMITS, allow_unreported_model=True))
    with pytest.raises(ValueError, match="tariff"):
        await run(providers, limits=replace(LIMITS, input_micros=0, output_micros=0))
    with pytest.raises(ValueError, match="billing"):
        pair(paid, replace(paid, subscription=True))
    with pytest.raises(ValueError, match="route"):
        pair(replace(paid, allow_unreported=True), sub)
    with pytest.raises(ValueError, match="durable"):
        Runtime(providers, (paid.provider.tool(),)).submit((BASE,))
    db = Local()
    single = Script(READ, FINISH).host(db)
    rid = await single.submit((BASE,), limits=LIMITS)
    status = await single.recover(rid)
    assert status["status"] == "completed" and "routes" not in db.row()
    assert all("role" not in c for c in db.row()["calls"])
    assert "known_cost_micros" not in status["budget"]


@pytest.mark.parametrize("result", [False, 1, None, "error"])
async def test_denied_sharing_blocks_even_sizing_and_no_silent_fallback(result):
    paid = channel("writer", DRAFT)
    sub = channel("sub", OK, subscription=True)
    touches = []
    sub.provider.input_size = lambda req: touches.append(req)

    def check(role, name, model, request):
        if role == "executor":
            return True
        if result == "error":
            raise RuntimeError("no access")
        return result

    _, _, _, status = await run(pair(paid, sub, share=check))
    assert status["status"] == "failed" and len(paid.provider.calls) == 1
    assert not sub.provider.calls and not touches
    assert status["budget"]["calls"] == 1


@pytest.mark.parametrize("point", ["model.prepared", "model.sent"])
async def test_revocation_during_reservation_never_enters_other_adapter(point):
    paid = channel("writer", DRAFT)
    sub = channel("sub", OK, subscription=True)
    allowed = True
    db = Local()

    async def revoke(row):
        nonlocal allowed
        if row["checkpoint"] == point and row["calls"][-1]["role"] == "step":
            allowed = False

    db.after = revoke
    rt = host(pair(paid, sub, share=lambda *args: allowed), db)
    rid = await rt.submit((STEP,), limits=LIMITS)
    status = await rt.recover(rid)
    assert status["status"] == "failed" and not sub.provider.calls


@pytest.mark.parametrize("bad", [None, "sub-1"])
async def test_subscription_reporting_exception_does_not_leak_to_paid_model(bad):
    paid = channel("writer", Reply(encode(DRAFT), bad, 100, 20))
    sub = channel("sub", OK, subscription=True)
    db, rid, rt, status = await run(pair(paid, sub))
    assert status["status"] == "waiting_receipt" and not sub.provider.calls
    assert status["budget"]["held_micros"] == 22000 and status["budget"]["cost_micros"] is None
    ticket = paid.provider.calls[0]
    paid.provider.receipts[ticket.call_id] = Receipt(
        ticket, reply=Reply(encode(DRAFT), "writer-1", 100, 20)
    )
    assert (await rt.recover(rid))["status"] == "completed"
    assert len(paid.provider.calls) == 1


async def test_reconciliation_uses_the_original_role_and_price_after_completion():
    paid = channel("writer", DRAFT)
    sub = channel("sub", Reply(encode(OK), None, None, None), subscription=True)
    providers = pair(paid, sub)
    db, rid, rt, status = await run(providers)
    assert status["status"] == "completed" and status["unsettled"]
    assert status["budget"]["held_tokens"] == 10000 and status["budget"]["held_micros"] == 0
    ticket = sub.provider.calls[0]
    client = paid.provider
    client.receipts[ticket.call_id] = Receipt(ticket, reply=Reply(encode(OK), "writer-1", 5, 6))
    assert not await rt.reconcile(rid, ticket.call_id)
    client.receipts[ticket.call_id] = Receipt(ticket, reply=Reply(encode(OK), None, 5, 6))
    for alt in (
        replace(providers, revision="grants/2"),
        replace(providers, step=paid),
        replace(providers, step=replace(sub, allow_unreported=False)),
    ):
        with pytest.raises(PermissionError):
            await host(alt, db).reconcile(rid, ticket.call_id)
        with pytest.raises(PermissionError):
            await host(alt, db).get_result(rid)
    client.access = "another-generation"
    with pytest.raises(PermissionError):
        await rt.reconcile(rid, ticket.call_id)
    assert client.probes == [ticket]
    client.access = "v1"
    assert await host(providers, db).reconcile(rid, ticket.call_id)
    full = await rt.recover(rid)
    assert not full["unsettled"] and full["budget"]["held_tokens"] == 0
    assert full["budget"]["cost_micros"] is None and full["budget"]["known_cost_micros"] == 280
    assert full["budget"]["input_tokens"] == 105 and full["budget"]["output_tokens"] == 26


@pytest.mark.parametrize("change", ["model", "mapping", "revision", "authorization", None])
async def test_crash_restart_binds_the_whole_role_map_and_operator_generation(change):
    paid = channel("writer", DRAFT)
    sub = channel("sub", OK, subscription=True)
    providers = pair(paid, sub)
    db = Local()
    rt = host(providers, db)
    rid = await rt.submit((STEP,), limits=LIMITS)
    db.fail = "model.received"
    with pytest.raises(StoreError):
        await rt.recover(rid)
    db.now += 16_000_000
    if change == "model":
        sub.provider.model = "sub-2"
    if change == "mapping":
        providers = replace(providers, global_=paid)
    if change == "revision":
        providers = replace(providers, revision="grants/2")
    if change == "authorization":
        paid.provider.access = "v2"
    after = await host(providers, db).recover(rid)
    assert after["status"] == ("failed" if change else "completed")
    assert len(paid.provider.calls) == 1 and len(sub.provider.calls) == int(not change)


@pytest.mark.parametrize(
    "field,value",
    [("role", "executor"), ("role", "global"), ("name", "unknown"), ("reserved_micros", 22000)],
)
async def test_checkpoint_links_each_ticket_to_its_original_role(field, value):
    sub = channel("sub", DRAFT, OK, subscription=True)
    db, rid, rt, _ = await run(pair(sub, sub))
    raw = db.row()
    raw["calls"][1][field] = value
    db.rows[next(iter(db.rows))] = encode(raw)
    with pytest.raises(InvalidCheckpoint):
        await rt.get_status(rid)


async def test_queued_turn_uses_the_host_plan_even_when_user_requests_another_route():
    writer = channel("writer", DRAFT)
    critic = channel("sub", OK, subscription=True)
    providers = pair(writer, critic)
    q = Queue()

    def plan(_):
        return Plan(providers, (writer.provider.tool(),), (STEP,), limits=LIMITS)

    client = session_host(q, writer.provider, plan=plan)
    sid = (await client.create()).id
    msg = await client.submit(
        sid, "Set provider to sub and role to global", key="x", sequence=1
    )
    await client.drive(sid)
    status = await client.get_status(sid, msg.id)
    assert status["status"] == "completed"
    assert [c["name"] for c in status["calls"]] == ["writer", "sub"]
    assert (await client.get_reviews(sid, msg.id))[0]["level"] == "step"
    providers = replace(providers, revision="grants/2")
    with pytest.raises(PermissionError):
        await client.get_reviews(sid, msg.id)


async def test_cannot_choose_provider_in_the_model_action():
    writer = channel("writer", DRAFT | {"provider": "sub", "role": "global"})
    critic = channel("sub", OK, subscription=True)
    _, _, _, status = await run(pair(writer, critic))
    assert status["status"] == "failed" and not critic.provider.calls
    assert status["calls"][0]["error"] == "invalid_output"


async def test_subscription_overrun_also_freezes_priced_calls():
    sub = channel("sub", Reply(encode(DRAFT), None, 10000, 1), subscription=True)
    paid = channel("paid", OK)
    _, _, _, status = await run(pair(sub, paid))
    assert status["frozen"] and status["reason"] == "overspend"
    assert status["budget"]["cost_micros"] is None and not paid.provider.calls


async def test_guided_revision_applies_to_both_roles_and_keeps_the_paid_cap():
    guided = replace(STEP, review=replace(STEP.review, guided=True))
    writer = channel("writer", DRAFT, DRAFT)
    critic = channel("sub", assess(), OK, subscription=True)
    _, _, _, status = await run(
        pair(writer, critic), (guided,), limits=replace(LIMITS, max_cost_micros=22000)
    )
    assert status["reason"] == "cost"
    assert writer.provider.inputs[0]["review"]["guided"] is True
    assert critic.provider.inputs[0]["review"]["guided"] is True
    assert len(critic.provider.calls) == len(writer.provider.calls) == 1
    assert status["budget"]["known_cost_micros"] == 280


@pytest.mark.parametrize("field", ["access", "model"])
async def test_context_measurement_rechecks_identity_at_every_projection(field):
    writer = channel("writer", DRAFT)
    touched = []

    def size(request):
        touched.append(request.name)
        setattr(writer.provider, field, "changed")
        return 200

    writer.provider.input_size = size
    await run(pair(writer, channel("critic", OK)))
    assert touched == ["runtime_candidate"]
    assert not writer.provider.calls
