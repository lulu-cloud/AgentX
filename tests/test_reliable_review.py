"""Regression cases for the first independent review of Phase 5B."""

from dataclasses import replace
from time import sleep

import pytest
from test_reliable_runtime import (
    ASK,
    BASE,
    FINISH,
    LIMITS,
    PAGE,
    PLAIN,
    READ,
    Local,
    Script,
    action,
    run_one,
)

from agentx.llm import ModelError, Reply, encode
from agentx.runtime import Busy, Item, Policy, Receipt, Task
from agentx.runtime.budget import Exhausted
from agentx.runtime.store import StoreError

pytestmark = pytest.mark.asyncio


class Interrupt(Local):
    before = None

    async def change(self, scope, run_id, edit):
        if self.before is not None and self.before[0] == edit.__name__:
            self.before[1]()
        return await super().change(scope, run_id, edit)


async def test_approval_id_from_another_run_cannot_authorize_a_different_page():
    db = Local()
    a = Script(READ, action("tools", calls=[("read", {"page": 9})]), FINISH)
    rt = a.host(db, tool=a.tool(read_only=False, policy=Policy.REQUIRE_APPROVAL))
    r, other = [await rt.submit((BASE,)) for _ in range(2)]
    await rt.recover(r)
    await rt.recover(other)
    [q], [fresh] = await rt.pending(r), await rt.pending(other)
    assert q["arguments"] != fresh["arguments"]
    assert await rt.cancel(r)
    with pytest.raises(ValueError):
        await rt.respond(other, q["request_id"], approved=True)
    assert fresh["run_id"] == other and q["run_id"] == r
    assert await rt.pending(other) == (fresh,)
    assert not a.hits


@pytest.mark.parametrize("attr", ["access", "grant"])
async def test_answer_cannot_be_committed_under_a_withdrawn_grant(attr):
    db, a = Interrupt(), Script(READ, FINISH)
    rt = a.host(db, tool=a.tool(read_only=False, policy=Policy.REQUIRE_APPROVAL))
    rid = await rt.submit((BASE,))
    await rt.recover(rid)
    [q] = await rt.pending(rid)
    db.before = ("respond", lambda: setattr(a, attr, None))
    with pytest.raises(PermissionError):
        await rt.respond(rid, q["request_id"], approved=True)
    setattr(a, attr, "v1")
    assert (await rt.recover(rid))["status"] == "waiting_human"
    assert not a.hits


async def test_revocation_during_dispatch_confirmation_prevents_adapter_entry():
    db, a = Interrupt(), Script(PLAIN)
    allowed = {PAGE}

    async def verify(items):
        return set(items) <= allowed

    db.before = ("confirm", allowed.clear)
    tasks = (Task("x", "goal", (), initial=(PAGE,), verify=verify),)
    rt = a.host(db, resolve=lambda _: tasks)
    out = await rt.recover(await rt.submit(tasks))
    assert out["status"] == "failed" and not a.calls


@pytest.mark.parametrize("when", ["return", "record", "source", "lookup"])
async def test_unavailable_tool_text_never_enters_durable_state(when):
    db, a = Interrupt(), Script(READ, FINISH)
    private = Item("private", "unreleased result")

    async def verify(items):
        return not (items and when in ("source", "lookup"))

    async def invoke(args):
        await a.read(args)
        if when == "return":
            a.grant = None
        if when == "record":
            db.before = ("record", lambda: setattr(a, "grant", None))
        if when == "lookup":
            raise TimeoutError
        return (private,)

    plan = (replace(BASE, verify=verify),)
    rt = a.host(db, tool=a.tool(invoke=invoke, cost_micros=4), resolve=lambda _: plan)
    rid = await rt.submit(plan, limits=LIMITS)
    out = await rt.recover(rid)
    if when == "lookup":
        assert out["status"] == "waiting_receipt"
        ticket, _ = a.hits[0]
        a.receipts[ticket.call_id] = Receipt(ticket, items=(private,))
        out = await rt.recover(rid)
    assert private.summary not in encode(db.row())
    assert out["status"] == "failed" and out["reason"] == "permission"
    assert out["budget"]["cost_micros"] == 284
    assert len(a.calls) == 1


async def test_revoked_model_input_allows_meter_only():
    allowed = {PAGE}

    async def verify(items):
        return set(items) <= allowed

    async def invoke(ticket):
        allowed.clear()
        return Reply(encode(PLAIN), "test", 100, 20)

    a = Script(invoke)
    task = Task("x", "goal", (), initial=(PAGE,), verify=verify)
    db, rid, rt, out = await run_one(a, task, resolve=lambda _: (task,))
    assert "candidate" not in encode(db.row())
    assert out["reason"] == "permission" and out["budget"]["cost_micros"] == 280


@pytest.mark.parametrize("point", ["tool.received", "tool.applied"])
async def test_pending_batch_verified_even_before_work_update(point):
    allowed = {PAGE}

    async def verify(items):
        return set(items) <= allowed

    db, a = Local(), Script(READ, FINISH)
    tasks = (replace(BASE, verify=verify),)
    rt = a.host(db, resolve=lambda _: tasks)
    rid = await rt.submit(tasks)
    db.fail = point
    with pytest.raises(StoreError):
        await rt.recover(rid)
    db.now += 16_000_000
    allowed.clear()
    out = await rt.recover(rid)
    assert out["status"] == "failed" and len(a.calls) == 1
    assert "work.updated" not in db.commits


@pytest.mark.parametrize("kind", ["model", "body", "error"])
async def test_inconsistent_late_receipt_cannot_convert_hold_to_lower_charge(kind):
    a = Script(Reply(encode(PLAIN), "test", None, None))
    _, rid, rt, v = await run_one(a, Task("x", "demo", ()))
    [ticket] = a.calls
    cid = ticket.call_id
    reply = Reply(
        encode(ASK if kind == "body" else PLAIN),
        "other" if kind == "model" else "test",
        100,
        20,
    )
    a.receipts[cid] = (
        Receipt(ticket, error="failed", usage=(100, 20))
        if kind == "error"
        else Receipt(ticket, reply=reply)
    )
    assert not await rt.reconcile(rid, cid)
    assert (await rt.get_status(rid))["budget"] == v["budget"]
    a.receipts[cid] = Receipt(ticket, reply=Reply(encode(PLAIN), "test", 100, 20))
    assert await rt.reconcile(rid, cid)
    assert (await rt.get_status(rid))["budget"]["held_micros"] == 0


async def test_usage_attached_to_a_reply_pins_the_result_for_later_recovery():
    a = Script(TimeoutError())
    _, rid, rt, v = await run_one(a, Task("x", "demo", ()))
    [ticket] = a.calls
    cid = ticket.call_id
    original = Receipt(ticket, reply=Reply(encode(PLAIN), "test", 100, 20))
    a.receipts[cid] = original
    assert await rt.reconcile(rid, cid)
    a.receipts[cid] = Receipt(ticket, reply=Reply(encode(ASK), "test", 100, 20))
    waiting = await rt.recover(rid)
    assert v["status"] == waiting["status"] == "waiting_receipt" and not waiting["humans"]
    a.receipts[cid] = original
    assert (await rt.recover(rid))["status"] == "completed"


@pytest.mark.parametrize("where", ["tool", "model", "lookup"])
async def test_blocking_adapter_cannot_advance_after_timeout(where):
    async def block(args):
        sleep(0.025)  # noqa: ASYNC251 - exercise a broken, non-yielding adapter
        if where == "tool":
            return (PAGE,)
        reply = Reply(encode(READ), "test", 100, 20)
        return reply if where == "model" else Receipt(args, reply=reply)

    a = Script({"model": block, "tool": READ, "lookup": TimeoutError()}[where], FINISH)
    _, rid, rt, out = await run_one(
        a,
        tool=a.tool(invoke=block, timeout_s=0.005),
        limits=replace(LIMITS, model_timeout_s=0.005),
        lookup=block,
    )
    if where == "lookup":
        assert (await rt.recover(rid))["status"] == "waiting_receipt" and not a.hits
    else:
        assert out["reason"] == "timeout" and len(a.calls) == 1
        assert out["budget"]["cost_micros"] == 280


@pytest.mark.parametrize(
    "error", [ValueError("private"), Exhausted("private"), ModelError("configuration")]
)
async def test_input_sizing_error_is_bounded_and_sanitized(error):
    class Broken(Script):
        def input_size(self, request):
            raise error

    a = Broken()
    db, rid, rt, out = await run_one(a)
    assert not out["active"] and out["reason"] == "configuration"
    assert not a.calls and "private" not in encode(out)


async def test_invalid_size_interface_and_nested_model_error_are_sanitized():
    class Broken(Script):
        @property
        def input_size(self):
            raise ValueError("secret property")

    class Nested(Script):
        def input_size(self, req):
            error = ModelError("context")
            error.args = ({"reason": "secret detail"},)
            raise error

    for model in (Broken(), Nested()):
        _, _, _, status = await run_one(model)
        assert status["reason"] in ("configuration", "transport")
        assert not status["active"] and "secret" not in encode(status)


async def test_provider_overspend_signal_freezes_unpriced_usage():
    a = Script(ModelError("overspend"))
    db, rid, rt, out = await run_one(a)
    assert out["reason"] == "overspend" and out["frozen"]
    assert out["budget"]["held_micros"] == 22000
    assert out["unsettled"] and not out["active"]


@pytest.mark.parametrize("when", ["withdrawn", "create", "start"])
async def test_dynamic_material_admission_checks_precede_first_durable_copy(when):
    a = Script(PLAIN)
    allowed = when != "withdrawn"

    def revoke():
        nonlocal allowed
        a.access, allowed = "v2", False

    async def verify(items):
        return allowed

    async def recall(goal):
        return (PAGE,)

    class WaitToCreate(Interrupt):
        async def create(self, scope, rid, build):
            if when == "create":
                revoke()
            await super().create(scope, rid, build)

    db = WaitToCreate()
    task = Task("x", "inspect", (), initial=(PAGE,), verify=verify)
    if when == "start":
        db.before = ("start", revoke)
        task = replace(task, initial=(), recall=recall)
    rt = a.host(db, resolve=lambda _: (task,))
    if when == "start":
        out = await rt.recover(await rt.submit((task,)))
        assert out["reason"] == "permission"
        assert PAGE.summary not in encode(db.row())
    else:
        with pytest.raises(PermissionError):
            await rt.submit((task,))
        assert not db.rows
    assert not a.calls


@pytest.mark.parametrize("attr", ["access", "grant"])
@pytest.mark.parametrize("approved", [True, False])
async def test_withdrawal_before_intent_does_not_create_a_dispatch_liability(attr, approved):
    db, a = Interrupt(), Script(READ, FINISH)
    tool = a.tool(policy=Policy.REQUIRE_APPROVAL, read_only=False, cost_micros=15)
    rt = a.host(db, tool=tool)
    rid = await rt.submit((BASE,), limits=LIMITS)
    if approved:
        await rt.recover(rid)
        [q] = await rt.pending(rid)
        await rt.respond(rid, q["request_id"], approved=True)
    db.before = ("intent", lambda: setattr(a, attr, "v2"))
    out = await rt.recover(rid)
    assert out["reason"] == "permission"
    assert out["calls"][-1]["stage"] == "released" and not out["unsettled"]
    assert out["budget"]["cost_micros"] == (280 if approved else 0)
    assert not out["budget"]["held_tokens"] and not a.hits
    if approved:
        assert out["humans"][0]["status"] == "cancelled"


async def test_known_timeout_without_usage_accepts_only_the_original_late_reply():
    async def late(ticket):
        sleep(0.025)  # noqa: ASYNC251 - deliberately exceed a cooperative timeout
        return Reply(encode(PLAIN), "test", None, None)

    a = Script(late)
    db, rid, rt, out = await run_one(
        a, Task("x", "demo", ()), limits=replace(LIMITS, model_timeout_s=0.005)
    )
    assert out["reason"] == "timeout" and "candidate" not in encode(db.row())
    [ticket] = a.calls
    cid = ticket.call_id
    for returned, accepted in ((ASK, False), (PLAIN, True)):
        a.receipts[cid] = Receipt(ticket, reply=Reply(encode(returned), "test", 100, 20))
        assert await rt.reconcile(rid, cid) is accepted
    after = await rt.get_status(rid)
    assert after["budget"]["held_tokens"] == 0 and after["reason"] == "timeout"


@pytest.mark.parametrize("early_usage", [True, False])
@pytest.mark.parametrize("has_usage", [True, False])
async def test_old_generation_can_meter_but_cannot_change_the_attested_response(
    early_usage, has_usage
):
    import asyncio

    started, release = asyncio.Event(), asyncio.Event()

    async def hold(ticket):
        started.set()
        await release.wait()
        return Reply(encode(PLAIN), "test", *((100, 20) if has_usage else (None, None)))

    db, a = Local(), Script(hold)
    owner, newcomer = a.host(db), a.host(db)
    rid = await owner.submit((Task("x", "demo", ()),), limits=LIMITS)
    old = asyncio.create_task(owner.recover(rid))
    await asyncio.wait_for(started.wait(), 2)
    db.now += 16_000_000
    assert (await newcomer.recover(rid))["status"] == "waiting_receipt"
    [ticket] = a.calls
    cid = ticket.call_id
    if early_usage:
        a.receipts[cid] = Receipt(ticket, usage=(100, 20))
        assert await newcomer.reconcile(rid, cid)
    release.set()
    with pytest.raises(Busy):
        await old
    paid = await newcomer.get_status(rid)
    assert paid["budget"]["cost_micros"] == (280 if early_usage or has_usage else 0)
    assert paid["status"] == "waiting_receipt"
    assert paid["calls"][0]["receipt_digest"]
    for returned, status in ((ASK, "waiting_receipt"), (PLAIN, "completed")):
        a.receipts[cid] = Receipt(ticket, reply=Reply(encode(returned), "test", 100, 20))
        out = await newcomer.recover(rid)
        assert out["status"] == status and not out["humans"]
        if status == "completed":
            assert out["budget"]["cost_micros"] == 280 and not out["unsettled"]
        else:
            assert out["budget"] == paid["budget"]


async def test_cancel_during_last_source_check_prevents_dispatch():
    import asyncio

    db, a = Interrupt(), Script(PLAIN)
    confirmed, entered, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def verify(items):
        if confirmed.is_set():
            entered.set()
            await release.wait()
        return True

    db.before = ("confirm", confirmed.set)
    task = Task("demo", "check", (), initial=(PAGE,), verify=verify)
    rt = a.host(db, resolve=lambda _: (task,))
    rid = await rt.submit((task,), limits=LIMITS)
    driving = asyncio.create_task(rt.recover(rid))
    await asyncio.wait_for(entered.wait(), 2)
    assert await rt.cancel(rid)
    release.set()
    final = await driving
    assert final["status"] == "cancelled" and not a.calls


@pytest.mark.parametrize("reason", ["permission", "checkpoint_size"])
async def test_refused_local_copy_still_accepts_late_usage_on_the_original_reply(
    reason, monkeypatch
):
    a = Script()
    db = Interrupt()
    task = Task("x", "goal", ())
    answer = action(answer="x" * 30000)
    if reason == "checkpoint_size":
        monkeypatch.setattr("agentx.runtime.reliable.MAX_BYTES", 65536 + 12000)
    else:
        db.before = ("record", lambda: setattr(a, "access", "v2"))
    a.script.append(Reply(encode(answer), "test", None, None))
    rt = a.host(db)
    rid = await rt.submit((task,), limits=LIMITS)
    out = await rt.recover(rid)
    assert out["reason"] == reason and "x" * 30000 not in encode(db.row())
    assert out["budget"]["held_tokens"] == 10000
    [ticket] = a.calls
    a.receipts[ticket.call_id] = Receipt(ticket, reply=Reply(encode(answer), "test", 100, 20))
    assert await rt.reconcile(rid, ticket.call_id)
    state = await rt.get_status(rid)
    assert state["budget"]["cost_micros"] == 280 and not state["active"]
    assert state["reason"] == reason and "x" * 30000 not in encode(db.row())


async def test_grant_changed_while_initial_recall_in_flight_is_not_resampled_as_valid():
    a, db = Script(), Local()

    async def recall(goal):
        a.access = "v2"
        return (PAGE,)

    async def verify(items):
        return True

    task = Task("demo", "goal", (), recall=recall, verify=verify)
    rt = a.host(db, resolve=lambda _: (task,))
    out = await rt.recover(await rt.submit((task,)))
    assert out["reason"] == "permission" and not a.calls
    assert PAGE.summary not in encode(db.row())


@pytest.mark.parametrize("usage_first", [True, False])
async def test_reconciliation_can_pin_a_proof_before_or_after_a_meter(usage_first):
    a = Script(TimeoutError())
    _, rid, rt, _ = await run_one(a, Task("x", "goal", ()))
    [ticket] = a.calls
    cid = ticket.call_id
    cost = Receipt(ticket, usage=(100, 20))
    proof = Receipt(ticket, reply=Reply(encode(PLAIN), "test", None, None))
    for evidence in (cost, proof) if usage_first else (proof, cost):
        a.receipts[cid] = evidence
        assert await rt.reconcile(rid, cid)
        assert not await rt.reconcile(rid, cid)
    a.receipts[cid] = Receipt(ticket, reply=Reply(encode(ASK), "test", 100, 20))
    state = await rt.recover(rid)
    assert state["status"] == "waiting_receipt" and state["budget"]["cost_micros"] == 280
    a.receipts[cid] = proof
    after = await rt.recover(rid)
    assert after["status"] == "completed" and after["budget"] == state["budget"]


async def test_returning_tool_pins_result_even_though_dispatch_fee_is_already_paid():
    import asyncio

    db, a = Local(), Script(READ, FINISH)
    started, release = asyncio.Event(), asyncio.Event()

    async def hold(args):
        items = await a.read(args)
        started.set()
        await release.wait()
        return items

    tool = a.tool(invoke=hold, cost_micros=12, retries=1)
    owner, new = a.host(db, tool=tool), a.host(db, tool=tool)
    rid = await owner.submit((BASE,), limits=LIMITS)
    old = asyncio.create_task(owner.recover(rid))
    await asyncio.wait_for(started.wait(), 2)
    db.now += 16_000_000
    waiting = await new.recover(rid)
    assert waiting["status"] == "waiting_receipt" and waiting["budget"]["cost_micros"] == 292
    release.set()
    with pytest.raises(Busy):
        await old
    [(ticket, _)] = a.hits
    cid = ticket.call_id
    a.receipts[cid] = Receipt(ticket, items=(replace(PAGE, summary="changed"),))
    out = await new.recover(rid)
    assert out["status"] == "waiting_receipt" and out["budget"] == waiting["budget"]
    assert "changed" not in encode(db.row())
    a.receipts[cid] = Receipt(ticket, error="retryable")
    conflict = await new.recover(rid)
    assert conflict["status"] == "waiting_receipt" and conflict["budget"] == waiting["budget"]
    assert len(a.hits) == 1
    a.receipts[cid] = Receipt(ticket, items=(PAGE,))
    final = await new.recover(rid)
    assert final["status"] == "completed" and final["budget"]["cost_micros"] == 572
    assert len(a.hits) == 1 and len(a.calls) == 2


async def test_deadline_after_scheduling_is_a_terminal_budget_stop_not_busy():
    class PassedDuringQueue(Local):
        move = False

        async def change(self, scope, run_id, edit):
            result = await super().change(scope, run_id, edit)
            if edit.__name__ == "_claim":
                self.move = True
            return result

        async def read(self, scope, run_id):
            row, now = await super().read(scope, run_id)
            if self.move:
                self.move = False
                self.now = row["deadline_us"]
            return row, now

    a = Script(PLAIN)
    rt = a.host(PassedDuringQueue())
    rid = await rt.submit((BASE,), limits=LIMITS)
    out = await rt.recover(rid)
    assert not a.calls and not out["active"]
    assert out["status"] == "budget_exhausted" and out["reason"] == "time"


@pytest.mark.parametrize(
    "order",
    [
        "full-stop",
        "stop-full",
        "proof-stop-meter",
        "meter-stop-proof",
        "stop-proof-meter",
        "stop-meter-proof",
        "proof-meter-stop",
        "meter-proof-stop",
    ],
)
async def test_cancel_retains_proof_and_usage_in_any_order_without_reopening(order):
    a = Script(TimeoutError())
    db, rid, rt, _ = await run_one(a)
    [ticket] = a.calls
    cid = ticket.call_id
    receipts = {
        "proof": Receipt(ticket, reply=Reply(encode(READ), "test", None, None)),
        "meter": Receipt(ticket, usage=(100, 20)),
        "full": Receipt(ticket, reply=Reply(encode(READ), "test", 100, 20)),
    }
    metered = proved = closed = False
    for step in order.split("-"):
        if step == "stop":
            closed = True
            assert await rt.cancel(rid)
        else:
            proved |= step in ("proof", "full")
            metered |= step in ("meter", "full")
            a.receipts[cid] = receipts[step]
            assert await rt.reconcile(rid, cid)
        out = await rt.get_status(rid)
        assert out["budget"]["held_tokens"] == (0 if metered else 10000)
        assert out["budget"]["cost_micros"] == (280 if metered else 0)
        assert out["unsettled"] == (not (closed and proved and metered))
        assert out["unsettled"] == (rid in await rt.list_unsettled_runs())
    a.receipts[cid] = receipts["full"]
    assert not await rt.reconcile(rid, cid)
    assert not a.hits and len(a.calls) == 1 and out["status"] == "cancelled"
    assert await rt.recover(rid) == out
