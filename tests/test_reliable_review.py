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
from agentx.runtime import Item, Policy, Receipt, Task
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
