"""Durable protocol checks with explicit database time. Real death cases run on MySQL."""

import asyncio
import io
from dataclasses import replace

import pytest
from pydantic import BaseModel, Field

from agentx.config import Settings
from agentx.llm import Reply, decode, encode
from agentx.observability import Observability
from agentx.runtime import (
    Busy,
    Item,
    Limits,
    Policy,
    Receipt,
    ReliableRuntime,
    RetryableToolError,
    Task,
    Tool,
    current_ticket,
)
from agentx.runtime.store import InvalidCheckpoint, RunExists, StoreError

pytestmark = pytest.mark.asyncio


class Local:
    """Commit by replacing the canonical record. A failed edit rolls back."""

    def __init__(self):
        self.rows = {}
        self.lock = asyncio.Lock()
        self.now = 1_800_000_000_000_000
        self.after = None
        self.fail = ""
        self.commits = []

    async def create(self, scope, run_id, build):
        if (scope, run_id) in self.rows:
            raise RunExists
        self.rows[scope, run_id] = encode(build(self.now))

    async def read(self, scope, run_id):
        return decode(self.rows[scope, run_id]), self.now

    def row(self):
        return decode(next(iter(self.rows.values())))

    async def change(self, scope, run_id, edit):
        async with self.lock:
            d, now = await self.read(scope, run_id)
            before = d["revision"]
            result = edit(d, now)
            self.rows[scope, run_id] = encode(d)
        if before != d["revision"]:
            self.commits.append(d["checkpoint"])
            if self.fail == d["checkpoint"]:
                self.fail = ""
                raise StoreError("commit confirmation missing")
            if self.after is not None:
                await self.after(d)
        return result

    async def discover(self, scope, *, after=0, limit=100, unsettled=False):
        flag = "unsettled" if unsettled else "active"
        return tuple(
            sorted(
                r
                for s, r in self.rows
                if s == scope and r > after and decode(self.rows[s, r])[flag]
            )
        )[:limit]


class Arguments(BaseModel):
    page: int = Field(default=1, ge=1)


def action(kind="finish", *, calls=(), answer="", refs=()):
    return dict(
        action=kind,
        calls=[dict(name=name, arguments=encode(args)) for name, args in calls],
        answer=answer,
        refs=list(refs),
        reason="",
        question="",
        options=[],
    )


FINISH = action(answer="candidate", refs=["p1"])
PLAIN = action(answer="candidate")
ASK = dict(action("ask_human"), question="Which shift?", reason="Different rules")
READ = action("tools", calls=[("read", {})])
LIMITS = Limits(
    input_bytes=9000,
    output_tokens=1000,
    call_tokens=10_000,
    tokens=50_000,
    max_cost_micros=100_000,
    input_micros=2,
    output_micros=4,
)
PAGE = Item("p1", "condition AND counterexample", detail="original", version="1")
BASE = Task("count", "Inspect", ("read",), require_refs=True)


class Script:
    name, model = "local", "test"

    def __init__(self, *actions):
        self.script = list(actions)
        self.calls = []
        self.hits = []
        self.inputs = []
        self.receipts = {}
        self.probes = []
        self.grant = "v1"
        self.access = "v1"

    async def generate(self, request):
        ticket = current_ticket()
        self.calls.append(ticket)
        self.inputs.append(decode(request.data))
        result = self.script.pop(0)
        if isinstance(result, Exception):
            raise result
        if callable(result):
            return await result(ticket)
        if isinstance(result, Reply):
            return result
        return Reply(encode(result), self.model, 100, 20)

    async def lookup(self, ticket):
        self.probes.append(ticket)
        return self.receipts.get(ticket.call_id)

    async def read(self, args):
        self.hits.append((current_ticket(), args.page))
        return (PAGE,)

    def tool(self, **kw):
        return replace(
            Tool("read", "safe", Arguments, self.read, authorize=lambda: self.grant), **kw
        )

    def host(self, store, *, tool=None, **kw):
        params = dict(
            store=store,
            scope="private",
            operator="a",
            revision="v1",
            authorize=lambda: self.access,
            lookup=self.lookup,
        )
        return ReliableRuntime(self, (tool or self.tool(),), **(params | kw))


async def run_one(script, task=BASE, *, limits=LIMITS, **kw):
    db = Local()
    host = script.host(db, **kw)
    rid = await host.submit((task,), limits=limits)
    return db, rid, host, await host.recover(rid)


async def test_completed_reuse_omits_prompts_and_verifies_result_after_deadline():
    a = Script(READ, FINISH)
    db, rid, rt, v = await run_one(a)
    assert v["status"] == "completed" and len(a.hits) == 1
    assert v["budget"]["cost_micros"] == 560
    assert v["calls"][-1]["stage"] == "applied"
    assert "original" not in encode(v) and "candidate" not in encode(v)
    assert encode(db.row()).count("condition AND counterexample") == 1
    assert "Propose ONE" not in encode(db.row())
    db.now = v["deadline_us"] + 1
    new = a.host(db)
    assert await new.list_recoverable_runs() == ()
    assert await new.recover(rid) == v
    assert (await new.get_result(rid))[0]["refs"] == ["p1"]
    assert len(a.calls) == 2 and not a.probes
    a.grant = "v2"
    with pytest.raises(PermissionError):
        await rt.get_result(rid)


@pytest.mark.parametrize(
    "point",
    [
        "run.claimed",
        "task.started",
        "model.prepared",
        "model.received",
        "model.applied",
        "tool.prepared",
        "tool.received",
        "tool.applied",
        "work.updated",
        "task.completed",
        "run.completed",
    ],
)
async def test_each_known_commit_and_missing_confirmation(point):
    db, a = Local(), Script(READ, FINISH)
    rt = a.host(db)
    rid = await rt.submit((BASE,), limits=LIMITS)
    db.fail = point
    with pytest.raises(StoreError):
        await rt.recover(rid)
    before = await rt.get_status(rid)
    assert before["checkpoint"] == point
    db.now += 16_000_000
    v = await a.host(db).recover(rid)
    assert v["status"] == "completed"
    assert v["deadline_us"] == before["deadline_us"]
    assert len(a.hits) == 1 and len(a.calls) == 2 and not a.probes
    assert v["budget"]["calls"] == v["budget"]["iterations"] == 2
    if point.endswith(".prepared"):
        old = next(c for c in v["calls"] if c["stage"] == "released")
        retry = next(
            c
            for c in v["calls"]
            if c["iteration"] == old["iteration"]
            and c["kind"] == old["kind"]
            and c["stage"] == "applied"
        )
        assert old["operation"] == retry["operation"] and old["call_id"] != retry["call_id"]


async def test_no_run_creation_or_information_via_conflicting_id_or_operator():
    db, a = Local(), Script(READ, FINISH)
    rt = a.host(db)
    rid = await rt.submit((BASE,), run_id=444)
    with pytest.raises(RunExists):
        await rt.submit((replace(BASE, goal="other"),), run_id=rid)
    for args in (dict(scope="other"), dict(operator="other")):
        other = a.host(db, **args)
        for method in (
            other.get_result,
            other.get_status,
            other.cancel,
            other.pending,
            other.recover,
        ):
            with pytest.raises(KeyError):
                await method(rid)
        assert await other.list_recoverable_runs() == ()
    assert not a.calls and (await rt.get_status(rid))["status"] == "queued"


async def test_cancel_while_waiting():
    a = Script(ASK)
    db, rid, _, v = await run_one(a)
    rt = a.host(db)
    assert v["status"] == "waiting_human" and not v["lease_until_us"]
    [q] = await rt.pending(rid)
    assert await rt.cancel(rid) and not await rt.cancel(rid)
    assert not await rt.pending(rid)
    with pytest.raises(ValueError):
        await rt.respond(rid, q["request_id"], answer="late")
    assert (await rt.recover(rid))["status"] == "cancelled"
    assert len(a.calls) == 1


async def test_cross_process_clarification_approval_once_and_no_default_leak():
    a = Script(ASK, READ, FINISH)
    tool = a.tool(policy=Policy.REQUIRE_APPROVAL, cost_micros=30)
    db, rid, rt, v = await run_one(a, tool=tool)
    [q] = await rt.pending(rid)
    request = q["request_id"]
    with pytest.raises(ValueError):
        await rt.respond(rid, request, approved=True)
    db.fail = "human.responded"
    with pytest.raises(StoreError):
        await rt.respond(rid, request, answer="closing shift")
    rt = a.host(db, tool=tool)
    assert not await rt.pending(rid)
    with pytest.raises(ValueError):
        await rt.respond(rid, request, answer="different")
    assert (await rt.recover(rid))["status"] == "waiting_human"
    [q] = await rt.pending(rid)
    assert q["kind"] == "approval" and decode(q["arguments"]) == {"page": 1}
    assert q["cost_micros"] == 30 and q["version"] == "1" and q["scope"] == "default"
    race = await asyncio.gather(
        *(rt.respond(rid, q["request_id"], approved=True) for _ in range(4)),
        return_exceptions=True,
    )
    assert race.count(None) == 1 and sum(isinstance(x, ValueError) for x in race) == 3
    db.fail = "tool.prepared"
    with pytest.raises(StoreError):
        await rt.recover(rid)
    assert (await rt.get_status(rid))["budget"]["held_micros"] == 30 and not a.hits
    db.now += 20_000_000
    new = a.host(db, tool=tool)
    out = await new.recover(rid)
    assert out["status"] == "completed" and len(a.hits) == 1
    assert out["created_us"] == v["created_us"] and out["budget"]["questions"] == 2
    assert all(h["status"] == "consumed" for h in out["humans"])
    assert a.inputs[-1]["human"] == [dict(question="Which shift?", answer="closing shift")]
    assert a.inputs[-1]["feedback"][0]["arguments"] == {}
    assert out["budget"]["cost_micros"] == 870
    assert await new.recover(rid) == out


async def test_no_receipt_until_cutoff_goes_to_manual_then_meter_only():
    a = Script(TimeoutError(), PLAIN)
    db, rid, rt, v = await run_one(a, reconcile_s=20)
    assert v["status"] == "waiting_receipt" and not v["lease_until_us"]
    assert v["unsettled"] and v["budget"]["held_micros"] == 22000
    [c] = a.calls
    assert await rt.list_unsettled_runs() == (rid,)
    assert (await rt.recover(rid))["status"] == "waiting_receipt"
    db.now += 20_000_000
    stopped = await a.host(db, reconcile_s=300).recover(rid)
    assert stopped["status"] == "manual_review" and not stopped["active"]
    assert stopped["budget"] == v["budget"]
    assert await rt.list_recoverable_runs() == ()
    a.receipts[c.call_id] = Receipt(c, reply=Reply(encode(PLAIN), a.model, 100, 20))
    assert await rt.reconcile(rid, c.call_id)
    assert not await rt.reconcile(rid, c.call_id)
    final = await rt.recover(rid)
    assert final["status"] == "manual_review" and not final["budget"]["held_tokens"]
    assert final["budget"]["cost_micros"] == 280
    assert not (await rt.get_result(rid))[0]["answer"]
    assert a.calls == [c] and not a.hits


@pytest.mark.parametrize(
    "field",
    ["operation", "fingerprint", "task_id", "call_id", "run_id", "attempt_id", "name", "kind"],
)
async def test_lookup_must_match_entire_ticket(field):
    a = Script(OSError("private"))
    db, rid, rt, v = await run_one(a)
    [c] = a.calls
    other = getattr(c, field)
    wrong = replace(c, **{field: other + 1 if type(other) is int else "unexpected"})
    result = Reply(encode(PLAIN), a.model, 99, 2)
    a.receipts[c.call_id] = Receipt(wrong, reply=result)
    assert not await rt.reconcile(rid, c.call_id)
    assert (await rt.recover(rid))["budget"] == v["budget"]
    assert not await rt.get_result(rid)
    a.receipts[c.call_id] = Receipt(c, reply=result)
    out = await a.host(db).recover(rid)
    assert out["status"] == "failed" and out["reason"] == "invalid_refs"
    assert out["budget"]["cost_micros"] == 206
    assert len(a.calls) == 1 and not await rt.list_unsettled_runs()


async def test_unknown_usage_retains_candidate_even_when_metered_later_concurrently():
    a = Script(Reply(encode(PLAIN), "test", None, None))
    db, rid, rt, v = await run_one(a, Task("a", "goal", ()))
    assert v["status"] == "completed" and v["budget"]["held_tokens"] == 10000
    assert v["budget"]["held_micros"] == 22000 and await rt.get_result(rid)
    [c] = a.calls
    a.receipts[c.call_id] = Receipt(c, usage=(100, 20))
    seen = await asyncio.gather(*(a.host(db).reconcile(rid, c.call_id) for _ in range(10)))
    assert sum(seen) == 1
    out = await rt.recover(rid)
    assert out["budget"]["cost_micros"] == 280
    assert not out["unsettled"] and len(a.calls) == 1
    assert out["status"] == "completed" and v["ended_us"] == out["ended_us"]


async def test_known_result_not_rerun_if_unknown_usage_ties_up_last_tokens():
    a = Script(Reply(encode(READ), "test", None, None), FINISH)
    _, _, _, v = await run_one(a, limits=replace(LIMITS, tokens=10000))
    assert v["status"] == "budget_exhausted" and v["reason"] == "tokens"
    assert v["budget"]["held_tokens"] == 10000 and v["unsettled"]
    assert len(a.calls) == len(a.hits) == 1


async def test_overspend_freezes_future_work_and_honors_actual_amount():
    a = Script(Reply(encode(READ), "test", 12000, 7))
    db, rid, rt, v = await run_one(a)
    assert v["status"] == "budget_exhausted" and v["reason"] == "overspend" and v["frozen"]
    assert v["budget"]["cost_micros"] == 24028 and not a.hits
    assert await a.host(db).recover(rid) == v


async def test_late_excess_is_visible_without_resurrecting_terminal_state():
    a = Script(Reply(encode(PLAIN), "test", None, None))
    _, rid, rt, v = await run_one(a, Task("a", "goal", ()))
    [c] = a.calls
    a.receipts[c.call_id] = Receipt(c, usage=(100, 1001))
    assert await rt.reconcile(rid, c.call_id)
    out = await rt.recover(rid)
    assert out["status"] == v["status"] == "completed"
    assert out["frozen"] and out["budget"]["output_tokens"] == 1001


async def test_retry_only_explicit_safe_failure_same_operation_new_call():
    a = Script(READ, FINISH)

    async def transient(args):
        if not a.hits:
            a.hits.append((current_ticket(), args.page))
            raise RetryableToolError
        return await a.read(args)

    _, _, _, v = await run_one(a, tool=a.tool(invoke=transient, retries=2, cost_micros=4))
    assert v["status"] == "completed" and v["budget"]["cost_micros"] == 568
    assert v["budget"]["tools"] == 2 and v["budget"]["retries"] == 1
    (one, _), (two, _) = a.hits
    assert one.call_id != two.call_id and one.operation == two.operation
    assert one.fingerprint == two.fingerprint
    assert v["calls"][2]["retry_of"] == one.call_id


async def test_unknown_tool_cannot_retry_and_lookup_only_applies_once():
    a = Script(READ, FINISH)

    async def broken(args):
        a.hits.append((current_ticket(), args.page))
        raise RuntimeError("unknown result")

    tool = a.tool(invoke=broken, retries=2, cost_micros=8)
    db, rid, rt, v = await run_one(a, tool=tool)
    assert v["status"] == "waiting_receipt" and v["budget"]["cost_micros"] == 288
    assert (await rt.recover(rid))["status"] == "waiting_receipt"
    [(ticket, _)] = a.hits
    a.receipts[ticket.call_id] = Receipt(ticket, items=(PAGE,))
    out = await a.host(db, tool=tool).recover(rid)
    assert out["status"] == "completed" and not out["unsettled"]
    assert out["budget"]["tools"] == 1 and len(a.hits) == 1


async def test_batch_can_be_resumed_midway_and_reuses_prior_feedback():
    a = Script(
        action(
            "tools",
            calls=[
                ("read", {}),
                ("read", {"page": 1}),
                ("read", {"page": 3}),
                ("read", {"page": -1}),
                ("absent", {}),
            ],
        ),
        FINISH,
    )
    db = Local()
    rt = a.host(db)
    rid = await rt.submit((BASE,), limits=LIMITS)
    db.fail = "tool.applied"
    with pytest.raises(StoreError):
        await rt.recover(rid)
    db.now += 16_000_000
    assert (await a.host(db).recover(rid))["status"] == "completed"
    assert [e[1] for e in a.hits] == [1, 3]
    assert [r["status"] for r in a.inputs[-1]["feedback"]] == [
        "ok",
        "duplicate",
        "ok",
        "invalid_arguments",
        "not_available",
    ]


async def test_altered_plan_approval_or_authority_never_survives_restart():
    for change in ("grant", "revision", "tool", "permission", "policy", "plan", "access"):
        a = Script(READ, FINISH)
        tool = a.tool(policy=Policy.REQUIRE_APPROVAL)
        db, rid, rt, _ = await run_one(a, tool=tool)
        [q] = await rt.pending(rid)
        await rt.respond(rid, q["request_id"], approved=True)
        new = dict(tool=tool)
        if change == "grant":
            a.grant = "new"
        if change == "revision":
            new["revision"] = "v2"
        if change == "tool":
            new["tool"] = replace(tool, version="2")
        if change == "permission":
            new["tool"] = replace(tool, permission="other")
        if change == "policy":
            new["tool"] = replace(tool, policy=Policy.DENY)
        if change == "plan":
            new["resolve"] = lambda _: (replace(BASE, goal="different"),)
        if change == "access":
            a.access = "v2"
        out = await a.host(db, **new).recover(rid)
        assert out["status"] == "failed" and not a.hits, change
        assert out["humans"][0]["status"] == "cancelled"


@pytest.mark.parametrize(
    "point", ["model.prepared", "model.sent", "tool.prepared", "tool.sent"]
)
async def test_cancellation_visible_before_adapter_entry_cannot_dispatch(point):
    db, a = Local(), Script(READ, FINISH)
    rt = a.host(db)
    rid = await rt.submit((BASE,), limits=LIMITS)

    async def after(state):
        if state["checkpoint"] == point:
            assert await a.host(db).cancel(rid)

    db.after = after
    v = await rt.recover(rid)
    assert v["status"] == "cancelled"
    assert not a.hits and len(a.calls) == int(point.startswith("tool"))
    if point.endswith(".prepared"):
        assert v["calls"][-1]["stage"] == "released"
        assert not v["budget"]["held_tokens"]


async def test_suspended_sender_cannot_enter_adapter_after_lease_loss():
    db, a = Local(), Script(READ, FINISH)
    rt = a.host(db)
    rid = await rt.submit((BASE,), limits=LIMITS)

    async def after(state):
        if state["checkpoint"] == "model.sent":
            db.now += 16_000_000
            out = await a.host(db).recover(rid)
            assert out["status"] == "waiting_receipt"

    db.after = after
    with pytest.raises(Busy):
        await rt.recover(rid)
    assert not a.calls
    assert (await rt.get_status(rid))["budget"]["held_micros"] == 22000


async def test_granted_action_may_expire_after_intent_before_await_returns():
    a = Script(READ, FINISH)
    tool = a.tool(policy=Policy.REQUIRE_APPROVAL)
    db, rid, rt, _ = await run_one(a, tool=tool)
    [q] = await rt.pending(rid)
    await rt.respond(rid, q["request_id"], approved=True)

    async def after(state):
        if state["checkpoint"] == "tool.sent":
            db.now += 2_000_000

    db.after = after
    db.now = q["expires_us"] - 1
    out = await rt.recover(rid)
    assert not a.hits and out["status"] != "completed"


async def test_recheck_dynamic_read_after_db_wait():
    db, a = Local(), Script(PLAIN)
    permitted = True

    async def verify(items):
        return items == (PAGE,) and permitted

    async def after(state):
        nonlocal permitted
        if state["checkpoint"] == "model.prepared":
            permitted = False

    db.after = after
    tasks = (Task("a", "demo", (), initial=(PAGE,), verify=verify),)
    rt = a.host(db, resolve=lambda rid: tasks)
    rid = await rt.submit(tasks)
    out = await rt.recover(rid)
    assert not a.calls and out["status"] == "failed"


async def test_deadline_while_reserving_and_recovery():
    db, a = Local(), Script(READ)
    rt = a.host(db)
    rid = await rt.submit((BASE,), limits=replace(LIMITS, timeout_s=1))

    async def after(row):
        if row["checkpoint"] == "model.prepared":
            db.now = row["deadline_us"]

    db.after = after
    out = await rt.recover(rid)
    assert out["reason"] == "time" and not a.calls
    assert out["budget"]["calls"] == 0
    assert (await a.host(db).recover(rid)) == out


@pytest.mark.parametrize("field", ["format_version", "progress", "limits", "episode", "work"])
async def test_damaged_checkpoint_is_never_an_empty_run(field):
    a = Script(ASK)
    db, rid, rt, _ = await run_one(a)
    raw = db.row()
    if field == "format_version":
        raw["format_version"] = "agentx.run/2"
    if field == "progress":
        raw["tasks"][0]["iteration"] = 0
    if field == "limits":
        del raw["limits"]["max_calls"]
    if field == "episode":
        raw["calls"][0]["task_id"] = 111
    if field == "work":
        raw["tasks"][0]["work"]["version"] = "new"
    db.rows[next(iter(db.rows))] = encode(raw)
    with pytest.raises(InvalidCheckpoint):
        await rt.recover(rid)
    assert len(a.calls) == 1


async def test_incompatible_context_or_tool_cannot_be_reused_in_new_run():
    db, a = Local(), Script(READ)
    rt = a.host(db)
    rid = await rt.submit((BASE,))
    db.fail = "model.received"
    with pytest.raises(StoreError):
        await rt.recover(rid)
    db.now += 30_000_000
    assert (await a.host(db, tool=a.tool(cost_micros=1)).recover(rid))["status"] == "failed"
    assert not a.hits and len(a.calls) == 1


async def test_diagnostics_never_contain_human_tool_result_or_nested_exception():
    from agentx.observability import MemoryExporter

    marker = "private-recovery-marker"

    class Broken(MemoryExporter):
        async def export(self, spans):
            await super().export(spans)
            raise ValueError({"nested": (marker,)})

    async def fail(args):
        try:
            raise KeyError(marker)
        except KeyError as inner:
            raise RuntimeError({"detail": marker}) from inner

    logs = io.StringIO()
    exporter = Broken()
    script = Script(dict(ASK, question=marker), READ)
    plan = replace(BASE, goal=marker, initial=(Item("secret", marker),))
    async with Observability(Settings(), stream=logs, exporter=exporter) as obs:
        db, rid, rt, _ = await run_one(
            script, task=plan, obs=obs, tool=script.tool(invoke=fail)
        )
        [q] = await rt.pending(rid)
        await rt.respond(rid, q["request_id"], answer=marker)
        after = await rt.recover(rid)
    assert after["status"] == "waiting_receipt" and marker in encode(db.row())
    assert obs.stats.export_errors
    assert marker not in encode(after) + logs.getvalue() + repr(
        [s.to_json() for s in exporter.spans]
    )
    events = [decode(r) for r in logs.getvalue().splitlines()]
    assert len({e["trace_id"] for e in events if e["operation"] == "runtime.run"}) == 2
    assert {e["run_id"] for e in events} == {rid}
    assert {c["call_id"] for c in after["calls"]} == {
        e["call_id"] for e in events if e["operation"] in {"runtime.model", "runtime.tool"}
    }


async def test_independent_task_finishes_before_clarification_join_and_no_context_leak():
    class Graph(Script):
        async def generate(self, req):
            data = decode(req.data)
            self.calls.append(data["goal"])
            if data["goal"] == "wait" and not data["human"]:
                return Reply(encode(ASK), self.model, 20, 31)
            assert bool(data["human"]) == (data["goal"] == "wait")
            return Reply(encode(PLAIN), self.model, 20, 32)

    a = Graph()
    db = Local()
    tasks = (
        Task("wait", "wait", ()),
        Task("b", "independent", ()),
        Task("join", "join", (), depends_on=("wait", "b")),
    )
    rt = a.host(db, max_runs=1, max_tasks=1)
    rid = await rt.submit(tasks)
    status = await rt.recover(rid)
    assert [t["status"] for t in status["tasks"]] == ["waiting_human", "completed", "queued"]
    other = await rt.submit((Task("other", "second", ()),))
    async with asyncio.timeout(2):
        assert (await rt.recover(other))["status"] == "completed"
    [q] = await rt.pending(rid)
    await rt.respond(rid, q["request_id"], answer="closing")
    status = await a.host(db).recover(rid)
    assert status["status"] == "completed"
    assert a.calls == ["wait", "independent", "second", "wait", "join"]


async def test_dependency_failure_does_not_unlock_join():
    db, a = Local(), Script(action("insufficient", answer="missing"), PLAIN)
    rt = a.host(db, max_tasks=1)
    rid = await rt.submit(
        (
            Task("a", "first", ()),
            Task("b", "second", ()),
            Task("c", "join", (), depends_on=("a", "b")),
        )
    )
    out = await rt.recover(rid)
    assert out["status"] == "partial"
    assert [t["status"] for t in out["tasks"]] == [
        "insufficient_information",
        "completed",
        "blocked",
    ]
    assert len(a.calls) == 2


async def test_approval_budget_rechecked_after_wait():
    a = Script(READ, FINISH)
    tool = a.tool(policy=Policy.REQUIRE_APPROVAL, cost_micros=5)
    db, rid, rt, v = await run_one(a, tool=tool, limits=replace(LIMITS, max_cost_micros=22000))
    [q] = await rt.pending(rid)
    await rt.respond(rid, q["request_id"], approved=True)
    assert (await a.host(db, tool=tool).recover(rid))["status"] == "budget_exhausted"
    assert len(a.calls) == 1 and len(a.hits) == 1
    assert v["deadline_us"] == (await rt.get_status(rid))["deadline_us"]


async def test_no_use_of_pending_approval_after_absolute_expiry_or_authority_loss():
    a = Script(READ, FINISH)
    db, rid, rt, v = await run_one(a, tool=a.tool(policy=Policy.REQUIRE_APPROVAL))
    [q] = await rt.pending(rid)
    a.access = None
    for method in (rt.get_status, rt.get_result, rt.pending, rt.recover, rt.cancel):
        with pytest.raises(PermissionError):
            await method(rid)
    with pytest.raises(PermissionError):
        await rt.respond(rid, q["request_id"], approved=True)
    a.access = "v1"
    assert (await rt.get_status(rid)) == v
    await rt.respond(rid, q["request_id"], approved=True)
    db.now = q["expires_us"]
    assert (await rt.recover(rid))["reason"] == "human_timeout"
    assert not a.hits


async def test_two_queries_per_batch_without_new_material_stop_across_restore():
    db, a = (
        Local(),
        Script(*[action("tools", calls=[("read", {"page": i})]) for i in range(1, 5)]),
    )

    async def empty(args):
        return ()

    tool = a.tool(invoke=empty)
    rt = a.host(db, tool=tool)
    rid = await rt.submit((BASE,))
    for i in (1, 2):
        db.fail = "work.updated"
        with pytest.raises(StoreError):
            await a.host(db, tool=tool).recover(rid)
        assert db.row()["tasks"][0]["work"]["empty_streak"] == i
        db.now += 16_000_000
    out = await a.host(db, tool=tool).recover(rid)
    assert out["status"] == "no_progress" and len(a.calls) == 3
    assert db.row()["tasks"][0]["work"]["stall_reason"] == "consecutive_empty"
    assert a.inputs[-1]["warning"]


async def test_fixed_cost_retry_budget_and_approved_writes_never_retry():
    for allow in (True, False):
        a = Script(READ, action("insufficient", answer="failed"))

        async def transient(args, a=a):
            a.hits.append(current_ticket())
            raise RetryableToolError()

        tool = a.tool(
            read_only=allow,
            invoke=transient,
            retries=1 if allow else 0,
            policy=Policy.ALLOW if allow else Policy.REQUIRE_APPROVAL,
        )
        _, rid, rt, v = await run_one(a, tool=tool, limits=replace(LIMITS, max_retries=0))
        if not allow:
            [q] = await rt.pending(rid)
            await rt.respond(rid, q["request_id"], approved=True)
            v = await rt.recover(rid)
            assert v["status"] == "insufficient_information"
        else:
            assert v["reason"] == "retries"
        assert len(a.hits) == 1 and v["budget"]["retries"] == 0


async def test_unknown_model_accounting_has_a_separate_deadline():
    a = Script(Reply(encode(PLAIN), "test", None, None))
    db, rid, rt, v = await run_one(a, Task("x", "demo", ()), reconcile_s=2)
    assert v["status"] == "completed" and v["calls"][0]["reconciliation"] == "pending"
    db.now += 2_000_000
    now = await rt.get_status(rid)
    assert now["calls"][0]["reconciliation"] == "manual" and now["budget"] == v["budget"]
    [ticket] = a.calls
    a.receipts[ticket.call_id] = Receipt(ticket, usage=(100, 20))
    with pytest.raises(PermissionError):
        await a.host(db, revision="other-account").reconcile(rid, ticket.call_id)
    assert await rt.reconcile(rid, ticket.call_id)
    assert not await rt.list_unsettled_runs()


async def test_row_limit_never_refunds_a_valid_meter(monkeypatch):
    monkeypatch.setattr("agentx.runtime.reliable.MAX_BYTES", 65536 + 12000)
    a = Script(action(answer="x" * 30000))
    db, rid, rt, out = await run_one(a, Task("a", "goal", ()))
    assert out["status"] == "budget_exhausted" and out["reason"] == "checkpoint_size"
    assert out["budget"]["cost_micros"] == 280 and not out["budget"]["held_tokens"]
    assert "x" * 30000 not in encode(db.row())
    assert await rt.recover(rid) == out


async def test_approval_does_not_earmark_funds_before_second_task_finishes():
    class Shared(Script):
        async def generate(self, req):
            goal = decode(req.data)["goal"]
            self.calls.append(current_ticket())
            return Reply(encode(READ if goal == "Inspect" else PLAIN), self.model, 100, 20)

    a = Shared()
    db = Local()
    tool = a.tool(policy=Policy.REQUIRE_APPROVAL, cost_micros=21900)
    rt = a.host(db, tool=tool, max_tasks=1)
    # Even if both model results arrive before the prompt is registered,
    # the tool can never spend past the ceiling.
    rid = await rt.submit(
        (BASE, Task("peer", "independent", ())), limits=replace(LIMITS, max_cost_micros=22300)
    )
    out = await rt.recover(rid)
    if out["status"] == "waiting_human":
        [q] = await rt.pending(rid)
        await rt.respond(rid, q["request_id"], approved=True)
        out = await rt.recover(rid)
    assert out["status"] == "partial" and not a.hits
    assert out["budget"]["cost_micros"] == 560
