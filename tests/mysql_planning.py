"""Synthetic V1 planning and process deaths, only in the isolated MySQL harness."""

import asyncio
import io
import os
import secrets
import signal
import subprocess
import sys
from dataclasses import asdict, replace

import pytest
from pydantic import BaseModel

from agentx.llm import FakeModel, Reply, decode, encode, fingerprint
from agentx.observability import Observability
from agentx.persistence import DatabaseSettings, open_database
from agentx.runtime import (
    Item,
    Limits,
    Planning,
    PlanningContext,
    Receipt,
    ReliableRuntime,
    Resources,
    RoleProviders,
    Route,
    Tool,
    action_schema,
    current_ticket,
)
from agentx.runtime.context import _INSTRUCTIONS
from agentx.runtime.critic import Claim, Draft, Verdict, candidate_action, decision_action
from agentx.runtime.receipts import Ticket
from agentx.runtime_sql import SQLRunStore
from agentx.session_sql import SQLSessionStore
from agentx.sessions import Plan, Principal, Sessions

_ENV = ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")
_LIMITS = Limits(
    max_calls=9,
    max_iterations=9,
    max_tools=1,
    max_questions=1,
    input_micros=2,
    output_micros=4,
    max_cost_micros=500_000,
)
_CUTS = (
    "model.sent",
    "plan.confirmation",
    "human.responded",
    "plan.approved",
    "model.received",
    None,
)
_ACTIONS = [
    "runtime_route",
    "runtime_plan",
    "runtime_candidate",
    "read_sheet",
    "runtime_candidate",
    "runtime_review",
    "runtime_candidate",
    "runtime_review",
    "runtime_candidate",
    "runtime_review",
]
_LOTS = {"crate-east": 27, "crate-west": 11}
_DAY = "2026-01-03"
_RID = 1401


def _db():
    return open_database(
        DatabaseSettings(
            host="127.0.0.1",
            port=int(os.environ[_ENV[0]]),
            database="agentx",
            username="ax_app",
            password=os.environ[_ENV[1]],
        ),
        pool_size=2,
    )


def _emit(**event):
    print(encode(event), flush=True)


def _draft(question):
    def step(key, *parents):
        tools = [] if parents else ["read_sheet"]
        return dict(
            key=key,
            goal=question,
            purpose="核对账目",
            expected_output="带原单据引用的数量",
            depends_on=list(parents),
            inputs=list(parents),
            suggested_tools=tools,
            required_tools=tools,
            tool_budget=len(tools),
            data_cutoff=_DAY,
            acceptance_criteria=["按单据核对数量"],
        )

    return dict(
        objective=question,
        understanding="核实箱数",
        assumptions=[],
        uncertainties=[],
        tasks=[step("total", "check", "read"), step("check", "read"), step("read")],
        final_key="total",
        completion_criteria=["按单据核对数量"],
    )


class Sheet(BaseModel):
    pass


class Warehouse:
    """A fake service with no deduplication. Every invocation is independently observable."""

    name = model = "warehouse"

    def __init__(self, lot, record, *, kill=False, barrier=None):
        self.lot, self.record, self.kill, self.barrier = lot, record, kill, barrier
        self.sheet = Item("slip", f"{lot} 有 {_LOTS[lot]} 箱", f"{lot} 原始单据", "v1")

    def plan(self, question):
        route = Route(self)
        routes = RoleProviders(
            executor=route,
            step=route,
            stalled=route,
            global_=route,
            router=route,
            planner=route,
            revision="shipping/1",
            share=lambda *args: True,
        )
        tool = Tool(
            "read_sheet", "读当批单据", Sheet, self.read, cost_micros=3, requires_verify=True
        )
        ctx = PlanningContext(
            objective=question,
            topic=self.lot,
            data_cutoff=_DAY,
            tools=(tool,),
            required_tools=(tool.name,),
        )
        return Plan(
            routes,
            (tool,),
            (),
            limits=_LIMITS,
            planning=Planning(context=ctx, verify=self.verify, require_approval=True),
        )

    async def verify(self, items):
        return all(item in (self.sheet, replace(self.sheet, detail="")) for item in items)

    async def read(self, args):
        self.record("read_sheet", current_ticket())
        return (self.sheet,)

    async def generate(self, request):
        ticket = current_ticket()
        self.record(request.name, ticket)
        data = decode(request.data)
        assert self.lot in request.data
        assert all(other not in request.data for other in _LOTS if other != self.lot)
        if request.name == "runtime_route":
            body = dict(
                route="PLANNED_TASK", reason="需复核", question="", answer="", task=None
            )
        elif request.name == "runtime_plan":
            assert not data.get("repair")
            if self.barrier:
                await self.barrier.wait()
            body = _draft(data["objective"])
        else:
            body = self._execution(request.name, data)
        reply = Reply(encode(body), self.model, 17, 7)
        if self.kill and request.name == "runtime_plan":
            # The parent attests this exact ticket and result after restart.
            _emit(proof=dict(ticket=asdict(ticket), reply=asdict(reply)))
            os.kill(os.getpid(), signal.SIGKILL)
        return reply

    def _execution(self, name, data):
        review = data["review"]
        if not data["items"]:
            assert name == "runtime_candidate" and data["tools"][0]["name"] == "read_sheet"
            return dict(
                action="tools",
                calls=[dict(name="read_sheet", arguments="{}")],
                refs=[],
                answer="",
                question="",
                reason="",
                options=[],
            )
        if review.get("inputs"):
            assert [row["key"] for row in review["inputs"]] == ["read"]
            assert data["items"] == [asdict(replace(self.sheet, detail=""))]
        if review["level"] == "global":
            assert len(review["steps"]) == 2 and data["items"] == [asdict(self.sheet)]
        if name == "runtime_review":
            return decision_action(Verdict(verdict="PASS", basis="同批核对", issues=[]))
        assert name == "runtime_candidate"
        claim = Claim(kind="fact", text=self.sheet.summary, refs=["slip"], covers=[1])
        return candidate_action(Draft(claims=[claim]))


class StopAfterCommit(SQLRunStore):
    """Stop only after the actual InnoDB commit and outside its transaction."""

    def __init__(self, pool, cut):
        super().__init__(pool)
        self.cut = cut

    async def change(self, scope, run_id, edit):
        stop = False

        def observe(row, now):
            nonlocal stop
            before = row["revision"]
            result = edit(row, now)
            if row["revision"] != before and row["checkpoint"] == self.cut:
                # The seventh call is the receiving Step's first candidate.
                stop = self.cut != "model.received" or len(row["calls"]) == 7
            return result

        result = await super().change(scope, run_id, observe)
        if stop:
            os.kill(os.getpid(), signal.SIGKILL)
        return result


async def _worker(phase, partition, proof):
    available = False

    async def lookup(ticket):
        assert phase == 1 and asdict(ticket) == proof["ticket"]
        _emit(found=available)
        if available:
            return Receipt(Ticket(**proof["ticket"]), reply=Reply(**proof["reply"]))
        return None

    def record(action, ticket):
        _emit(action=action, cid=ticket.call_id)

    fake = Warehouse("crate-east", record, kill=phase == 0)
    plan = fake.plan("请核实 crate-east 有多少箱")
    async with _db() as pool, Observability(stream=io.StringIO()) as obs:
        store = StopAfterCommit(pool, _CUTS[phase] if phase else None)
        rt = ReliableRuntime(
            plan.provider,
            plan.tools,
            store=store,
            scope=partition,
            operator="tester",
            revision="v1",
            authorize=lambda: "v1",
            planning=plan.planning,
            lookup=lookup,
            lease_s=1.5,
            obs=obs,
        )
        if phase == 0:
            await rt.submit((), limits=plan.limits, run_id=_RID)
        else:
            status = await rt.get_status(_RID)
            assert status["checkpoint"] == _CUTS[phase - 1]
            raw, now = await store.read(rt._scope, _RID)
            assert raw["format_version"] == "agentx.run/2"
            delay = status["lease_until_us"] - now
            if delay > 0:
                await asyncio.sleep(delay / 1e6 + 0.05)
            if phase == 1:
                assert status["calls"][-1]["role"] == "planner"
                parked = await rt.recover(_RID)
                assert parked["status"] == "waiting_receipt"
                assert parked["budget"]["calls"] == 2 and parked["budget"]["held_micros"]
                assert parked["budget"]["held_tokens"] == _LIMITS.call_tokens
                available = True
            else:
                log = await rt.get_plan(_RID)
                assert len(log["attempts"]) == 2 and log["proposed"]["plan_version"] == 1
                assert log["proposed"]["definition"] == decode(log["attempts"][1]["raw"])
                _emit(version=fingerprint(log["proposed"]), restored=status["checkpoint"])
                if phase == 2:
                    assert (await rt.recover(_RID))["status"] == "waiting_human"
                    (q,) = await rt.pending(_RID)
                    assert decode(q["arguments"]) == log["proposed"]
                    _emit(confirmed=q["fingerprint"])
                    await rt.respond(_RID, q["request_id"], approved=True)
                    raise AssertionError("missed human commit boundary")
                if phase == 3:
                    assert status["humans"][0]["status"] == "answered"
                if phase >= 4:
                    assert status["humans"][0]["status"] == "consumed"
                    assert status["planning"]["digest"] == log["approval"]["digest"]
                    _emit(approved=log["approval"]["digest"], tasks=log["approval"]["tasks"])
                if phase == 4:
                    assert status["budget"]["remaining_calls"] == _LIMITS.max_calls - 2
                    assert not any(t["started_us"] for t in status["tasks"])
                if phase == 5:
                    assert status["calls"][-1]["stage"] == "received"
                    assert status["budget"]["remaining_calls"] == _LIMITS.max_calls - 6

        final = await rt.recover(_RID)
        assert phase == 5 and final["status"] == "completed", "missed fault boundary"
        assert not final["unsettled"] and not final["budget"]["held_tokens"]
        assert final["budget"]["calls"] == 9 and final["budget"]["tools"] == 1
        assert final["budget"]["questions"] == 1
        assert final["budget"]["cost_micros"] == 9 * (17 * 2 + 7 * 4) + 3
        assert (await rt.get_proposal(_RID))["versions"] == {"slip": "v1"}
        log = await rt.get_plan(_RID)
        rows = {r["task_key"]: r for r in log["lineage"]}
        assert rows["check"]["dependencies"][0]["result_ref"] == rows["read"]["result_ref"]
        assert all(d["received"] for r in rows.values() for d in r["dependencies"])
        assert len({r["result_ref"] for r in rows.values()}) == 3
        assert (await rt.recover(_RID)) == final
        _emit(calls=[c["call_id"] for c in final["calls"]])


def test_plan_and_result_receipts_across_five_sigkills():
    partition, proof, events = secrets.token_hex(16), None, []
    for phase, cut in enumerate(_CUTS):
        result = subprocess.run(
            [sys.executable, "-IB", __file__, "--worker"],
            env={k: os.environ[k] for k in _ENV},
            input=encode(
                dict(phase=phase, partition=partition, proof=proof if phase == 1 else None)
            ),
            text=True,
            stdout=subprocess.PIPE,
            timeout=35,
        )
        assert result.returncode == (-signal.SIGKILL if cut else 0)
        events.extend(decode(line) for line in result.stdout.splitlines())
        if phase == 0:
            (proof,) = [row["proof"] for row in events if "proof" in row]
    assert [r["found"] for r in events if "found" in r] == [False, True]
    assert [r["action"] for r in events if "action" in r] == _ACTIONS
    assert [r["cid"] for r in events if "action" in r] == events[-1]["calls"]
    versions = [r["version"] for r in events if "version" in r]
    assert len(versions) == 4 and len(set(versions)) == 1
    (confirmed,) = [r["confirmed"] for r in events if "confirmed" in r]
    approvals = [r for r in events if "approved" in r]
    assert len(approvals) == 2 and approvals[0] == approvals[1]
    assert approvals[0]["approved"] == confirmed


@pytest.mark.asyncio
async def test_two_concurrent_plans_have_disjoint_authority_and_results():
    barrier = asyncio.Barrier(2)
    resources = Resources(max_models=2)
    requests = {}

    def build(ctx):
        def record(action, ticket):
            assert ticket.run_id == ctx.run_id
            requests.setdefault(ctx.run_id, []).append(action)

        return Warehouse(ctx.subject, record, barrier=barrier).plan(ctx.message)

    async with _db() as pool, asyncio.timeout(35):
        app = Sessions(
            Principal("tester", "planning", secrets.token_hex(16)),
            authorize=lambda: "v1",
            revision="v1",
            resources=resources,
            store=SQLSessionStore(pool),
            plan=build,
        )
        sessions = []
        for lot in _LOTS:
            sid = (await app.create()).id
            rid = (
                await app.submit(
                    sid,
                    f"核对 {lot} 数量",
                    key="verify",
                    sequence=1,
                    subject=lot,
                )
            ).id
            sessions.append((sid, rid, lot))
        parked = await asyncio.gather(*(app.drive(sid) for sid, _, _ in sessions))
        assert all(p["status"] == "waiting_human" for p in parked)
        assert all(requests[rid] == _ACTIONS[:2] for _, rid, _ in sessions)
        (sid_a, rid_a, _), (sid_b, rid_b, _) = sessions
        with pytest.raises(KeyError):
            await app.get_plan(sid_a, rid_b)
        (wrong,) = await app.pending(sid_a, rid_a)
        with pytest.raises(ValueError):
            await app.respond(sid_b, rid_b, wrong["request_id"], approved=True)
        for sid, rid, _ in sessions:
            (q,) = await app.pending(sid, rid)
            await app.respond(sid, rid, q["request_id"], approved=True)
        assert await asyncio.gather(*(app.drive(sid) for sid, _, _ in sessions)) == [None, None]
        plans, results = set(), set()
        for sid, rid, lot in sessions:
            status = await app.get_status(sid, rid)
            assert status["status"] == "completed" and not status["unsettled"]
            log = await app.get_plan(sid, rid)
            assert lot in log["proposed"]["definition"]["objective"]
            assert all(other not in encode(log) for other in _LOTS if other != lot)
            plans.add(log["proposed"]["plan_id"])
            results.update(row["result_ref"] for row in log["lineage"])
            proposal = await app.get_proposal(sid, rid)
            assert proposal["draft"]["claims"][0]["text"] == f"{lot} 有 {_LOTS[lot]} 箱"
            assert len(await app.get_reviews(sid, rid)) == 3 and await app.get_history(sid)
            assert requests[rid] == _ACTIONS
        assert len(plans) == 2 and len(results) == 6 and None not in results
        assert not await app.list_active()
        usage = resources.snapshot()
        assert usage["models"]["peak"] == 2
        assert all(not usage[key]["active"] for key in ("runs", "tasks", "models", "tools"))


@pytest.mark.asyncio
async def test_preplanning_run_v1_reopens_without_new_constructor_fields():
    # Build the old d35ad5b row independently of today's Task, seal and submit code.
    partition, rid = secrets.token_hex(16), _RID
    scope = fingerprint([partition, "tester"])
    provider = FakeModel(
        lambda req: dict(
            action="finish",
            calls=[],
            answer="legacy",
            refs=[],
            question="",
            reason="",
            options=[],
        )
    )
    task = dict(
        key="old",
        goal="fixed task",
        scope="default",
        tools=[],
        permissions=["read"],
        depends_on=[],
        require_refs=False,
        initial=[],
        verify=False,
        recall=False,
    )
    limits = asdict(Limits())
    binding = fingerprint(
        [
            scope,
            "v1",
            "grant",
            provider.name,
            provider.model,
            _INSTRUCTIONS,
            action_schema(),
            limits,
            [task],
            [],
        ]
    )

    def old(now):
        return dict(
            format_version="agentx.run/1",
            scope=scope,
            run_id=rid,
            binding=binding,
            adapter=fingerprint(["v1", provider.name, provider.model]),
            limits=limits,
            created_us=now,
            deadline_us=now + 300_000_000,
            reconcile_us=300_000_000,
            status="queued",
            reason="",
            ended_us=0,
            epoch=0,
            lease_until_us=0,
            sequence=2,
            checkpoint="run.created",
            revision=1,
            active=True,
            unsettled=False,
            frozen=False,
            tasks=[
                dict(
                    task_id=1,
                    attempt_id=2,
                    plan=task,
                    status="queued",
                    reason="",
                    started_us=0,
                    ended_us=0,
                    iteration=0,
                    recovery="",
                    work=None,
                    visible={},
                    current=None,
                    question=None,
                    proposals=[],
                    answer="",
                    refs=[],
                    result_call=None,
                )
            ],
            calls=[],
            humans=[],
        )

    async with _db() as pool:
        store = SQLRunStore(pool)
        await store.create(scope, rid, old)
        rt = ReliableRuntime(
            provider,
            (),
            store=store,
            scope=partition,
            operator="tester",
            revision="v1",
            authorize=lambda: "grant",
        )
        assert (await rt.recover(rid))["status"] == "completed"
        assert (await rt.get_result(rid))[0]["answer"] == "legacy"
        raw, _ = await store.read(scope, rid)
        assert raw["format_version"] == "agentx.run/1" and raw["binding"] == binding
        assert not {"planning", "routes", "retired"} & raw.keys()
        assert "receives" not in raw["tasks"][0]["plan"]
        assert "input_results" not in raw["tasks"][0]["work"]


if __name__ == "__main__":
    if (
        not __debug__
        or sys.argv[1:] != ["--worker"]
        or not all(os.environ.get(k) for k in _ENV)
    ):
        raise SystemExit("requires the isolated MySQL test worker")
    asyncio.run(_worker(**decode(sys.stdin.readline())))
