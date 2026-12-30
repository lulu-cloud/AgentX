"""Kill two concurrent reviews twice. Requires the isolated MySQL test fixture.

The parent records every synthetic dispatch on a separate pipe. The workers have
no access to that history, no deduplication cache and no way to replay a reply.
"""

import argparse
import asyncio
import io
import os
import secrets
import signal
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from agentx.llm import Reply, decode, encode
from agentx.observability import Observability
from agentx.persistence import DatabaseSettings, open_database
from agentx.runtime import Item, Limits, Resources, Task, Tool, current_ticket
from agentx.runtime.critic import (
    Claim,
    Draft,
    Issue,
    ReviewPolicy,
    Verdict,
    candidate_action,
    decision_action,
)
from agentx.session_sql import SQLSessionStore
from agentx.sessions import Plan, Principal, Sessions

ENV = ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")
LOTS = {1201: "parcel-east", 1202: "parcel-west"}
UNITS = {"parcel-east": (30, 24), "parcel-west": (11, 11)}
CUTS = (("model.received", 4), ("tool.received", 6), None)
REVIEW_FIELDS = ("version", "candidate_call", "critic_call", "disposition", "target")


def _emit(**event):
    print(encode(event), flush=True)


class Sheet(BaseModel):
    lot: str
    kind: Literal["dispatch", "signed"]


class Warehouse:
    name = model = "fixture"

    def __init__(self, ctx):
        self.lot, self.rid = ctx.subject, ctx.run_id
        self.sent, self.signed = UNITS[self.lot]
        # Identical local references and versions in both sessions, different content.
        self.sheets = {
            "dispatch": Item("dispatch", f"{self.lot} 发货 {self.sent} 箱"),
            "signed": Item("signed", f"{self.lot} 签收 {self.signed} 箱"),
        }

    def record(self, action):
        ticket = current_ticket()
        _emit(action=action, rid=ticket.run_id, cid=ticket.call_id, lot=self.lot)
        assert ticket.run_id == self.rid

    async def read(self, sheet):
        self.record(sheet.kind)
        assert sheet.lot == self.lot
        return (self.sheets[sheet.kind],)

    def lookup(self, kind):
        args = encode(dict(lot=self.lot, kind=kind))
        return dict(
            action="tools",
            calls=[dict(name="sheet", arguments=args)],
            answer="",
            refs=[],
            question="",
            options=[],
            reason="",
        )

    async def generate(self, request):
        self.record(request.name)
        data = decode(request.data)
        review = data["review"]
        assert review["level"] == "step" and self.lot in request.data
        assert all(other not in request.data for other in UNITS if other != self.lot)
        refs = [row["ref"] for row in data["items"]]
        assert [Item(**i) for i in data["items"]] == list(self.sheets.values())[: len(refs)]
        if request.name == "runtime_review":
            assert review["candidate"]["claims"][0]["refs"] == refs
            if len(refs) == 1:
                issue = Issue(
                    code="MISSING",
                    criterion=1,
                    claim=1,
                    refs=refs,
                    reason=f"{self.lot} 的发货单不能证明对方实际签收的数量。",
                    suggestion=f"读取 {self.lot} 的签收单，核实签收箱数并比较。",
                )
                verdict = Verdict(
                    verdict="NEED_MORE_EVIDENCE", basis="目前只有发货单。", issues=[issue]
                )
            else:
                assert len(refs) == 2
                verdict = Verdict(verdict="PASS", basis="已核对同一批次的两张单据。", issues=[])
            return Reply(encode(decision_action(verdict)), self.model, 23, 11)
        assert request.name == "runtime_candidate"
        if not refs:
            action = self.lookup("dispatch")
        elif len(refs) == 1 and review["feedback"]:
            [feedback] = review["feedback"]
            assert review["instruction"] == "NEED_MORE_EVIDENCE"
            assert feedback["refs"] == refs and "签收单" in feedback["suggestion"]
            action = self.lookup("signed")
        else:
            text = f"{self.lot} 发出 {self.sent} 箱。"
            if len(refs) == 2:
                text += f"签收 {self.signed} 箱，相差 {self.sent - self.signed} 箱。"
            claim = Claim(kind="fact", text=text, refs=refs, covers=[1], reads=["sheet"])
            action = candidate_action(Draft(claims=[claim]))
        return Reply(encode(action), self.model, 13, 5)


def _plan(ctx):
    provider = Warehouse(ctx)
    task = Task(
        "parcel",
        "核对批次明细",
        ("sheet",),
        scope=ctx.subject,
        require_refs=True,
        review=ReviewPolicy(
            objective=ctx.message,
            criteria=("比较同批次发货与签收箱数",),
            required_tools=("sheet",),
        ),
    )
    limits = Limits(
        max_calls=6,
        max_iterations=6,
        max_tools=2,
        input_micros=2,
        output_micros=4,
        max_cost_micros=200_000,
    )
    tool = Tool("sheet", "查询合成物流单据", Sheet, provider.read, cost_micros=7)
    return Plan(provider, (tool,), (task,), limits=limits)


class Pause:
    """Keep the model or tool permit but release the DB connection before waiting."""

    def __init__(self, store, gate):
        self.store, self.gate = store, gate

    def __getattr__(self, name):
        return getattr(self.store, name)

    async def change(self, scope, rid, edit):
        digest = None

        def observe(row, now):
            nonlocal digest
            previous = row["checkpoint"]
            result = edit(row, now)
            if (
                previous != row["checkpoint"]
                and (row["checkpoint"], len(row["calls"])) == self.gate.cut
            ):
                digest = row["calls"][-1]["result_digest"]
            return result

        result = await self.store.change(scope, rid, observe)
        if digest:
            _emit(rid=rid, committed=self.gate.cut[0], digest=digest)
            if await self.gate.barrier.wait() == 0:
                counters = self.gate.resources.snapshot()
                _emit(active={k: counters[k]["active"] for k in ("runs", "models", "tools")})
                os.kill(os.getpid(), signal.SIGKILL)
            await asyncio.Event().wait()
        return result


class Interrupted(SQLSessionStore):
    def __init__(self, pool, cut, resources):
        super().__init__(pool)
        self.barrier, self.cut = asyncio.Barrier(len(LOTS)), cut
        self.resources = resources
        self.runs = Pause(self.runs, self)

    def for_start(self, scope, sid, edit):
        return Pause(super().for_start(scope, sid, edit), self)


async def _worker(phase, partition):
    db = DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ[ENV[0]]),
        database="agentx",
        username="ax_app",
        password=os.environ[ENV[1]],
    )
    resources = Resources(max_models=2, max_tools=2)
    principal = Principal("tester", "review-recovery", partition)
    async with (
        open_database(db, pool_size=2) as pool,
        Observability(stream=io.StringIO()) as obs,
    ):
        store = (
            Interrupted(pool, CUTS[phase], resources) if CUTS[phase] else SQLSessionStore(pool)
        )
        app = Sessions(
            principal,
            authorize=lambda: "v1",
            revision="v1",
            resources=resources,
            store=store,
            plan=_plan,
            obs=obs,
            lease_s=1.5,
        )
        delay = 0
        for sid, lot in LOTS.items():
            if phase == 0:
                await app.create(session_id=sid)
                await app.submit(
                    sid, f"核对 {lot} 收发差额", key="check", sequence=1, subject=lot
                )
            else:
                [run] = await app.list_runs(sid)
                status = await app.get_status(sid, run.id)
                last = status["calls"][-1]
                assert (status["checkpoint"], len(status["calls"])) == CUTS[phase - 1]
                assert last["stage"] == "received" and last["metered"] and not last["error"]
                _emit(
                    rid=run.id,
                    restored=status["checkpoint"],
                    digest=last["result_digest"],
                    cost=status["budget"]["cost_micros"],
                )
                _, now = await store.read(principal.scope, sid)
                delay = max(delay, status["lease_until_us"] - now)
        assert set(await app.list_active()) == LOTS.keys()
        if delay:
            await asyncio.sleep(delay / 1e6 + 0.05)

        async def drive(sid):
            assert await app.drive(sid) is None and phase == 2, "missed recovery barrier"

        await asyncio.gather(*(drive(sid) for sid in LOTS))
        assert not await app.list_active()
        for sid, lot in LOTS.items():
            assert await app.drive(sid) is None
            [exchange] = await app.get_history(sid)
            [candidate] = exchange.candidates
            rid = exchange.run.id
            status = await app.get_status(sid, rid)
            reviews = await app.get_reviews(sid, rid)
            assert status["status"] == "completed" and not status["unsettled"]
            assert candidate["refs"] == ["dispatch", "signed"]
            first, last = reviews
            assert not first["hard"] and not last["hard"]
            assert decode(candidate["answer"]) == last["draft"]
            expected = UNITS[lot][0] - UNITS[lot][1]
            assert lot in candidate["answer"] and f"相差 {expected} 箱" in candidate["answer"]
            assert [c["review_target"] for c in status["calls"] if c.get("review_target")] == [
                first["target"],
                last["target"],
            ]
            assert all(c["metered"] and c["stage"] == "applied" for c in status["calls"])
            _emit(
                sid=sid,
                rid=rid,
                lot=lot,
                budget=status["budget"],
                calls=[c["call_id"] for c in status["calls"]],
                reviews=[{k: r[k] for k in REVIEW_FIELDS} for r in reviews],
            )
        _emit(resources=resources.snapshot())


def experiment():
    partition = secrets.token_hex(16)
    hosts, events = [], []
    for phase, cut in enumerate(CUTS):
        result = subprocess.run(
            [sys.executable, "-IB", __file__, "--worker"],
            env={k: os.environ[k] for k in ENV},
            input=encode(dict(phase=phase, partition=partition)),
            text=True,
            stdout=subprocess.PIPE,
            timeout=35,
        )
        assert result.returncode == (-signal.SIGKILL if cut else 0)
        hosts.append(result.returncode)
        events.extend(decode(line) for line in result.stdout.splitlines())
    finals = [e for e in events if "budget" in e]
    assert len(finals) == len({e["rid"] for e in finals}) == len(LOTS)
    assert {e["rid"] for e in finals} == {e["rid"] for e in events if "action" in e}
    for final in finals:
        run = [e for e in events if e.get("rid") == final["rid"]]
        assert [e["cid"] for e in run if "action" in e] == final["calls"]
        assert all(e["lot"] == final["lot"] for e in run if "action" in e)
        assert [e["digest"] for e in run if "committed" in e] == [
            e["digest"] for e in run if "restored" in e
        ]
        assert [r["disposition"] for r in final["reviews"]] == ["NEED_MORE_EVIDENCE", "PASS"]
        # Four executor turns, two reviews and two read fees, in synthetic micro-CNY.
        assert (
            final["budget"]["cost_micros"]
            == 4 * (13 * 2 + 5 * 4) + 2 * (23 * 2 + 11 * 4) + 2 * 7
        )
    return dict(schema="agentx.critic-recovery/1", simulated=True, hosts=hosts, events=events)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    os.umask(0o077)
    if sys.argv[1:] == ["--worker"]:
        return asyncio.run(_worker(**decode(sys.stdin.readline())))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not all(os.environ.get(k) for k in ENV):
        parser.error("requires isolated test fixture")
    with args.output.open("x", encoding="utf-8") as archive:
        archive.write(encode(experiment()) + "\n")


if __name__ == "__main__":
    main()
