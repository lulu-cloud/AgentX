"""Kill a five-session worker and recover from MySQL in another interpreter.

Only the parent owns the synthetic HTTP service. A lookup never executes a request.
The test fixture must have supplied the isolated schema and its application account.
"""

import argparse
import asyncio
import io
import json
import os
import runpy
import secrets
import signal
import sys
import threading
from pathlib import Path
from time import time_ns
from typing import Literal

import httpx
from pydantic import BaseModel

from agentx.llm import decode, encode, fingerprint
from agentx.observability import Observability
from agentx.persistence import DatabaseSettings, open_database
from agentx.runtime import Limits, Policy, Resources, Task, Tool
from agentx.runtime_sql import SQLRunStore
from agentx.session_sql import SQLSessionStore
from agentx.sessions import Plan, Principal, Sessions

SCRIPT = Path(__file__).resolve()
LAB = runpy.run_path(str(SCRIPT.parents[1] / "runtime_lab/lab_service.py"))
IDS = dict(running=1101, approval=1102, received=1103, unknown=1104, completed=1105)
CUTS = {
    IDS["running"]: "task.started",
    IDS["received"]: "tool.received",
    IDS["unknown"]: "model.sent",
}
ENV = ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")


class Journal(LAB["Journal"]):
    """Hold one charged response before delivery. Reveal it on the second lookup."""

    def __init__(self):
        super().__init__()
        self.visible = False
        self.held = threading.Event()
        self.subjects = {}

    def accept(self, data):
        result = super().accept(data)
        if data["lookup"]:
            self.visible = True
        elif data["ticket"]["kind"] == "model":
            subject = decode(data["input"]["goal"].splitlines()[-1])["subject"]
            rid = data["ticket"]["run_id"]
            assert self.subjects.setdefault(str(rid), subject) == subject
            if subject == "unknown":
                self.held.set()
                assert self.release.wait(timeout=45)
        return result


class Batch(BaseModel):
    lot: Literal["A07"]


def _plan(provider, ctx):
    assert ctx.session_id == IDS[ctx.subject] and ctx.sequence == 1
    tools = ()
    if ctx.subject in {"received", "approval"}:
        policy = Policy.REQUIRE_APPROVAL if ctx.subject == "approval" else Policy.ALLOW
        tool = Tool(
            "read_sheet",
            "读取合成盘点表",
            Batch,
            provider.read,
            policy=policy,
            authorize=lambda: "sheet-v1",
        )
        tools = (tool,)
    task = Task("check", "核查合成批次", tuple(t.name for t in tools), require_refs=bool(tools))
    limits = Limits(
        max_calls=2,
        max_tools=1,
        max_iterations=2,
        input_bytes=9000,
        call_tokens=10000,
        tokens=20000,
        output_tokens=1000,
        input_micros=2,
        output_micros=4,
        max_cost_micros=44000,
    )
    return Plan(provider, tools, (task,), limits=limits, lookup=provider.lookup)


class Gate:
    """Pause the driving coroutine after COMMIT, outside the connection pool."""

    def __init__(self, store, sid, ready):
        self.store, self.sid, self.ready = store, sid, ready

    def __getattr__(self, name):
        return getattr(self.store, name)

    async def change(self, scope, rid, edit):
        reached = False

        def watch(row, now):
            nonlocal reached
            previous = row["checkpoint"]
            result = edit(row, now)
            reached = previous != row["checkpoint"] == CUTS[self.sid]
            return result

        result = await self.store.change(scope, rid, watch)
        if reached:
            self.ready.set()
            if self.sid != IDS["unknown"]:  # Let the real HTTP request reach the stub.
                await asyncio.Event().wait()
        return result


class StartStore(SQLSessionStore):
    def __init__(self, factory):
        super().__init__(factory)
        self.ready = {sid: asyncio.Event() for sid in IDS.values()}

    def for_start(self, scope, sid, edit):
        store = super().for_start(scope, sid, edit)
        return Gate(store, sid, self.ready[sid]) if sid in CUTS else store


class ObservedRuns(SQLRunStore):
    """Capture the same verified database row that supplied get_status."""

    async def read(self, scope, run_id):
        self.last = await super().read(scope, run_id)
        return self.last


async def _rows(app, store, scope):
    rows = {}
    for name, sid in IDS.items():
        queue, _ = await store.read(scope, sid)
        [message] = queue["messages"]
        assert message["subject"] == name
        rid = message["run_id"]
        info = await app.get_status(sid, rid)
        state, now = store.runs.last
        assert (
            info["run_id"] == state["run_id"] == rid
            and info["checkpoint"] == state["checkpoint"]
        )
        rows[name] = dict(
            session_id=sid,
            session_digest=fingerprint(queue),
            session_active=queue["active"],
            run_digest=fingerprint(state),
            observed_us=now,
            status=info,
        )
    return rows


async def _start(app, store, scope, resources):
    async def drive(sid):
        await app.drive(sid)
        assert sid not in CUTS, "worker crossed its stop"
        store.ready[sid].set()

    async with asyncio.TaskGroup() as group:
        for name, sid in IDS.items():
            await app.create(session_id=sid)
            await app.submit(sid, "核对本批次", key="first", sequence=1, subject=name)
        for sid in IDS.values():
            group.create_task(drive(sid))
        await asyncio.gather(*(gate.wait() for gate in store.ready.values()))
        rows = await _rows(app, store, scope)
        for sid, point in CUTS.items():
            assert (
                next(r for r in rows.values() if r["session_id"] == sid)["status"]["checkpoint"]
                == point
            )
        assert rows["approval"]["status"]["status"] == "waiting_human"
        assert not rows["completed"]["session_active"]
        assert rows["completed"]["status"]["status"] == "completed"
        print(encode(dict(before=rows, resources_before=resources.snapshot())), flush=True)
        await asyncio.Event().wait()


async def _recover(app, store, scope, resources):
    restored = await _rows(app, store, scope)
    active = await app.list_active()
    assert set(active) == set(IDS.values()) - {IDS["completed"]}
    # A killed worker cannot release its leases. Use the database clock.
    delay = max(r["status"]["lease_until_us"] - r["observed_us"] for r in restored.values())
    if delay > 0:
        await asyncio.sleep(delay / 1e6 + 0.05)
    for sid in active:
        await app.drive(sid)
    parked = await _rows(app, store, scope)
    unknown = parked["unknown"]["status"]
    assert unknown["status"] == "waiting_receipt" and unknown["calls"][0]["stage"] == "unknown"
    assert unknown["budget"]["held_tokens"] == 10000 and unknown["budget"]["held_micros"] > 0
    assert set(await app.list_active()) == {IDS["approval"], IDS["unknown"]}

    sid = IDS["approval"]
    rid = parked["approval"]["status"]["run_id"]
    [q] = await app.pending(sid, rid)
    assert q["kind"] == "approval" and decode(q["arguments"]) == {"lot": "A07"}
    key = q["request_id"]
    assert restored["approval"]["status"]["humans"][0]["request_id"] == key
    try:
        await app.respond(IDS["unknown"], rid, key, approved=True)
    except KeyError as error:
        if error.args != ("no such request",):
            raise
    else:
        raise AssertionError("wrong session accepted approval")
    try:
        await app.respond(IDS["unknown"], unknown["run_id"], key, approved=True)
    except ValueError as error:
        if str(error) != "not pending":
            raise
    else:
        raise AssertionError("another run accepted this request id")
    await app.respond(sid, rid, key, approved=True)
    try:
        await app.respond(sid, rid, key, approved=True)
    except ValueError as error:
        if str(error) != "not pending":
            raise
    else:
        raise AssertionError("approval replay accepted")
    await app.drive(sid)
    await app.drive(IDS["unknown"])
    assert not await app.list_active()
    # Running drive again, including the already completed session, performs no work.
    answers = {}
    for name, sid in IDS.items():
        assert await app.drive(sid) is None
        [entry] = await app.get_history(sid)
        [candidate] = entry.candidates
        assert entry.subject == name and entry.run.id == restored[name]["status"]["run_id"]
        assert candidate["refs"] == (["sheet.A07"] if name in {"received", "approval"} else [])
        answers[name] = candidate
    final = await _rows(app, store, scope)
    return dict(
        restored=restored,
        discovered=active,
        parked=parked,
        final=final,
        approval=dict(
            session_id=IDS["approval"],
            run_id=rid,
            request_id=key,
            wrong_session_rejected=True,
            wrong_run_rejected=True,
            duplicate_rejected=True,
        ),
        answers=answers,
        resources_after=resources.snapshot(),
    )


async def _worker(config):
    db = DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ[ENV[0]]),
        database="agentx",
        username="ax_app",
        password=os.environ[ENV[1]],
    )
    principal = Principal("tester", "restart", config["partition"])
    resources = Resources()
    async with (
        open_database(db, pool_size=2) as pool,
        Observability(stream=io.StringIO()) as obs,
        httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{int(config['port'])}", trust_env=False, timeout=50
        ) as client,
    ):
        store = SQLSessionStore(pool) if config["recover"] else StartStore(pool)
        store.runs = ObservedRuns(pool)
        provider = LAB["Provider"](client, lambda _: None)
        app = Sessions(
            principal,
            authorize=lambda: "v1",
            revision="test-v1",
            store=store,
            resources=resources,
            plan=lambda ctx: _plan(provider, ctx),
            obs=obs,
            lease_s=1.2,
        )
        if not config["recover"]:
            await _start(app, store, principal.scope, resources)
        result = await _recover(app, store, principal.scope, resources)
    print(encode(result), flush=True)


async def _process(report, journal, config, *, recover):
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-IB",
        str(SCRIPT),
        "--worker",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        limit=512 * 1024,
        env={k: os.environ[k] for k in ENV},
    )
    host = dict(pid=child.pid, recover=recover, started_us=time_ns() // 1000)
    report["hosts"].append(host)
    try:
        child.stdin.write((encode(dict(config, recover=recover)) + "\n").encode())
        await child.stdin.drain()
        child.stdin.close()
        line = await asyncio.wait_for(child.stdout.readline(), 60)
        if not line:
            raise RuntimeError("worker exited before its checkpoint report")
        report.update(decode(line.decode()))
        if not recover:
            assert await asyncio.to_thread(journal.held.wait, 10)
            report["service_before"] = len(journal.events)
            child.kill()
        code = await asyncio.wait_for(child.wait(), 10)
        assert code == (0 if recover else -signal.SIGKILL)
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
        host["exit"] = child.returncode
        host["exited_us"] = time_ns() // 1000
        journal.release.set()


def _verify(report):
    events = report["service"]
    executed = [e for e in events if e["event"] == "execute"]
    lookup = [e for e in events if e["event"] == "lookup"]
    assert [e["found"] for e in lookup] == [False, True]
    assert (
        len(executed)
        == len({(e["ticket"]["run_id"], e["ticket"]["call_id"]) for e in executed})
        == 9
    )
    assert report["hosts"][0]["pid"] != report["hosts"][1]["pid"]
    assert report["resources_before"]["runs"]["active"] == 3
    for gate in ("runs", "tasks", "models", "tools"):
        assert report["resources_after"][gate]["active"] == 0
    charged = {}
    for name, row in report["final"].items():
        before = report["before"][name]
        restored = report["restored"][name]
        state = row["status"]
        rid = state["run_id"]
        assert before["session_digest"] == restored["session_digest"]
        # Renewals can change the lease and row digest between sampling and SIGKILL.
        for field in ("checkpoint", "status", "calls", "humans", "budget"):
            assert restored["status"][field] == before["status"][field]
        for phase in ("before", "restored", "parked", "final"):
            assert report[phase][name]["session_id"] == IDS[name]
            current = report[phase][name]["status"]
            assert current["run_id"] == rid and current["deadline_us"] == state["deadline_us"]
        assert report["subjects"][str(rid)] == name
        assert state["status"] == "completed" and not row["session_active"]
        assert not state["unsettled"] and not state["active"]
        prior = [e for e in events[: report["service_before"]] if e["ticket"]["run_id"] == rid]
        assert all(e["event"] == "execute" for e in prior)
        assert [e["ticket"]["call_id"] for e in prior] == [
            c["call_id"] for c in before["status"]["calls"]
        ]
        calls = [e for e in executed if e["ticket"]["run_id"] == rid]
        assert [e["ticket"]["call_id"] for e in calls] == [c["call_id"] for c in state["calls"]]
        assert all(c["stage"] == "applied" for c in state["calls"])
        budget = state["budget"]
        assert not budget["held_tokens"] and not budget["held_micros"]
        tools = int(name in {"received", "approval"})
        assert (budget["calls"], budget["tools"]) == (1 + tools, tools)
        charged[name] = sum(e["micros"] for e in calls)
        assert charged[name] == budget["cost_micros"] == (1 + tools) * LAB["PRICE"]
        if name == "unknown":
            assert all(e["ticket"] == calls[0]["ticket"] for e in lookup)
        if name == "completed":
            assert before["run_digest"] == row["run_digest"]
            assert before["session_digest"] == row["session_digest"]
        if name == "approval":
            [approval] = state["humans"]
            assert (
                approval["status"] == "consumed"
                and approval["call_id"] == calls[1]["ticket"]["call_id"]
            )
        else:
            assert not state["humans"]
    report["simulated_micros"] = charged
    report["verified"] = True


async def experiment(report):
    journal = Journal()
    report.update(hosts=[], service=journal.events, subjects=journal.subjects)
    with LAB["endpoint"](journal) as port:
        config = dict(port=port, partition=secrets.token_hex(16))
        await _process(report, journal, config, recover=False)
        await _process(report, journal, config, recover=True)
    _verify(report)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    os.umask(0o077)
    if sys.argv[1:] == ["--worker"]:
        return asyncio.run(_worker(decode(sys.stdin.readline())))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not all(os.environ.get(k) for k in ENV):
        parser.error("requires isolated test fixture")
    report = dict(schema="agentx.restart/1", simulated=True, verified=False)
    with args.output.open("x", encoding="utf-8") as file:
        try:
            asyncio.run(experiment(report))
        finally:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
    old, new = report["hosts"]
    print(f"SIGKILL 终止 {old['pid']}，新进程 {new['pid']} 按 MySQL 记录恢复。")
    for name, sid in IDS.items():
        row = report["before"][name]["status"]
        middle = report["parked"][name]["status"]["status"]
        final = report["final"][name]["status"]["status"]
        print(
            f"会话 {sid} · {row['run_id']}  {row['status']}/{row['checkpoint']} → "
            f"{middle} → {final}  模拟扣费 {report['simulated_micros'][name]} 微元"
        )
    print("审批只消费一次。结果未知的一笔经两次查询核回，未重复执行。")


if __name__ == "__main__":
    main()
