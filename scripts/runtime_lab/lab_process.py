"""Observe independent hosts from the parent. Never emulate a kill with an exception."""

import asyncio
import os
import secrets
import signal
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from lab_service import PRICE
from lab_worker import assemble

from agentx.llm import decode, encode, fingerprint
from agentx.runtime_sql import SQLRunStore


class Inspector(SQLRunStore):
    async def read(self, scope, run_id):
        record, now = await super().read(scope, run_id)
        # super.read has already verified the digest and the two indexed flags.
        self.observed = dict(
            scope=scope,
            run_id=run_id,
            active=record["active"],
            unsettled=record["unsettled"],
            digest=fingerprint(record),
            payload_bytes=len(encode(record).encode()),
            observed_us=now,
        )
        self.row = record
        return record, now


class Child:
    def __init__(self, process, record):
        self.process = process
        self.record = record

    async def send(self, **message):
        self.process.stdin.write((encode(message) + "\n").encode())
        await self.process.stdin.drain()

    async def message(self):
        line = await asyncio.wait_for(self.process.stdout.readline(), 40)
        if not line:
            raise RuntimeError("worker exited without reaching its boundary")
        data = decode(line.decode())
        self.record.update(data)
        return data

    async def finish(self):
        response = await self.message()
        assert "done" in response
        assert await asyncio.wait_for(self.process.wait(), 15) == 0
        return response["done"]


class Experiment:
    def __init__(self, sessions, obs, journal, port, case, variant, interactive):
        self.run_id = secrets.randbits(63) or 1
        self.journal = journal
        self.port = port
        self.interactive = interactive
        self.data = dict(
            case=case,
            variant=variant,
            experiment=f"{case}-{secrets.token_hex(12)}",
            run_id=self.run_id,
            hosts=[],
            samples=[],
            http=journal.events,
        )
        self.store = Inspector(sessions)
        self.rt = assemble(self.store, self.data, None, obs)

    @asynccontextmanager
    async def child(self, **mode):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-IB",
            str(Path(__file__).parent),
            "--worker",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env={k: os.environ[k] for k in ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")},
        )
        record = dict(pid=process.pid, mode=mode)
        self.data["hosts"].append(record)
        proxy = Child(process, record)
        try:
            await proxy.send(
                case=self.data["case"],
                variant=self.data["variant"],
                experiment=self.data["experiment"],
                run_id=self.run_id,
                port=self.port,
                **mode,
            )
            yield proxy
        finally:
            process.stdin.close()
            if process.returncode is None:
                process.kill()
                await process.wait()
            record["exit"] = process.returncode

    async def answer(self, child):
        q = (await child.message())["question"]
        assert q["kind"] == "approval" and decode(q["arguments"]) == {"lot": "A07"}
        print(f"新进程待办 {q['request_id']}  {q['question']}  {q['tool']} {q['arguments']}")
        approved = self.data["variant"] != "decline"
        if self.interactive:
            approved = (
                await asyncio.to_thread(input, "仅批准这一次读取？[y/N] ")
            ).lower() == "y"
        self.data["approved"] = approved
        print("选择批准" if approved else "选择拒绝")
        await child.send(approved=approved)

    async def run(self, **mode):
        async with self.child(**mode) as child:
            if mode.get("answer"):
                await self.answer(child)
            return await child.finish()

    def executions(self, run_id):
        return [
            event
            for event in self.journal.events
            if event["event"] == "execute" and event["ticket"]["run_id"] == run_id
        ]

    async def sample(self, phase):
        state = await self.rt.get_status(self.run_id)
        row = self.store.observed
        if self.data["case"] == "F06":
            row["payload"] = self.store.row
        assert row["run_id"] == self.run_id
        actual = self.executions(self.run_id)
        sample = dict(
            phase=phase,
            row=row,
            state=state,
            executed=[e["ticket"]["call_id"] for e in actual],
            charged_micros=sum(e["micros"] for e in actual),
        )
        self.data["samples"].append(sample)
        budget = state["budget"]
        calls = ", ".join(
            f"{call['call_id']} {call['name']}/{call['stage']}" for call in state["calls"]
        )
        print(
            f"{phase}  {state['status']} / {state['checkpoint']}  "
            f"模型 {budget['calls']}，工具 {budget['tools']}，"
            f"已用 {budget['input_tokens'] + budget['output_tokens']} token / "
            f"{budget['cost_micros']} 微元，预留 {budget['held_tokens']} token / "
            f"{budget['held_micros']} 微元。外部已执行 {sample['executed']}，"
            f"模拟扣费 {sample['charged_micros']} 微元。"
        )
        if calls:
            print(f"  数据库调用记录  {calls}")
        return state

    async def expire_lease(self):
        sample = self.data["samples"][-1]
        delta = sample["state"]["lease_until_us"] - sample["row"]["observed_us"]
        if delta > 0:
            await asyncio.sleep(delta / 1e6 + 0.05)

    async def kill(self, child):
        before = await self.sample("中断前")
        child.process.kill()
        assert await asyncio.wait_for(child.process.wait(), 10) == -signal.SIGKILL
        print(f"SIGKILL 已终止进程 {child.process.pid}")
        after = await self.sample("进程退出后")
        assert before["checkpoint"] == after["checkpoint"]
        assert before["budget"] == after["budget"]
        return after

    async def crash(self, stop, **mode):
        async with self.child(stop=stop, **mode) as child:
            if mode.get("answer"):
                await self.answer(child)
            assert (await child.message())["stopped"] == stop
            state = await self.kill(child)
        await self.expire_lease()
        return state

    async def verify(self, status="completed", models=2, tools=1):
        state = await self.sample("最终")
        assert state["status"] == status
        assert not state["active"] and not state["frozen"]
        before = self.data["samples"][0]["state"]
        assert state["created_us"] == before["created_us"]
        assert state["deadline_us"] == before["deadline_us"]
        budget = state["budget"]
        assert (budget["calls"], budget["tools"]) == (models, tools)
        assert (budget["input_tokens"], budget["output_tokens"]) == (100 * models, 20 * models)
        assert not budget["held_tokens"] and not budget["held_micros"]
        actual = self.executions(self.run_id)
        assert sum(e["micros"] for e in actual) == budget["cost_micros"] == PRICE * models
        ids = {e["ticket"]["call_id"] for e in actual}
        operations = {e["ticket"]["operation"] for e in actual}
        assert len(actual) == len(ids) == len(operations) == models + tools
        # Independently match all sent request identities to the service journal.
        calls = {c["call_id"]: c for c in state["calls"] if c["sent_us"]}
        assert ids == set(calls)
        for event in actual:
            ticket = event["ticket"]
            call = calls[ticket["call_id"]]
            assert all(call[k] == v for k, v in ticket.items() if k != "run_id")
        if status == "completed":
            answers = [
                host["done"]["result"][0]
                for host in self.data["hosts"]
                if host.get("done", {}).get("result")
            ]
            assert answers and all(a["refs"] == ["sheet.A07"] and a["answer"] for a in answers)
            print(f"候选  {answers[0]['answer']}  引用 sheet.A07")
        return state
