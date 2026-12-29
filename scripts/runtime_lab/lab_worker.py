"""One short-lived host process. All fault injection is outside the product."""

import asyncio
import io
import os
import sys
from dataclasses import asdict
from typing import Literal

import httpx
from lab_service import Provider
from pydantic import BaseModel

from agentx.config import Settings
from agentx.llm import decode, encode
from agentx.observability import Observability
from agentx.persistence import DatabaseSettings, open_database
from agentx.runtime import Busy, Limits, Policy, ReliableRuntime, Task, Tool
from agentx.runtime.store import StoreError
from agentx.runtime_sql import SQLRunStore

LEASE = 1.0
TTL = 1.0
GOAL = "请核对合成盘点批次 A07 和台账，保留限制条件。"


class Batch(BaseModel):
    lot: Literal["A07"]


class BrokenExporter:
    async def export(self, spans):
        raise RuntimeError("synthetic private exporter error")

    async def shutdown(self):
        pass


def db():
    return DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ["AGENTX_TEST_PORT"]),
        database="agentx",
        username="ax_app",
        password=os.environ["AGENTX_TEST_APP_KEY"],
    )


def exchange(**message):
    """Barrier outside transactions. A worker never self-reports that it was killed."""
    print(encode(message), flush=True)
    return decode(sys.stdin.readline())


class Probes(SQLRunStore):
    def __init__(self, sessions, config):
        super().__init__(sessions)
        self.dialect = sessions.kw["bind"].sync_engine.dialect
        self.target = config.get("stop")
        self.rollback = config["variant"] == "rollback"
        self.race = config["case"] == "F13"
        self.barrier = asyncio.Barrier(2)
        self.contenders = 0
        self.injected = False

    def pause(self, position):
        if self.target == position:
            self.target = None
            exchange(stopped=position)

    async def create(self, scope, run_id, build):
        await super().create(scope, run_id, build)
        self.pause("run.created")

    def lose_ack(self):
        # One pool connection in this worker. In the main case hide a real
        # COMMIT. In the control substitute ROLLBACK at the same point.
        real_commit = self.dialect.do_commit

        def once(connection):
            self.dialect.do_commit = real_commit
            if self.rollback:
                self.dialect.do_rollback(connection)
            else:
                real_commit(connection)
            self.injected = True
            raise ConnectionResetError("injected loss of commit acknowledgement")

        self.dialect.do_commit = once

    async def change(self, scope, run_id, edit):
        if self.race and edit.__name__ == "reserve":
            # Hold both attempts immediately before their independent SQL transactions.
            self.contenders += 1
            async with asyncio.timeout(10):
                await self.barrier.wait()
        checkpoint = None

        def observe(state, now):
            nonlocal checkpoint
            previous = state["checkpoint"]
            result = edit(state, now)
            if previous != state["checkpoint"]:
                checkpoint = state["checkpoint"]
                if checkpoint == "model.received" and self.target == "commit.unknown":
                    self.lose_ack()
            return result

        result = await super().change(scope, run_id, observe)
        if checkpoint is not None:
            self.pause(checkpoint)
        return result


def assemble(store, opts, client, obs):
    provider = Provider(client, getattr(store, "pause", lambda _: None))
    policy = Policy.REQUIRE_APPROVAL if opts["case"] in {"F07", "F08"} else Policy.ALLOW
    tool = Tool(
        "read_sheet",
        "读取单批盘点表",
        Batch,
        provider.read,
        policy=policy,
        authorize=lambda: opts.get("sheet", "v1"),
    )
    return ReliableRuntime(
        provider,
        (tool,),
        store=store,
        scope=opts["experiment"],
        operator="checker",
        revision="inventory-v1",
        authorize=lambda: "warehouse-v1",
        lookup=provider.lookup,
        obs=obs,
        max_runs=1,
        max_tasks=2,
        lease_s=LEASE,
        reconcile_s=2.0 if opts.get("variant") == "intent" else 300.0,
    )


def limits(*, last=False, expires=False):
    return Limits(
        max_calls=1 if last else 2,
        max_iterations=2,
        max_tools=1,
        timeout_s=600,
        model_timeout_s=45,
        human_timeout_s=TTL if expires else 300,
        input_bytes=9000,
        call_tokens=10000,
        tokens=20000,
        output_tokens=1000,
        input_micros=2,
        output_micros=4,
        max_cost_micros=44000,
    )


async def exercise(rt, options, report):
    run_id = options["run_id"]
    if options.get("new"):
        tasks = (Task("count", GOAL, ("read_sheet",), require_refs=True),)
        last = options["case"] == "F13"
        if last:
            tasks = (Task("one", "独立甲", ()), Task("two", "独立乙", ()))
        budget = limits(last=last, expires=options.get("expiry"))
        await rt.submit(tasks, run_id=run_id, limits=budget)
    if "meter" in options:
        report["metered"] = await rt.reconcile(run_id, options["meter"])
        return
    report["discovered"] = run_id in await rt.list_recoverable_runs()
    if options.get("meet"):
        exchange(ready=report["discovered"])
    if "expired_id" in options:
        assert not await rt.pending(run_id)
        try:
            await rt.respond(run_id, options["expired_id"], approved=True)
        except ValueError:
            report["expired_rejected"] = True
    elif options.get("answer"):
        [question] = await rt.pending(run_id)
        approved = exchange(question=question)["approved"]
        key = question["request_id"]
        await rt.respond(run_id, key, approved=approved)
        try:
            await rt.respond(run_id, key, approved=True)
        except ValueError:
            report["duplicate_rejected"] = True
    try:
        status = await rt.recover(run_id)
    except Busy:
        report["busy"] = True
        return
    except PermissionError:
        report["denied"] = True
        return
    report["status"] = status["status"]
    if options.get("another"):
        assert status["status"] == "waiting_human"
        other = await rt.submit((Task("free", "独立检查", ()),), limits=limits())
        async with asyncio.timeout(15):
            finished = await rt.recover(other)
        assert finished["status"] == "completed"
        exchange(stopped="A.waiting_B.completed", other=finished)
    elif status["status"] == "completed":
        report["result"] = await rt.get_result(run_id)


async def worker(options):
    exporter = BrokenExporter() if options["case"] == "F14" else None
    logs = io.StringIO()
    obs = Observability(Settings(), stream=logs, exporter=exporter)
    report = {}
    async with (
        open_database(db(), pool_size=2 if options["case"] == "F13" else 1) as sessions,
        obs,
        httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{int(options['port'])}", trust_env=False, timeout=35
        ) as client,
    ):
        store = Probes(sessions, options)
        try:
            await exercise(assemble(store, options, client, obs), options, report)
        except StoreError:
            if store.injected:
                exchange(
                    stopped="commit.unknown",
                    surfaced="StoreError",
                    dialect_injection="rollback" if store.rollback else "commit",
                )
            raise
        if store.race:
            report["contenders"] = store.contenders
    if exporter:
        assert "synthetic private" not in logs.getvalue()
        report["diagnostics"] = asdict(obs.stats)
    print(encode(dict(done=report)), flush=True)
