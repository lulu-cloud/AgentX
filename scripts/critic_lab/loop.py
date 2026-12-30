"""Run the fictional research loop in a fresh, migrated integration-test schema only.

All provider and operator choices are scripted. The two processes, consent, model
and tool receipts, failure after COMMIT and competing domain requests are real.
"""

import argparse
import asyncio
import os
import runpy
import signal
import subprocess
import sys
from dataclasses import asdict
from io import StringIO
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agentx.evidence.store import Conflict
from agentx.llm import FakeModel, decode, encode, fingerprint
from agentx.observability import Observability
from agentx.persistence import DatabaseSettings, open_database
from agentx.research.schema_v1 import calls
from agentx.research.service import Research
from agentx.runtime import Item, Limits, Policy, Receipt, Resources, Task, Tool, current_ticket
from agentx.runtime.checkpoint import Checkpoint
from agentx.session_sql import SQLSessionStore
from agentx.sessions import Plan, Principal, Sessions

Study = runpy.run_path(str(Path(__file__).with_name("scenario.py")))["Study"]
OWNER = Principal("tester", "critic", "research-loop")
ENV = ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")
QUESTION = "盈利改善假设还有依据吗？请核实旧疑问并说明行情的局限。"


def _scope(sid):
    # Sessions partitions by session, then Binding adds the operator.
    return fingerprint([fingerprint([OWNER.scope, sid]), OWNER.user])


def emit(event, **data):
    print(encode(dict(event=event, **data)), flush=True)


class Command(BaseModel):
    """No free-form edit, proposed view, operator identity or approval bit."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    study: int
    predecessor: int
    predecessor_digest: str
    batch: int
    session: int
    investigation: int
    candidate_version: int
    target: str
    request: str


def _write_model(request):
    data = decode(request.data)
    action = dict(
        action="tools", calls=[], answer="", refs=[], question="", options=[], reason=""
    )
    if not data["feedback"]:
        action["calls"] = [{"name": "submit_update", "arguments": data["items"][0]["summary"]}]
    else:
        refs = data["feedback"][0]["refs"]
        success = refs == ["committed"]
        action.update(
            action="finish" if success else "insufficient",
            answer="已核对提交回执。" if success else "没有取得本提案的提交回执。",
            refs=refs,
        )
    return action


def _receipt(state):
    return (Item("committed", f"档案版本 {state.version} 已入库。", version=state.digest),)


class Job:
    """Two bounded turns in one session. The second is unavailable before the join passes."""

    def __init__(self, study, sid, resources, *, variant="primary", cut=False):
        self.study, self.sid, self.cut = study, sid, cut
        self.store = SQLSessionStore(study.app.sessions)
        self.investigation = study.plan(variant)
        self.api = Sessions(
            OWNER,
            authorize=lambda: "synthetic-v1",
            store=self.store,
            resources=resources,
            revision=f"case-{study.n}-{variant}",
            plan=self.plan,
            obs=study.app.obs,
            lease_s=1.2,
        )
        self.command = None

    def plan(self, turn):
        if turn.session_id != self.sid:
            raise PermissionError("wrong session")
        if turn.sequence == 1:
            return self.investigation
        if turn.sequence != 2 or not self.command:
            raise PermissionError("missing reviewed proposal")
        tool = Tool(
            "submit_update",
            "提交以下待审内容。" + self.program.suggestion.model_dump_json(),
            Command,
            self.commit,
            permission="append",
            policy=Policy.REQUIRE_APPROVAL,
            read_only=False,
            requires_verify=True,
            authorize=lambda: self.command.request,
        )
        task = Task(
            "publish",
            "请仅提交获准的具体请求。",
            (tool.name,),
            permissions=("append",),
            scope=self.command.target,
            verify=self.verify,
            initial=(Item("command", encode(self.command.model_dump())),),
        )
        return Plan(
            FakeModel(_write_model),
            (tool,),
            (task,),
            limits=Limits(max_tools=1, max_calls=2, max_iterations=2),
            lookup=self.lookup,
        )

    async def investigate(self):
        await self.api.create(session_id=self.sid)
        turn = await self.api.submit(self.sid, QUESTION, key="read", sequence=1)
        await self.api.drive(self.sid)
        status = await self.api.get_status(self.sid, turn.id)
        emit(
            "investigation",
            sid=self.sid,
            rid=turn.id,
            status=status,
            reviews=await self.api.get_reviews(self.sid, turn.id),
            # Index for the private replay. Use each review’s own versions to
            # distinguish what it saw from a later supplementary read.
            sources={i.ref: asdict(i) for i in self.study.allowed},
        )
        return await self.bind(turn.id)

    async def bind(self, rid):
        self.command = None
        reviewed = await self.api.get_proposal(self.sid, rid)
        if reviewed is None:
            return False
        self.program = self.study.bind(reviewed)
        ctx = self.study.ctx
        self.command = Command(
            study=ctx.dossier.research,
            predecessor=ctx.previous.version,
            predecessor_digest=ctx.previous.digest,
            batch=ctx.review.run,
            session=self.sid,
            investigation=rid,
            candidate_version=reviewed["version"],
            target=reviewed["target"],
            request=self.program.request_digest,
        )
        return True

    async def verify(self, _items):
        fresh = await self.api.get_proposal(self.sid, self.command.investigation)
        return bool(
            fresh
            and fresh["target"] == self.command.target
            and self.study.bind(fresh) == self.program
        )

    async def consent(self, approve):
        if not self.command or not await self.verify(()):
            raise PermissionError("no valid global candidate")
        turn = await self.api.submit(self.sid, "提交已审候选", key="publish", sequence=2)
        self.write_run = turn.id
        await self.api.drive(self.sid)
        [pending] = await self.api.pending(self.sid, turn.id)
        assert pending["kind"] == "approval"
        assert pending["arguments"] == encode(self.command.model_dump())
        assert self.program.suggestion.model_dump_json() in pending["question"]
        emit(
            "approval",
            sid=self.sid,
            rid=turn.id,
            approved=approve,
            request=pending["request_id"],
            operation=pending["operation"],
            fingerprint=pending["fingerprint"],
            arguments=self.command.model_dump(),
            proposal=self.program.suggestion.model_dump(),
        )
        await self.api.respond(self.sid, turn.id, pending["request_id"], approved=approve)

    async def check_ticket(self, ticket, *, dispatch=False):
        # Verify the exact consumed, durable one-use approval on dispatch and on lookup.
        scope = _scope(self.sid)
        if not await self.verify(()):
            raise PermissionError("stale candidate")
        raw, now = await self.store.runs.read(scope, self.write_run)
        state = Checkpoint.load(raw, scope, self.write_run)
        [approved] = state.humans
        if not (
            ticket.name == "submit_update"
            and ticket.run_id == self.write_run
            and ticket == state.invocation(ticket.call_id).ticket(self.write_run)
            and approved.status == "consumed"
            and approved.approved is True
            and approved.call_id == ticket.call_id
            and approved.fingerprint == ticket.fingerprint
            and approved.operation == ticket.operation
            and approved.arguments == encode(self.command.model_dump())
            and approved.responded_by == OWNER.user
        ):
            raise PermissionError("wrong receipt or authorization")
        if dispatch and not (
            state.active
            and now < min(approved.expires_us, state.lease_until_us)
            and state.invocation(ticket.call_id).stage == "sent"
        ):
            raise PermissionError("no live authorization")

    async def lookup(self, ticket):
        await self.check_ticket(ticket)
        _, states = await self.study.app.read(self.study.inputs)
        if len(states) != self.study.n or states[-1].request_digest != self.command.request:
            return None
        state = states[-1]
        emit("lookup", sid=self.sid, digest=state.digest, ticket=asdict(ticket))
        return Receipt(ticket, items=_receipt(state))

    async def commit(self, command):
        if command != self.command:
            raise PermissionError("command changed")
        ticket = current_ticket()
        await self.check_ticket(ticket, dispatch=True)
        emit("execute", sid=self.sid, ticket=asdict(ticket), request=command.request)
        try:
            state, duplicate = await self.study.app.update(self.study.inputs, self.program)
        except Conflict:
            emit("conflict", sid=self.sid, request=command.request)
            return (Item("conflict", "同批已存在其他提交或请求，保留原提案待核对。"),)
        emit(
            "committed",
            sid=self.sid,
            digest=state.digest,
            duplicate=duplicate,
            request=state.request_digest,
            version=state.version,
        )
        if self.cut:
            # This disposable worker has a verified domain COMMIT but has not returned
            # a Receipt to Dispatcher. Its only durable runtime proof is "sent".
            os.kill(os.getpid(), signal.SIGKILL)
        return _receipt(state)

    async def drive(self):
        await self.api.drive(self.sid)
        status = await self.api.get_status(self.sid, self.write_run)
        emit("write_result", sid=self.sid, status=status)
        assert not status["active"] and not status["unsettled"]
        return status["status"]


class Race(Research):
    """Align both approved requests before the real unique-key inserts."""

    def __init__(self, sessions, obs):
        super().__init__(sessions, obs)
        self.ready = asyncio.Barrier(2)

    async def _record(self, ctx, stages):
        emit("at_insert", request=stages["reserve"], base=ctx.previous.digest)
        await asyncio.wait_for(self.ready.wait(), timeout=5)
        await super()._record(ctx, stages)


async def _begin(app, resources):
    await Study(app, 1).add_batch()
    study = Study(app, 2)
    await study.add_batch()
    await study.open()
    emit(
        "original",
        digest=study.ctx.previous.digest,
        state=study.ctx.previous.model_dump(mode="json"),
    )
    job = Job(study, 1201, resources, cut=True)
    assert await job.investigate()
    await job.consent(True)
    await job.drive()
    raise AssertionError("missed process cut")


async def _resume(app, resources):
    study = await Study(app, 2).open()
    job = Job(study, 1201, resources)
    queue, _ = await job.store.read(OWNER.scope, job.sid)
    first, second = queue["messages"]
    assert await job.bind(first["run_id"])
    job.write_run = second["run_id"]
    scope = _scope(job.sid)
    raw, now = await job.store.runs.read(scope, job.write_run)
    assert raw["checkpoint"] == "tool.sent" and raw["humans"][0]["status"] == "consumed"
    _, states = await app.read(study.inputs)
    assert states[-1].request_digest == job.command.request
    emit(
        "post_kill",
        digest=states[-1].digest,
        sid=job.sid,
        status=await job.api.get_status(job.sid, job.write_run),
    )
    await asyncio.sleep(max(0, (raw["lease_until_us"] - now) / 1_000_000) + 0.05)
    assert await job.drive() == "completed"
    assert (await app.read(study.inputs))[1] == states
    [_, write] = await job.api.get_history(job.sid)
    assert write.run.id == job.write_run and write.candidates[0]["refs"] == ["committed"]


async def _challenge(app, resources):
    study = Study(Race(app.sessions, app.obs), 3)
    await study.add_batch()
    await study.open()
    veto = Job(study, 1202, resources, variant="veto")
    assert not await veto.investigate()
    try:
        await veto.consent(True)
    except PermissionError:
        assert veto.command is None and (await veto.api.get(veto.sid)).next_sequence == 2
    else:
        raise AssertionError("global rejection reached approval")
    denied = Job(study, 1203, resources)
    assert await denied.investigate()
    changed = await denied.api.get_proposal(denied.sid, denied.command.investigation)
    finding = changed["draft"]["claims"][0]
    assert finding["kind"] == "counterevidence"
    finding["kind"] = "inference"
    try:
        study.bind(changed)
    except PermissionError as error:
        assert str(error) == "claim incompatible with assessment direction"
        emit("wrong_kind_rejected", sid=denied.sid)
    else:
        raise AssertionError("kind changed the direction")
    await denied.consent(False)
    assert await denied.drive() == "insufficient_information"
    assert len((await app.read(study.inputs))[1]) == 2
    jobs = (Job(study, 1204, resources), Job(study, 1205, resources, variant="alternative"))
    assert all(await asyncio.gather(*(j.investigate() for j in jobs)))
    assert jobs[0].command.request != jobs[1].command.request
    await asyncio.gather(*(j.consent(True) for j in jobs))
    results = await asyncio.gather(*(j.drive() for j in jobs))
    assert sorted(results) == ["completed", "insufficient_information"]
    winner = jobs[results.index("completed")]
    _, states = await app.read(study.inputs)
    assert len(states) == 3 and states[-1].request_digest == winner.command.request


async def _insufficient(app, resources):
    study = Study(app, 4)
    await study.add_batch()
    await study.open()
    job = Job(study, 1206, resources)
    assert await job.investigate()
    await job.consent(True)
    assert await job.drive() == "completed"
    history, states = await app.read(study.inputs)
    old_history, old = await app.read(Study(app, 1).inputs)
    assert old == states[:1] and old_history.batches == history.batches[:1]
    rid = study.inputs.dossier.research
    async with app.sessions.begin() as tx:
        receipts = (
            await tx.execute(
                calls.select()
                .where(calls.c.research == rid)
                .order_by(calls.c.run, calls.c.stage)
            )
        ).mappings()
        stages = [dict(r) for r in receipts]
    emit(
        "readback",
        states=[s.model_dump(mode="json") for s in states],
        receipts=stages,
        digests=[s.digest for s in states],
        prior_digest=old[0].digest,
        old_orders=old_history.entries["orders"].source.excerpt,
        active_orders_version=history.latest["orders", "H2"].version,
    )


async def _worker(resume):
    settings = DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ[ENV[0]]),
        database="agentx",
        username="ax_app",
        password=os.environ[ENV[1]],
    )
    async with (
        open_database(settings, pool_size=2) as pool,
        Observability(stream=StringIO()) as obs,
    ):
        app, resources = Research(pool, obs), Resources()
        if not resume:
            await _begin(app, resources)
        else:
            await _resume(app, resources)
            await _challenge(app, resources)
            await _insufficient(app, resources)
            emit("released", resources=resources.snapshot())


def experiment():
    exits, events = [], []
    for phase, expected in (("--cut", -signal.SIGKILL), ("--resume", 0)):
        child = subprocess.run(
            [sys.executable, "-IB", __file__, phase],
            env={k: os.environ[k] for k in ENV},
            stdout=subprocess.PIPE,
            text=True,
            timeout=65,
        )
        exits.append(child.returncode)
        events.extend(decode(line) for line in child.stdout.splitlines())
        assert child.returncode == expected
    assert sum(e["event"] == "execute" and e["sid"] == 1201 for e in events) == 1
    return dict(schema="agentx.critic-loop/1", simulated=True, exits=exits, events=events)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    os.umask(0o077)
    if sys.argv[1:] in (["--cut"], ["--resume"]):
        return asyncio.run(_worker(sys.argv[1] == "--resume"))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not all(os.environ.get(k) for k in ENV):
        parser.error("requires isolated test fixture")
    with args.output.open("x", encoding="utf-8") as dest:
        dest.write(encode(experiment()) + "\n")


if __name__ == "__main__":
    main()
