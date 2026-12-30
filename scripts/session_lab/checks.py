"""Synthetic D/E/F/H exercises through the public conversation API and MySQL."""

import argparse
import asyncio
import json
import os
from io import StringIO
from pathlib import Path

from pydantic import BaseModel

from agentx.llm import Reply, decode, encode
from agentx.memory import Access, Command, Memory, Query, Scope, Slot
from agentx.memory_sources import Note, Sources
from agentx.memory_sql import SQLStore
from agentx.observability import Observability
from agentx.persistence import DatabaseSettings, open_database
from agentx.runtime import Item, Limits, Policy, Resources, Task, Tool, current_ticket
from agentx.runtime_memory import Preferences
from agentx.session_sql import SQLSessionStore
from agentx.sessions import OrderConflict, Plan, Principal, Sessions


class Empty(BaseModel):
    pass


class Model:
    name, model = "simulation", "controlled"

    def __init__(self):
        self.inputs = {}
        self.hits = []
        self.entered = asyncio.Queue()
        self.release = asyncio.Event()

    async def generate(self, request):
        rid = current_ticket().run_id
        inputs = self.inputs.setdefault(rid, [])
        data = decode(request.data)
        inputs.append(data)
        ctx = decode(data["goal"].splitlines()[-1])
        answer = "候选 " + ctx["subject"]
        output = dict(
            action="finish",
            answer=answer,
            reason="",
            refs=[],
            calls=[],
            question="",
            options=[],
        )
        if ctx["question"] == "请核对明细" and len(inputs) == 1:
            output.update(
                action="tools", calls=[dict(name="detail", arguments="{}")], answer=""
            )
        if ctx["question"] == "等回包":
            await self.entered.put(rid)
            await self.release.wait()
        return Reply(encode(output), self.model, 100, 20)

    async def detail(self, _):
        self.hits.append(current_ticket().run_id)
        return (Item("sheet", "本次专用明细 817"),)


async def remember(db, obs, principal, marker):
    scope = Scope(
        user=principal.user,
        app=principal.application,
        space=principal.partition,
        grant="training",
        simulation=True,
    )
    identity = Access(scope=scope, actor=principal.user, role="owner", model=True)
    public = Note(key="style", version=1, kind="declaration", text=marker, share=True)
    private = Note(key="desk", version=1, kind="declaration", text="仅限本人 NON_SHARE")
    src = Sources(scope, notes=(public, private))
    memory = Memory(SQLStore(db), src, obs, identity)
    for n in (public, private):
        await memory.write(
            Command(
                key=n.key,
                action="declare",
                expected=0,
                reason="合成负责人声明",
                slot=Slot(kind="identity", topic=n.key),
                refs=(await src.pin("note", n.key, 1),),
            )
        )
    return memory


def client(db, obs, principal, memory, model, manager):
    tool = Tool("detail", "核对明细", Empty, model.detail, policy=Policy.REQUIRE_APPROVAL)

    def plan(ctx):
        preferences = Preferences(
            memory, "training", ("style", "desk"), subject=ctx.subject or None
        )

        async def verify(items):
            prefs = tuple(i for i in items if i.ref.startswith("preference."))
            return all(
                i in prefs or i == Item("sheet", "本次专用明细 817") for i in items
            ) and await preferences.verify(prefs)

        task = Task(
            "answer", "综合已授权的资料", ("detail",), recall=preferences.recall, verify=verify
        )
        return Plan(
            model,
            (tool,),
            (task,),
            limits=Limits(input_micros=2, output_micros=4, max_cost_micros=2_000_000),
        )

    return Sessions(
        principal,
        authorize=lambda: "training",
        revision="simulation",
        resources=manager,
        store=SQLSessionStore(db),
        plan=plan,
        obs=obs,
    )


def idle(snapshot):
    return all(
        not snapshot[k]["active"] and not snapshot[k]["waiting"]
        for k in ("runs", "tasks", "tools", "models")
    )


async def exercise(db, obs):
    owner, neighbor = (Principal(u, "school", "lab11") for u in ("alpha", "bravo"))
    memory = await remember(db, obs, owner, "优先回款 ORCHID")
    other = await remember(db, obs, neighbor, "优先交货 AZURE")
    model = Model()
    shared = Resources(max_runs=1, max_tasks=1, max_tools=1, max_models=1, per_user=1)
    a = client(db, obs, owner, memory, model, shared)
    b = client(db, obs, owner, memory, model, shared)
    outsider = client(db, obs, neighbor, other, model, shared)
    a1 = (await a.create(constraints="短期 灵芝")).id
    b1 = (await b.create(constraints="长期 银杏")).id
    c1 = (await outsider.create(constraints="独立用户")).id
    first = await a.submit(a1, "请核对明细", key="k", sequence=1, subject="蓝鲸")
    parked = await a.drive(a1)
    assert parked["status"] == "waiting_human" and not model.hits
    snapshot = shared.snapshot()
    assert idle(snapshot)
    [q] = await a.pending(a1, first.id)
    qid = q["request_id"]
    forbidden = []
    for name, fn in [
        ("history", outsider.get_history(a1)),
        ("list", outsider.list_runs(a1)),
        ("cancel", outsider.cancel(a1, first.id)),
        ("status", outsider.get_status(a1, first.id)),
        ("pending", outsider.pending(a1, first.id)),
        ("approval", outsider.respond(a1, first.id, qid, approved=True)),
        ("same_user_wrong_session", b.respond(b1, first.id, qid, approved=True)),
    ]:
        try:
            await fn
        except KeyError:
            forbidden.append(name)
        else:
            raise AssertionError(name)
    assert not await outsider.list_active()
    assert await a.pending(a1, first.id) and not model.hits
    # Queue two business turns. Neither may consume the control response.
    try:
        await a.submit(a1, "插队", key="third", sequence=3)
    except OrderConflict:
        pass
    else:
        raise AssertionError("out of order")
    second, again = await asyncio.gather(
        *(a.submit(a1, "那它的现金流呢？", key="second", sequence=2) for _ in range(2))
    )
    assert second.id == again.id
    third = await a.submit(a1, "和上次研究相比呢？", key="third", sequence=3)
    waiting = [m.status for m in await a.list_runs(a1)]
    assert waiting == ["waiting_human", "queued", "queued"]
    own = await b.submit(b1, "对比", key="k", sequence=1, subject="海豚")
    stranger = await outsider.submit(c1, "独立", key="k", sequence=1, subject="海星")
    await asyncio.gather(b.drive(b1), outsider.drive(c1))
    assert (await b.get_status(b1, own.id))["status"] == "completed"
    assert (await outsider.get_status(c1, stranger.id))["status"] == "completed"
    assert first.id in model.inputs and second.id not in model.inputs
    assert (await a.get_status(a1, first.id))["budget"] == parked["budget"]
    await a.respond(a1, first.id, qid, approved=True)
    await a.drive(a1)
    history = await a.get_history(a1)
    assert [x.subject for x in history] == ["蓝鲸"] * 3
    assert [x.run.id for x in history] == [first.id, second.id, third.id]
    assert all(x.run.status == "completed" for x in history)
    assert model.hits == [first.id] and idle(shared.snapshot())
    for rid, inputs in model.inputs.items():
        raw = encode(inputs)
        assert "NON_SHARE" not in raw
        assert ("ORCHID" in raw) == (rid != stranger.id)
        assert ("AZURE" in raw) == (rid == stranger.id)
        assert ("灵芝" in raw) == (rid in (first.id, second.id, third.id))
        assert ("银杏" in raw) == (rid == own.id)
        assert ("本次专用明细" in raw) == (rid == first.id)
        assert "候选 蓝鲸" not in raw
    assert len((await memory.recall(Query(scene="training"))).hits) == 2
    for conv, sid in ((a, a1), (b, b1), (outsider, c1)):
        await conv.close(sid)
    # Two genuinely dispatched simulated calls. Wait for cancellation to commit
    # before permitting either provider response. No external request is made.
    pair = Resources(max_runs=2, max_models=2, per_user=2)
    p = client(db, obs, owner, memory, model, pair)
    x, y = (await p.create()).id, (await p.create()).id
    rx, ry = [await p.submit(s, "等回包", key="f", sequence=1) for s in (x, y)]
    async with asyncio.TaskGroup() as g:
        for s in (x, y):
            g.create_task(p.drive(s))
        assert {await model.entered.get(), await model.entered.get()} == {rx.id, ry.id}
        simultaneous = pair.snapshot()
        assert simultaneous["models"]["active"] == 2
        assert await p.cancel(x, rx.id)
        interim = await p.get_status(x, rx.id)
        model.release.set()
    done = [await p.get_status(s, r) for s, r in ((x, rx.id), (y, ry.id))]
    assert [r["status"] for r in done] == ["cancelled", "completed"]
    assert not (await p.get_history(x))[0].candidates
    assert (await p.get_history(y))[0].candidates
    assert all(
        r["budget"]["cost_micros"] == 280 and not r["budget"]["held_tokens"] for r in done
    )
    assert idle(pair.snapshot())
    return {
        "D": dict(denied=forbidden, inputs=model.inputs, own=own.id, stranger=stranger.id),
        "E": dict(
            parked=parked,
            resources=snapshot,
            b=await b.get_status(b1, own.id),
            resumed=await a.get_status(a1, first.id),
            hits=model.hits,
        ),
        "F": dict(inflight=simultaneous, interim=interim, done=done, released=pair.snapshot()),
        "H": dict(
            waiting=waiting,
            retried_id=again.id,
            history=[
                dict(
                    run_id=h.run.id, subject=h.subject, question=h.message, status=h.run.status
                )
                for h in history
            ],
            resources=shared.snapshot(),
        ),
    }


async def experiment(db):
    async with asyncio.timeout(45), Observability(stream=StringIO()) as obs:
        return await exercise(db, obs)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    app = DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ["AGENTX_TEST_PORT"]),
        database="agentx",
        username="ax_app",
        password=os.environ["AGENTX_TEST_APP_KEY"],
    )
    async with open_database(app, pool_size=2) as factory:
        result = await experiment(factory)
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    print("D E F H · synthetic MySQL checks passed")


if __name__ == "__main__":
    asyncio.run(main())
