"""Conversation ordering, host policy and loss of commit acknowledgements."""

import asyncio

import pytest
from test_reliable_runtime import ASK, LIMITS, PLAIN, READ, Local, Script, action

from agentx.llm import Reply, decode, encode
from agentx.runtime import Busy, Policy, Resources, Task
from agentx.runtime.store import InvalidCheckpoint, StoreError
from agentx.sessions import OrderConflict, Plan, Principal, Sessions

pytestmark = pytest.mark.asyncio


class Queue(Local):
    def __init__(self):
        super().__init__()
        self.runs = Local()
        self.before = None
        self.lose = ""

    async def change(self, scope, sid, edit):
        async with self.lock:
            row, now = await self.read(scope, sid)
            if self.before:
                self.before()
            result = edit(row, now)
            self.rows[scope, sid] = encode(row)
        if self.lose == "finish" and not row["active"]:
            self.lose = ""
            raise StoreError
        return result

    async def discover(self, scope, *, after=0, limit=100, active_only=True):
        if active_only:
            return await super().discover(scope, after=after, limit=limit)
        return tuple(sorted(i for s, i in self.rows if s == scope and i > after))[:limit]

    def for_start(self, scope, sid, edit):
        parent = self

        class Start:
            def __getattr__(self, name):
                return getattr(parent.runs, name)

            async def create(self, key, rid, build):
                async with parent.lock:
                    row, now = await parent.read(scope, sid)
                    if parent.before:
                        parent.before()
                    edit(row, now)
                    await parent.runs.create(key, rid, build)
                    parent.rows[scope, sid] = encode(row)
                if parent.lose == "start":
                    parent.lose = ""
                    raise StoreError

        return Start()


def host(
    db, script, *, user="me", app="app", partition="one", resources=None, plan=None, **options
):
    return Sessions(
        Principal(user, app, partition),
        authorize=lambda: script.access,
        revision="release",
        store=db,
        resources=resources or Resources(),
        plan=plan
        or (lambda _: Plan(script, (), (Task("answer", "answer", ()),), limits=LIMITS)),
        **options,
    )


def goals(script):
    return [decode(req["goal"].splitlines()[-1]) for req in script.inputs]


async def test_persistent_fifo_rejects_out_of_order_and_replays_without_resubmission():
    db, script = Queue(), Script(action(answer="generated+private"), PLAIN, PLAIN)
    client = host(db, script)
    sid = (await client.create(constraints="only this week")).id
    post = dict(message="inspect A", key="a", sequence=1, subject="A")
    with pytest.raises(OrderConflict):
        await client.submit(sid, "orphan", key="b", sequence=2)
    first, retry = await asyncio.gather(*(client.submit(sid, **post) for _ in range(2)))
    assert first == retry
    for field in (dict(subject="B"), dict(message="other"), dict(sequence=2), dict(key="d")):
        with pytest.raises(OrderConflict):
            await client.submit(sid, **(post | field))
    second = await client.submit(sid, "its cash?", key="b", sequence=2)
    third = await client.submit(sid, "vs last time?", key="c", sequence=3)
    assert len({first.id, second.id, third.id}) == 3
    assert not db.runs.rows
    assert await client.list_active() == (sid,)
    with pytest.raises(Busy):
        await client.close(sid)
    await host(db, script).drive(sid)
    assert [t.run_id for t in script.calls] == [first.id, second.id, third.id]
    assert (await client.submit(sid, **post)).id == first.id
    history = await client.get_history(sid)
    assert [m.subject for m in history] == ["A"] * 3
    assert history[0].candidates[0]["answer"] == "generated+private"
    assert all(g["session_constraints"] == "only this week" for g in goals(script))
    assert [x["question"] for x in goals(script)[2]["prior_questions"]] == [
        "inspect A",
        "its cash?",
    ]
    assert "generated+private" not in encode(script.inputs)
    assert "generated+private" not in encode(db.row())
    await client.close(sid)
    assert (await client.get(sid)).closed and not await client.list_active()
    with pytest.raises(OrderConflict):
        await client.submit(sid, "one more", key="d", sequence=4)


async def test_explicit_switch_does_not_attach_previous_pronoun_to_wrong_subject():
    db, script = Queue(), Script(*([PLAIN] * 5))
    api = host(db, script)
    sid = (await api.create()).id
    for index, subject in enumerate(("A", "", "B", "", ""), 1):
        await api.submit(sid, f"topic {index}", key=str(index), sequence=index, subject=subject)
    await api.drive(sid)
    assert [g["subject"] for g in goals(script)] == ["A", "A", "B", "B", "B"]
    assert not goals(script)[2]["prior_questions"]
    assert "topic 2" not in encode(script.inputs[3:])
    assert len(goals(script)[4]["prior_questions"]) == 2


async def test_parked_question_and_followup_reopen_in_another_host():
    db, script = Queue(), Script(ASK, PLAIN, PLAIN)
    old = host(db, script)
    sid = (await old.create()).id
    m = await old.submit(sid, "first", key="a", sequence=1, subject="p")
    nxt = await old.submit(sid, "second", key="b", sequence=2)
    assert (await old.drive(sid))["status"] == "waiting_human"
    api = host(db, script)
    assert [x.status for x in await api.list_runs(sid)] == ["waiting_human", "queued"]
    [q] = await api.pending(sid, m.id)
    assert not await api.pending(sid, nxt.id)
    for rid, reply in ((nxt.id, dict(answer="bad")), (m.id, dict(approved=True))):
        with pytest.raises(ValueError):
            await api.respond(sid, rid, q["request_id"], **reply)
    await api.respond(sid, m.id, q["request_id"], answer="blue")
    with pytest.raises(ValueError):
        await api.respond(sid, m.id, q["request_id"], answer="again")
    assert (await api.get(sid)).next_sequence == 3
    await api.drive(sid)
    assert [t.run_id for t in script.calls] == [m.id, m.id, nxt.id]
    assert "blue" in encode(script.inputs[1]) and "blue" not in encode(script.inputs[2])
    assert goals(script)[2]["subject"] == "p"


@pytest.mark.parametrize(
    "change", [dict(user="other"), dict(app="other"), dict(partition="other")]
)
async def test_scope_and_request_numbers_are_not_authority(change):
    db, script = Queue(), Script(READ, PLAIN)
    tool = script.tool(policy=Policy.REQUIRE_APPROVAL)

    def plan(_):
        return Plan(script, (tool,), (Task("a", "read", ("read",)),), limits=LIMITS)

    own = host(db, script, plan=plan)
    sid = (await own.create()).id
    second = (await own.create()).id
    m = await own.submit(sid, "private", key="a", sequence=1)
    await own.drive(sid)
    [q] = await own.pending(sid, m.id)
    other = host(db, script, plan=plan, **change)
    assert not await other.list_active()
    for api, target in ((other, sid), (own, second)):
        with pytest.raises(KeyError):
            await api.respond(target, m.id, q["request_id"], approved=True)
        with pytest.raises(KeyError):
            await api.cancel(target, m.id)
        with pytest.raises(KeyError):
            await api.get_status(target, m.id)
        with pytest.raises(KeyError):
            await api.reconcile(target, m.id, 3)
    with pytest.raises(KeyError):
        await other.get_history(sid)
    assert len(await own.pending(sid, m.id)) == 1 and not script.hits
    await own.respond(sid, m.id, q["request_id"], approved=True)
    await own.drive(sid)
    assert len(script.hits) == 1


@pytest.mark.parametrize("loss", ["start", "finish"])
async def test_lost_handoff_commit_never_starts_a_second_execution(loss):
    db, script = Queue(), Script(PLAIN)
    api = host(db, script)
    sid = (await api.create()).id
    req = await api.submit(sid, "only", key="a", sequence=1)
    db.lose = loss
    with pytest.raises(StoreError):
        await api.drive(sid)
    assert len(db.runs.rows) == 1
    assert len(script.calls) == int(loss == "finish")
    await host(db, script).drive(sid)
    assert [t.run_id for t in script.calls] == [req.id]
    assert not (await api.get(sid)).active


async def test_cancel_middle_and_failure_skip_topics_and_private_material():
    db, script = Queue(), Script(PLAIN, Reply("invalid", "test", 100, 20), PLAIN)
    api = host(db, script)
    sid = (await api.create()).id
    entries = [
        await api.submit(sid, "q" + str(i), key=str(i), sequence=i, subject=s)
        for i, s in enumerate(("A", "B", "C", ""), 1)
    ]
    assert await api.cancel(sid, entries[2].id)
    assert not await api.cancel(sid, entries[2].id)
    await api.drive(sid)
    assert [m.status for m in await api.list_runs(sid)] == [
        "completed",
        "failed",
        "cancelled",
        "completed",
    ]
    assert goals(script)[-1]["subject"] == "A"
    assert goals(script)[-1]["prior_questions"] == [{"question": "q1", "status": "completed"}]


async def test_queue_expiry_is_not_a_dispatched_failure():
    db, script = Queue(), Script()
    api = host(db, script, queue_seconds=2)
    sid = (await api.create()).id
    rid = (await api.submit(sid, "q", key="1", sequence=1)).id
    db.now += 2_000_000
    await api.drive(sid)
    assert (await api.get_status(sid, rid))["reason"] == "queue_timeout"
    assert not db.runs.rows and not script.calls


@pytest.mark.parametrize("mode", ["submit", "start"])
async def test_revocation_in_session_lock_wait_prevents_admission(mode):
    db, script = Queue(), Script()
    api = host(db, script)
    sid = (await api.create()).id
    if mode == "start":
        await api.submit(sid, "old", key="a", sequence=1)
    db.before = lambda: setattr(script, "access", "v2")
    with pytest.raises(PermissionError):
        if mode == "start":
            await api.drive(sid)
        else:
            await api.submit(sid, "new", key="a", sequence=1)
    assert len(db.row()["messages"]) == int(mode == "start")
    assert not db.runs.rows
    with pytest.raises(PermissionError):
        await api.get(sid)


async def test_unknown_format_and_invalid_projection_stop_without_recreating():
    db, script = Queue(), Script()
    api = host(db, script)
    sid = (await api.create()).id
    await api.submit(sid, "q", key="a", sequence=1)
    key = next(iter(db.rows))
    old = db.row()
    for change in (dict(active=False), dict(version="unsupported"), dict(closed=True)):
        db.rows[key] = encode(old | change)
        with pytest.raises(InvalidCheckpoint):
            await api.drive(sid)
    assert not db.runs.rows and not script.calls


async def test_drive_catches_midflight_submissions_but_never_sends_them_to_the_owner():
    db = Queue()
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold(ticket):
        entered.set()
        await release.wait()
        return Reply(encode(PLAIN), "test", 100, 20)

    script = Script(hold, PLAIN)
    own, other = host(db, script), host(db, script)
    sid = (await own.create()).id
    m = await own.submit(sid, "inspect", key="start", sequence=1, subject="first")
    async with asyncio.timeout(5):
        drive = asyncio.create_task(own.drive(sid))
        await entered.wait()
        following = await other.submit(sid, "follow up", key="next", sequence=2)
        assert (await other.get_status(sid, following.id))["status"] == "queued"
        with pytest.raises(Busy):
            await other.drive(sid)
        assert "follow up" not in encode(script.inputs)
        release.set()
        assert await drive is None
    assert [t.run_id for t in script.calls] == [m.id, following.id]
    assert goals(script)[1]["prior_questions"] == [
        {"question": "inspect", "status": "completed"}
    ]


async def test_superseded_grant_does_not_hide_later_sessions_on_discovery():
    db, script = Queue(), Script()
    api = host(db, script)
    for sid in (1, 2, 3):
        script.access = str(1 + sid % 2)
        await api.create(session_id=sid)
        await api.submit(sid, "hi", key="1", sequence=1)
    assert await api.list_active() == (1, 3)
    assert await api.list_active(after=1, limit=1) == (3,)
    with pytest.raises(PermissionError):
        await api.get_history(2)


async def test_broken_host_plan_can_be_cancelled_or_expire_before_rebuild():
    db, script = Queue(), Script(PLAIN)

    def build(ctx):
        if ctx.sequence <= 2:
            raise ValueError("unknown task")
        return Plan(script, (), (Task("retry", "answer", ()),), limits=LIMITS)

    api = host(db, script, plan=build, queue_seconds=1)
    sid = (await api.create()).id
    m = await api.submit(sid, "a", key="1", sequence=1)
    await api.submit(sid, "b", key="2", sequence=2)
    with pytest.raises(ValueError, match="unknown task"):
        await api.drive(sid)
    assert await api.cancel(sid, m.id)
    db.now += 1_000_000
    await api.submit(sid, "c", key="3", sequence=3)
    await api.drive(sid)
    assert [r.status for r in await api.list_runs(sid)] == [
        "cancelled",
        "budget_exhausted",
        "completed",
    ]
    assert len(script.calls) == 1 and not goals(script)[0]["prior_questions"]


@pytest.mark.parametrize("operation", ["drive", "cancel"])
async def test_revocation_during_run_lock_does_not_mutate_or_cancel(operation):
    db, script = Queue(), Script(ASK)
    api = host(db, script)
    sid = (await api.create()).id
    rid = (await api.submit(sid, "private", key="1", sequence=1)).id
    assert (await api.drive(sid))["status"] == "waiting_human"
    before = db.runs.row()
    async with db.runs.lock:
        job = asyncio.create_task(
            api.drive(sid) if operation == "drive" else api.cancel(sid, rid)
        )
        await asyncio.sleep(0)
        assert not job.done()
        script.access = "rotated"
    with pytest.raises(PermissionError):
        await job
    assert db.runs.row() == before


@pytest.mark.parametrize("point", ["read", "lookup"])
async def test_revoked_reconciliation_checks_before_lookup_and_after_metering(point):
    from agentx.runtime import Receipt

    db, script = Queue(), Script(TimeoutError())

    async def receipt(t):
        if point == "lookup":
            script.access = None
        script.probes.append(t)
        return Receipt(t, usage=(80, 20))

    api = host(
        db,
        script,
        plan=lambda _: Plan(script, (), (Task("a", "q", ()),), limits=LIMITS, lookup=receipt),
    )
    sid = (await api.create()).id
    rid = (await api.submit(sid, "private", key="1", sequence=1)).id
    assert (await api.drive(sid))["status"] == "waiting_receipt"
    read = db.runs.read

    async def wrapped(scope, rid):
        row = await read(scope, rid)
        if point == "read":
            script.access = None
        return row

    db.runs.read = wrapped
    with pytest.raises(PermissionError):
        await api.reconcile(sid, rid, script.calls[0].call_id)
    assert len(script.probes) == int(point == "lookup")
    assert bool(db.runs.row()["calls"][0]["metered_us"]) == (point == "lookup")


async def test_subject_specific_unshareable_preference_blocks_shared_default():
    from io import StringIO

    from agentx.memory import Command, Memory, Slot
    from agentx.memory_demo import CASE, OWNER, disposable
    from agentx.memory_sources import Note, Sources
    from agentx.memory_sql import SQLStore
    from agentx.observability import Observability
    from agentx.runtime_memory import Preferences

    async with disposable() as store, Observability(stream=StringIO()) as obs:
        notes = (
            Note(key="general", version=1, kind="declaration", text="sales", share=True),
            Note(key="special", version=1, kind="declaration", text="cash", share=False),
        )
        sources = Sources(CASE, notes=notes)
        memory = Memory(SQLStore(store), sources, obs, OWNER)
        for n, subject in zip(notes, (None, "A"), strict=True):
            slot = Slot(kind="identity", topic="focus", subject=subject)
            await memory.write(
                Command(
                    key=n.key,
                    action="declare",
                    expected=0,
                    reason="test",
                    slot=slot,
                    refs=(await sources.pin("note", n.key, 1),),
                )
            )
        db, script = Queue(), Script(PLAIN, PLAIN)

        def plan(ctx):
            adapter = Preferences(memory, "research", ("focus",), subject=ctx.subject)
            task = Task("check", "check", (), recall=adapter.recall, verify=adapter.verify)
            return Plan(script, (), (task,))

        api = host(db, script, user=CASE.user, app=CASE.app, partition=CASE.space, plan=plan)
        sid = (await api.create()).id
        for i, sub in enumerate(("A", "B"), 1):
            await api.submit(sid, "q", key=str(i), sequence=i, subject=sub)
        await api.drive(sid)
        assert not script.inputs[0]["items"]
        [item] = script.inputs[1]["items"]
        assert "模拟" in item["summary"] and "sales" in item["summary"]


async def test_recall_question_is_current_and_bounded_even_with_long_history():
    from agentx.memory import Query

    questions = []

    async def recall(question):
        questions.append(Query(scene="study", question=question).question)
        return ()

    async def verify(_):
        return True

    db, script = Queue(), Script(PLAIN, PLAIN, PLAIN, PLAIN)
    api = host(
        db,
        script,
        plan=lambda _: Plan(
            script, (), (Task("a", "check", (), recall=recall, verify=verify),)
        ),
    )
    sid = (await api.create(constraints="other constraint")).id
    messages = ["a" * 650, "b" * 650, "c" * 650, "d" * 8000]
    for i, msg in enumerate(messages, 1):
        await api.submit(sid, msg, key=str(i), sequence=i, subject="A")
    await api.drive(sid)
    assert questions == [m[:2048] for m in messages]
    assert len(script.inputs) == 4
    assert goals(script)[-1]["question"] == messages[-1]


async def test_closed_but_unsettled_is_discoverable_after_restart():
    from agentx.runtime import Receipt

    db, script = Queue(), Script(TimeoutError())

    def fresh(user="me"):
        return host(
            db,
            script,
            user=user,
            plan=lambda _: Plan(
                script, (), (Task("a", "q", ()),), limits=LIMITS, lookup=script.lookup
            ),
        )

    api = fresh()
    await api.create(session_id=1)
    sid = (await api.create(session_id=2)).id
    rid = (await api.submit(sid, "read", key="1", sequence=1)).id
    assert (await api.drive(sid))["status"] == "waiting_receipt"
    ticket = script.calls[0]
    await api.cancel(sid, rid)
    await api.close(sid)
    reopened = fresh()
    assert not await reopened.list_active()
    assert not await fresh("stranger").list_sessions()
    [cursor] = await reopened.list_sessions(limit=1)
    [found] = await reopened.list_sessions(after=cursor)
    [item] = await reopened.list_runs(found)
    info = await reopened.get_status(found, item.id)
    assert info["unsettled"] and info["budget"]["held_tokens"] == 10000
    script.receipts[ticket.call_id] = Receipt(ticket, usage=(80, 20))
    assert await reopened.reconcile(found, item.id, ticket.call_id)
    after = await reopened.get_status(found, item.id)
    assert after["status"] == "cancelled"
    assert not after["budget"]["held_tokens"] and after["budget"]["cost_micros"] == 240
