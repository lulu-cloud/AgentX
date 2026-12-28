"""Fictional examples, fixed grants, no remote services."""

from datetime import UTC, datetime
from io import StringIO

import pytest
import pytest_asyncio
import sqlalchemy as sa
from memory_checks import authority, command, purge, race, recover

from agentx.evidence.schema_v1 import metadata as evidence
from agentx.llm import FakeModel, ModelError
from agentx.memory import Conflict, Memory, Query, Slot
from agentx.memory_demo import (
    CASE,
    LESSON,
    NOTES,
    OWNER,
    REVISION,
    SLOT,
    demo,
    disposable,
    scripted,
)
from agentx.memory_sources import Note, Sources
from agentx.memory_sql import SQLStore
from agentx.observability import Observability
from agentx.research.schema_v1 import metadata as research

pytestmark = pytest.mark.asyncio
TASK = Query(scene="文档复核")


async def test_demo():
    output = await demo()
    assert "可读 6 版" in output and "归档 · archived" in output and "撤回" in output


async def test_same_key_and_different_review_races():
    async with disposable() as sessions:
        await race(sessions)


async def test_recover_across_reopen(tmp_path):
    await recover(lambda: disposable(f"sqlite+aiosqlite:///{tmp_path / 'trial.db'}"))


async def test_authority_recheck():
    async with disposable() as sessions:
        async with sessions.kw["bind"].begin() as tx:
            await tx.run_sync(evidence.create_all)
            await tx.run_sync(research.create_all)
        await authority(sessions)


async def test_entry_erasure():
    async with disposable() as sessions:
        await purge(sessions, sessions)


@pytest_asyncio.fixture
async def case():
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        sources = Sources(CASE, notes=NOTES)
        store = SQLStore(sessions)
        yield Memory(store, sources, obs, OWNER), sources, store, obs


async def create(memory, sources, *, protect=False):
    item = command("extract", refs=(await sources.pin("note", "guide", 1),))
    proposed = await memory.write(item, FakeModel(scripted))
    assert proposed.event.status == "pending"
    assert proposed.event.proposed_by == "model"
    assert not (await memory.recall(TASK)).hits
    assert (await memory.pending()) == (proposed.event,)
    approved = (await memory.write(command("approve", 1, protect=protect))).event
    assert approved.status == "active" and approved.scope.simulation
    assert not await memory.pending()
    return item


async def test_reuse_conflict_revision_and_forgetting(case):
    memory, sources, store, obs = case
    item = await create(memory, sources)
    assert (await memory.write(item, FakeModel(scripted))).duplicate
    call = await memory.call(item.key)
    assert [c.attempt.outcome for c in call] == ["pending", "accepted"]
    assert call[-1].attempt.prompt == "extract.v1" and call[-1].advice.content == LESSON
    assert (await memory.recall(TASK)).hits[0].content == LESSON
    await memory.write(command("use", 2))
    second = await sources.pin("note", "index", 1)
    conflict = await memory.write(
        command("consolidate", 3, refs=(second,)), FakeModel(scripted)
    )
    assert conflict.event.status == "conflict"
    assert not (await memory.recall(TASK)).hits
    assert (await memory.pending()) == (conflict.event,)
    with pytest.raises(ValueError, match="explicit conflict"):
        await memory.write(command("approve", 4))
    changed = (await memory.write(command("approve", 4, content=REVISION))).event
    assert changed.decision == "edited" and len(changed.refs) == 2
    assert changed.previous == conflict.event.digest
    after = await Memory(store, sources, obs, OWNER).recall(TASK, share=True)
    assert after.hits[0].content == REVISION
    assert after.bytes == len(after.context.encode())
    retired = (await memory.write(command("forget", 5), FakeModel(scripted))).event
    assert (retired.uses, retired.status, retired.decision) == (1, "archived", "archive")
    assert retired.last_use and retired.approved_at
    assert not (await memory.recall(TASK)).hits
    assert [e.version for e in await memory.history(SLOT)] == [1, 2, 3, 4, 5, 6]
    assert (await memory.history(SLOT))[1].content == LESSON


@pytest.mark.parametrize(
    "relation",
    [
        "duplicate",
        "similar",
        "supplement",
        "correction",
        "contradiction",
        "different_scope",
        "supersede",
        "independent",
    ],
)
async def test_relation_does_not_replace_without_review(case, relation):
    memory, sources, *_ = case
    await create(memory, sources)
    unchanged = relation in ("duplicate", "different_scope", "independent")
    candidate = None if unchanged else REVISION.data()
    model = FakeModel(
        lambda req: dict(
            relation=relation, content=candidate, reason="核对使用条件", risk="不适用于全部目录"
        )
    )
    item = command("consolidate", 2, refs=(await sources.pin("note", "index", 1),))
    event = (await memory.write(item, model)).event
    assert event.decision == relation
    if unchanged:
        assert event.status == "active" and event.content == LESSON and len(event.refs) == 1
        sources.revoked.add("index")
        assert (await memory.recall(TASK)).hits[0].content == LESSON
        with pytest.raises(PermissionError):
            await memory.history(SLOT)
    else:
        assert event.status == ("conflict" if relation == "contradiction" else "pending")
        assert not (await memory.recall(TASK)).hits
        assert len(event.refs) == 2
        rejected = await memory.write(command("reject", 3))
        assert rejected.event.decision == "reject_restore" and rejected.event.content == LESSON
        assert (await memory.recall(TASK)).hits[0].content == LESSON


async def test_program_duplicate_and_replay_must_match(case):
    memory, sources, *_ = case
    item = await create(memory, sources)
    duplicate = command("propose", 2, refs=item.refs, content=LESSON)
    assert (await memory.write(duplicate)).event.decision == "duplicate"
    assert len((await memory.recall(TASK)).hits) == 1
    for cmd in (
        duplicate.model_copy(update={"reason": "另一用途"}),
        duplicate.model_copy(update={"content": REVISION}),
        duplicate.model_copy(update={"expected": 3}),
        duplicate.model_copy(update={"slot": Slot(kind="experience", topic="别的")}),
    ):
        with pytest.raises(Conflict):
            await memory.write(cmd)
    assert len(await memory.history(SLOT)) == 3


@pytest.mark.parametrize(
    "choice", ["keep", "demote", "revise", "merge", "invalidate", "archive"]
)
@pytest.mark.parametrize("protected,authorized", [(False, True), (True, True), (False, False)])
async def test_only_low_risk_actions_automated(case, choice, protected, authorized):
    memory, sources, store, obs = case
    await create(memory, sources, protect=protected)
    app = Memory(store, sources, obs, OWNER.model_copy(update={"automate": authorized}))
    provider = FakeModel(lambda req: dict(choice=choice, reason="依赖目录覆盖条件"))
    event = (await app.write(command("forget", 2), provider)).event
    auto = not protected and authorized
    assert event.demoted == (auto and choice == "demote")
    assert (event.status == "archived") == (auto and choice == "archive")
    assert event.content == LESSON
    assert event.decision == (
        choice if auto and choice in {"demote", "archive"} else "suggest_" + choice
    )
    assert len(await memory.history(SLOT)) == 3


async def test_skip_and_rejected_candidates(case):
    memory, sources, *_ = case
    pin = await sources.pin("note", "guide", 1)
    provider = FakeModel(
        lambda req: dict(kind="none", content=None, reason="未发现经验", risk="过拟合")
    )
    result = await memory.write(command("extract", refs=(pin,)), provider)
    assert result.event.decision == "skip" and result.event.status == "rejected"
    assert not await memory.pending()
    assert not (await memory.recall(TASK)).hits
    await memory.write(command("propose", 1, refs=(pin,), content=LESSON))
    await memory.write(command("reject", 2))
    assert not (await memory.recall(TASK)).hits
    with pytest.raises(Conflict):
        await memory.write(command("approve", 3))


@pytest.mark.parametrize("role", ["editor", "reader"])
async def test_no_reviewer_privileges(case, role):
    owner, sources, store, obs = case
    ref = await sources.pin("note", "guide", 1)
    await owner.write(command("propose", refs=(ref,), content=LESSON))
    app = Memory(store, sources, obs, OWNER.model_copy(update={"role": role}))
    assert not (await app.recall(TASK)).hits
    for task in (
        app.call("propose-0"),
        app.history(SLOT),
        app.pending(),
        app.write(command("approve", 1)),
        app.write(command("reject", 1)),
        app.erase(SLOT, confirmed=True),
        app.recall(Query(scene="any", historical=True)),
    ):
        with pytest.raises(PermissionError):
            await task


async def test_cumulative_provenance_after_merge_and_revocation(case):
    memory, sources, store, obs = case
    item = await create(memory, sources)
    pin = await sources.pin("note", "index", 1)
    await memory.write(command("consolidate", 2, refs=(pin,)), FakeModel(scripted))
    await memory.write(command("approve", 3, content=REVISION))
    sources.revoked.add("guide")
    result = await memory.recall(TASK)
    assert not result.hits and result.excluded[0].reason == "denied"
    assert result.excluded[0].slot is None and "手册" not in result.model_dump_json()
    for task in (
        memory.write(item, FakeModel(scripted)),
        memory.history(SLOT),
        memory.call("consolidate-2"),
        memory.write(command("use", 4)),
        memory.write(command("forget", 4), FakeModel(scripted)),
    ):
        with pytest.raises(PermissionError):
            await task
    for replacement in (
        NOTES[0].model_copy(update={"text": "发生变化"}),
        NOTES[0].model_copy(update={"version": 2}),
        NOTES[0].model_copy(update={"expires_at": datetime(2000, 1, 1, tzinfo=UTC)}),
    ):
        sources = Sources(CASE, notes=(replacement, NOTES[1]))
        assert not (await Memory(store, sources, obs, OWNER).recall(TASK)).hits


async def test_live_access_rechecked_on_each_path(case):
    _, _, store, obs = case
    permit = True
    sources = Sources(CASE, notes=NOTES, allowed=lambda access: permit)
    memory = Memory(store, sources, obs, OWNER)
    item = await create(memory, sources)
    permit = False
    for task in (
        memory.recall(TASK),
        memory.history(SLOT),
        memory.pending(),
        memory.call(item.key),
        memory.write(item, FakeModel(scripted)),
        memory.erase(SLOT, confirmed=True),
    ):
        with pytest.raises(PermissionError):
            await task


async def test_external_permission_checked_before_and_after_dispatch(case):
    _, _, store, obs = case
    no = Sources(CASE, notes=(Note(key="single", version=1, text="不可分享"),))
    memory = Memory(store, no, obs, OWNER)
    item = command("extract", refs=(await no.pin("note", "single", 1),))
    with pytest.raises(PermissionError):
        await memory.write(item, FakeModel(lambda req: pytest.fail("must not send")))
    assert not await memory.call(item.key)
    allowed = Sources(CASE, notes=NOTES)

    def revoke(req):
        allowed.revoked.add("guide")
        return scripted(req)

    memory = Memory(store, allowed, obs, OWNER)
    item = command("extract", refs=(await allowed.pin("note", "guide", 1),))
    with pytest.raises(PermissionError):
        await memory.write(item, FakeModel(revoke))
    assert not await memory.history(SLOT)
    allowed.revoked.clear()
    receipt = (await memory.call(item.key))[-1]
    assert receipt.attempt.outcome == "denied" and receipt.attempt.input_tokens
    assert receipt.advice is None
    with pytest.raises(Conflict):
        await memory.write(item, FakeModel(scripted), confirmed_rollback=True)


@pytest.mark.parametrize("fault", ["invalid_output", "rejected", "transport", "cancelled"])
async def test_failure_keeps_metering_and_no_blind_retry(case, fault):
    import asyncio

    memory, sources, *_ = case
    sent = []

    def answer(req):
        sent.append(req)
        if fault == "invalid_output":
            return {"free": "discard this"}
        if fault == "rejected":
            return scripted(req) | {"kind": "factual"}
        if fault == "cancelled":
            raise asyncio.CancelledError
        raise RuntimeError("hidden provider details")

    item = command("extract", refs=(await sources.pin("note", "guide", 1),))
    provider = FakeModel(answer)
    with pytest.raises(asyncio.CancelledError if fault == "cancelled" else ModelError):
        await memory.write(item, provider)
    assert not await memory.history(SLOT)
    attempt = (await memory.call(item.key))[-1].attempt
    assert attempt.outcome == fault and attempt.reserved > 0
    assert (attempt.input_tokens is None) == (fault in {"transport", "cancelled"})
    for retry in [False, True]:
        with pytest.raises(Conflict):
            await memory.write(item, provider, confirmed_rollback=retry)
    assert len(sent) == 1


async def test_prompt_budget_checked_before_intent(case):
    _, _, store, obs = case
    notes = tuple(Note(key=str(i), version=1, text="片" * 16000, share=True) for i in range(3))
    sources = Sources(CASE, notes=notes)
    memory = Memory(store, sources, obs, OWNER)
    refs = tuple([await sources.pin("note", n.key, 1) for n in notes])
    with pytest.raises(ModelError, match="context"):
        await memory.write(command("extract", refs=refs), FakeModel(scripted))
    assert not await memory.call("extract-0")


async def test_trace_has_only_controlled_names_and_counts():
    from agentx.observability import MemoryExporter

    sink = MemoryExporter(128)
    stream = StringIO()
    async with disposable() as sessions, Observability(stream=stream, exporter=sink) as obs:
        sources = Sources(CASE, notes=NOTES)
        memory = Memory(SQLStore(sessions), sources, obs, OWNER)
        await create(memory, sources)
        await memory.recall(TASK)
    operations = {s.name for s in sink.spans}
    assert {
        "memory.write",
        "memory.commit",
        "memory.model",
        "memory.recall",
        "memory.authorize",
        "memory.trim",
        "llm.generate",
    } <= operations
    lines = stream.getvalue()
    assert "input_tokens" in lines
    for phrase in ("手册", "guide", "模拟授权复核", "extract-0", "trainer", "文档复核"):
        assert phrase not in lines
        assert all(phrase not in str(s.attributes) for s in sink.spans)


async def test_malformed_history_is_never_served(case):
    memory, sources, store, _ = case
    await create(memory, sources)
    async with store._sessions.begin() as tx:
        await tx.execute(sa.text("UPDATE memory_events SET payload='{}' WHERE version=1"))
    with pytest.raises(Conflict):
        await memory.recall(TASK)


async def test_memory_cli_sixteenth_slot_no_seventeenth_launch(tmp_path):
    import sys
    from pathlib import Path

    from agentx._archive import claim
    from agentx.codex_cli import CodexCLI
    from agentx.llm import Request
    from agentx.memory_sources import MemoryCLI

    class NoLaunch(MemoryCLI):
        async def _generate(self, *args):
            pytest.fail("must not start a process")

    options = dict(
        executable=Path(sys.executable),
        model="gpt-example",
        root=tmp_path / "private",
        research=1,
        run=1,
        invocation=1,
    )
    assert CodexCLI.slot_limit == 12
    with pytest.raises(ModelError, match="configuration"):
        NoLaunch(**options, slot_limit=17)
    first = NoLaunch(**options)
    assert first.slot_limit == 16
    for i in range(1, 17):
        assert int(claim(first.directory, 16).name) == i
    with pytest.raises(ModelError, match="budget"):
        await NoLaunch(**options).generate(Request("test", "offline", "{}", {}, 10))


@pytest.mark.parametrize("action", ["withdraw", "correct"])
async def test_withdrawal_blocks_factual_history_and_old_index(action):
    from dataclasses import replace

    from agentx._evidence_example import SECOND, example_reader, fake
    from agentx.evidence.records import Event, Review
    from agentx.evidence.service import EvidenceService
    from agentx.evidence.store import Journal
    from agentx.research.demo import example_inputs
    from agentx.research.service import Research

    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        async with sessions.kw["bind"].begin() as tx:
            await tx.run_sync(evidence.create_all)
            await tx.run_sync(research.create_all)
        reader = example_reader()
        initial = example_inputs(reader)
        evidence_service = EvidenceService(reader, Journal(sessions), fake(), obs)
        await evidence_service.register(initial.reviews[0])
        source = Sources(CASE, Research(sessions, obs), studies=(initial,))
        memory = Memory(SQLStore(sessions), source, obs, OWNER)
        with pytest.raises(PermissionError):
            await source.pin("factual", "7:orders", 1)
        ref = await source.pin("factual", "7:inventory", 1)
        slot = Slot(kind="factual", topic="库存")
        cmd = command("register", slot=slot, refs=(ref,))
        await memory.write(cmd)
        assert not (await memory.recall(Query(scene="复盘", subject="其他行业"))).hits
        assert (await memory.recall(Query(scene="复盘", subject="包装行业"))).hits
        async with sessions.begin() as tx:
            payload = await tx.scalar(sa.text("SELECT payload FROM memory_events"))
            assert "行业库存同比" not in payload
        related = None
        if action == "correct":
            old = reader._sources["inventory"]
            related = "rev2"
            reader._sources[related] = old.model_copy(
                update={
                    "revision": 2,
                    "ref": related,
                    "snapshot": "sector-v2",
                    "published_at": SECOND,
                    "fact": old.fact.model_copy(update={"value": "8"}),
                }
            )
        latest = Review(
            research=7,
            run=11,
            as_of=SECOND,
            topic="撤回过期观测",
            incoming=(related,) if related else (),
            events=(
                Event(target="inventory", action=action, related=related, reason="来源变化"),
            ),
        )
        await evidence_service.register(latest)
        full = replace(initial, reviews=(*initial.reviews, latest), readers=(reader, reader))
        updated = Sources(CASE, Research(sessions, obs), studies=(full,))
        app = Memory(
            SQLStore(sessions),
            updated,
            obs,
            OWNER,
        )
        for service in (app, memory):
            assert not (await service.recall(TASK)).hits
            with pytest.raises(PermissionError):
                await service.history(slot)
            with pytest.raises(PermissionError):
                await service.write(cmd)
        if action == "correct":
            new = await updated.pin("factual", "7:rev2", 2)
            await app.write(command("register", 1, slot=slot, refs=(new,)))
            (hit,) = (await app.recall(TASK)).hits
            assert "库存同比 8" in hit.projection and hit.refs == (new,)
            with pytest.raises(Conflict):
                await app.write(command("register", 2, slot=slot, refs=(ref,)))


async def test_late_model_result_never_wins_over_new_revision(case):
    memory, sources, *_ = case
    item = await create(memory, sources)

    class DuringUpdate(FakeModel):
        async def generate(self, request):
            await memory.write(command("invalidate", 2))
            return await super().generate(request)

    later = command("consolidate", 2, refs=item.refs)
    with pytest.raises(Conflict):
        await memory.write(later, DuringUpdate(scripted))
    assert (await memory.history(SLOT))[-1].status == "invalid"
    assert len(await memory.call(later.key)) == 2
    assert not (await memory.recall(TASK)).hits
    with pytest.raises(Conflict):
        await memory.write(later, DuringUpdate(scripted), confirmed_rollback=True)


async def test_erasure_fences_pending_call(case):
    memory, sources, *_ = case

    class Late(FakeModel):
        async def generate(self, request):
            await memory.erase(SLOT, confirmed=True)
            return await super().generate(request)

    cmd = command("extract", refs=(await sources.pin("note", "guide", 1),))
    with pytest.raises(PermissionError):
        await memory.write(cmd, Late(scripted))
    assert not await memory.call(cmd.key)
    assert not await memory.history(SLOT)


async def test_model_free_cannot_slip_past_live_reservation(case):
    memory, sources, *_ = case
    pin = await sources.pin("note", "guide", 1)
    other = SLOT.model_copy(update={"topic": "独立用途"})

    class OtherAction(FakeModel):
        async def generate(self, request):
            with pytest.raises(Conflict):
                await memory.write(
                    command("propose", slot=other, key="same", refs=(pin,), content=LESSON)
                )
            return await super().generate(request)

    await memory.write(command("extract", key="same", refs=(pin,)), OtherAction(scripted))
    assert not await memory.history(other)
    assert len(await memory.history(SLOT)) == 1


@pytest.mark.parametrize("when", ["pending", "accepted"])
async def test_withdrawal_window(when):
    from memory_checks import withdrawal_window

    async with disposable() as sessions:
        async with sessions.kw["bind"].begin() as tx:
            await tx.run_sync(evidence.create_all)
            await tx.run_sync(research.create_all)
        await withdrawal_window(sessions, when=when)


async def test_erasure_before_dispatch_must_send_nothing(case):
    memory, sources, store, obs = case
    await create(memory, sources)
    sent = []

    class Erase(SQLStore):
        async def record(self, call, guard):
            await super().record(call, guard)
            if call.attempt.outcome == "pending":
                await memory.erase(SLOT, confirmed=True)
                assert not await memory.history(SLOT)

    def answer(req):
        sent.append(req)
        return scripted(req)

    actor = Memory(Erase(store._sessions), sources, obs, OWNER)
    with pytest.raises(PermissionError):
        await actor.write(command("forget", 2), FakeModel(answer))
    assert not sent
    assert not await memory.call("forget-2")


async def test_revoked_conflict_can_be_invalidated_without_seeing_it(case):
    memory, sources, store, obs = case
    item = await create(memory, sources)
    pin = await sources.pin("note", "index", 1)
    await memory.write(command("consolidate", 2, refs=(pin,)), FakeModel(scripted))
    sources.revoked.add("index")
    assert not await memory.pending() and not (await memory.recall(TASK)).hits
    with pytest.raises(PermissionError):
        await memory.write(command("reject", 3))
    with pytest.raises(PermissionError):
        await memory.write(command("approve", 3, content=LESSON))
    blind = command("invalidate", 3)
    editor = Memory(store, sources, obs, OWNER.model_copy(update={"role": "editor"}))
    with pytest.raises(PermissionError):
        await editor.write(blind)
    assert await memory.version(SLOT) == 3
    with pytest.raises(PermissionError):
        await editor.version(SLOT)
    with pytest.raises(Conflict):
        await memory.write(command("invalidate", 2))
    result = await memory.write(blind)
    assert result.event.status == "invalid" and not result.event.content
    assert not result.event.inputs and not result.event.refs
    assert pin.binding not in result.model_dump_json()
    assert REVISION.text not in result.model_dump_json()
    assert (await memory.write(blind)).duplicate
    assert not (await memory.recall(TASK)).hits
    await memory.write(command("propose", 4, refs=item.refs, content=LESSON))
    assert not (await memory.recall(TASK)).hits
    await memory.write(command("approve", 5))
    assert (await memory.recall(TASK)).hits[0].content == LESSON
    assert (await memory.history(SLOT, version=6))[0].content == LESSON
    assert (await memory.history(SLOT, version=2))[0].content == LESSON
    with pytest.raises(PermissionError):
        await memory.history(SLOT, version=3)
    with pytest.raises(PermissionError):
        await memory.history(SLOT)
