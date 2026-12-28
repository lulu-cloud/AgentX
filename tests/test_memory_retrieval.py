"""P2-06. Every query has an exact expected set. Everything outside it is forbidden."""

from datetime import UTC, datetime, timedelta
from io import StringIO
from statistics import median

import pytest
from memory_checks import command
from pydantic import ValidationError

from agentx.llm import FakeModel
from agentx.memory import Conflict, Memory, Query, Slot
from agentx.memory_demo import CASE, LESSON, NOTES, OWNER, REVISION, SLOT, disposable, scripted
from agentx.memory_sources import Note, Sources
from agentx.memory_sql import SQLStore
from agentx.observability import Observability

pytestmark = pytest.mark.asyncio
NOW = datetime(2026, 12, 20, tzinfo=UTC)
SHORT = Slot(kind="identity", topic="详略")
LONG = SHORT.model_copy(update={"scene": "学习"})
SIMPLE = Note(key="short", version=1, text="日常回答请简明。", kind="declaration", share=True)
DETAIL = Note(key="long", version=1, text="学习时请详细说明。", kind="declaration", share=True)
TEMP = Note(key="temporary", version=1, text="本次请详细说明。", kind="temporary", share=True)


async def test_identity_user_changes_and_protection():
    sources = Sources(CASE, notes=(SIMPLE, DETAIL, TEMP, *NOTES))
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        store = SQLStore(sessions)
        app = Memory(store, sources, obs, OWNER)
        with pytest.raises(PermissionError):
            await sources.pin("note", TEMP.key, 1)
        invalid = await sources.pin("note", "guide", 1)
        with pytest.raises(PermissionError):
            await app.write(command("declare", slot=SHORT, refs=(invalid,)))
        brief = await sources.pin("note", "short", 1)
        detailed = await sources.pin("note", "long", 1)
        await app.write(command("declare", slot=SHORT, refs=(brief,)))
        forget = await app.write(command("forget", 1, slot=SHORT), FakeModel(scripted))
        assert forget.event.status == "active" and forget.event.decision == "suggest_archive"
        with pytest.raises(Conflict):
            await app.write(command("propose", 2, slot=SHORT, refs=(invalid,), content=LESSON))
        reviewer = Memory(store, sources, obs, OWNER.model_copy(update={"role": "reviewer"}))
        with pytest.raises(PermissionError):
            await reviewer.write(command("invalidate", 2, slot=SHORT))
        await app.write(command("declare", 2, slot=SHORT, refs=(detailed,)))
        assert (await app.recall(Query(scene="聊天"))).hits[0].content.text == DETAIL.text
        await app.write(command("invalidate", 3, slot=SHORT))
        assert not (await app.recall(Query(scene="聊天"))).hits
        assert (await app.history(SHORT))[0].content.text == SIMPLE.text
        with pytest.raises(PermissionError):
            await reviewer.write(command("declare", slot=LONG, refs=(detailed,), key="shadow"))


async def test_model_identity_only_owner_may_confirm():
    sources = Sources(CASE, notes=NOTES)
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        store = SQLStore(sessions)
        app = Memory(store, sources, obs, OWNER)
        reviewer = Memory(store, sources, obs, OWNER.model_copy(update={"role": "reviewer"}))
        pin = await sources.pin("note", "guide", 1)
        model = FakeModel(lambda r: scripted(r) | {"kind": "identity"})
        proposal = await reviewer.write(command("extract", slot=SHORT, refs=(pin,)), model)
        assert proposal.event.status == "pending"
        assert not (await app.recall(Query(scene="聊天"))).hits
        approve = command("approve", 1, slot=SHORT)
        with pytest.raises(PermissionError):
            await reviewer.write(approve)
        assert (await app.write(approve)).event.protected


async def test_scope_pin_and_request_cannot_be_rebound():
    sources = Sources(CASE, notes=NOTES)
    pin = await sources.pin("note", "guide", 1)
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        store = SQLStore(sessions)
        other = CASE.model_copy(update={"app": "another"})
        who = OWNER.model_copy(update={"scope": other})
        with pytest.raises(PermissionError):
            await Memory(store, sources, obs, who).recall(Query(scene="测试"))
        app = Memory(store, Sources(other, notes=NOTES), obs, who)
        with pytest.raises(PermissionError):
            await app.write(command("propose", content=LESSON, refs=(pin,)))
        with pytest.raises(ValidationError):
            await sources.pin("note", "guide", True)
        with pytest.raises(ValidationError):
            await app.recall(Query(scene="测试").model_copy(update={"historical": "false"}))


async def test_retrieval_set():
    sources = Sources(CASE, notes=(*NOTES, SIMPLE, DETAIL))
    elapsed = []
    clock = NOW
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        store = SQLStore(sessions)
        app = Memory(store, sources, obs, OWNER, clock=lambda: clock)
        note = await sources.pin("note", "guide", 1)
        for slot, origin in [(SHORT, SIMPLE), (LONG, DETAIL)]:
            pin = await sources.pin("note", origin.key, 1)
            await app.write(command("declare", key=origin.key, slot=slot, refs=(pin,)))

        states = (
            "current",
            "unreviewed",
            "conflict",
            "archived",
            "rejected",
            "invalid",
            "expired",
            "future",
            "subject",
            "updated",
        )
        slots = {}
        for state in states:
            params = {"topic": state}
            if state == "expired":
                params.update(until=NOW)
            elif state == "future":
                params.update(since=NOW + timedelta(days=1))
            elif state == "subject":
                params.update(subject="手册甲")
            slot = slots[state] = SLOT.model_copy(update=params)
            await app.write(
                command("propose", key=state, slot=slot, content=LESSON, refs=(note,))
            )
            if state == "unreviewed":
                continue
            op = "reject" if state == "rejected" else "approve"
            await app.write(command(op, 1, key=state + "-review", slot=slot))
            if state == "conflict":
                await app.write(
                    command(
                        "propose",
                        2,
                        key="conflict-2",
                        slot=slot,
                        content=REVISION,
                        refs=(note,),
                    )
                )
            if state in {"archived", "invalid"}:
                action = "archive" if state == "archived" else "invalidate"
                await app.write(command(action, 2, key=state + "-2", slot=slot))

        clock += timedelta(hours=1)
        await app.write(
            command(
                "propose",
                2,
                key="update",
                slot=slots["updated"],
                refs=(note,),
                content=REVISION,
            )
        )
        await app.write(
            command("approve", 3, key="edit", slot=slots["updated"], content=REVISION)
        )

        async def check(query, expected, service=app):
            response = await service.recall(query)
            elapsed.append(response.elapsed_ms)
            got = {(h.slot.topic, h.version, h.slot.scene) for h in response.hits}
            assert got == set(expected) and len(response.hits) == len(expected)
            assert response.bytes == len(response.context.encode()) <= query.max_bytes
            return response

        def docs(**kwargs):
            return Query(scene="文档复核", kinds=("experience",), **kwargs)

        current = ("current", 2, "文档复核")
        updated = ("updated", 4, "文档复核")
        everyday = ("详略", 1, None)
        learning = ("详略", 1, "学习")
        result = await check(docs(), [current, updated])
        assert all(h.simulation for h in result.hits)
        assert {e.reason for e in result.excluded} >= {
            "outside_time",
            "subject",
            "invalid",
            "archived",
            "conflict",
            "pending",
            "rejected",
        }
        assert next(h for h in result.hits if h.version == 4).content == REVISION
        await check(docs(subject="手册甲"), [current, updated, ("subject", 2, "文档复核")])
        await check(docs(subject="手册乙"), [current, updated])
        await check(docs(question="怎样核实目录？"), [updated])
        await check(docs(question="海上航运保险"), [])
        await check(docs(topics=("updated",), as_of=NOW), [])
        old = await check(
            docs(topics=("updated",), as_of=NOW, historical=True), [("updated", 2, "文档复核")]
        )
        assert old.hits[0].historical and old.hits[0].content == LESSON
        await check(Query(scene="学习"), [learning])
        await check(Query(scene="聊天"), [everyday])
        await check(Query(scene="文档复核", per_kind={"experience": 0}), [everyday])
        await check(docs(limit=0), [])
        hit = await check(docs(topics=("current",)), [current])
        await check(docs(topics=("current",), max_bytes=hit.bytes), [current])
        trimmed = await check(docs(topics=("current",), max_bytes=hit.bytes - 1), [])
        assert "byte_budget" in {e.reason for e in trimmed.excluded}
        await check(docs(max_bytes=2), [])
        for field in ("user", "app", "space", "grant", "simulation"):
            scope = CASE.model_copy(
                update={field: False if field == "simulation" else "different"}
            )
            other = Memory(
                store,
                Sources(scope, notes=NOTES),
                obs,
                OWNER.model_copy(update={"scope": scope}),
            )
            denied = await check(Query(scene="文档复核"), [], other)
            assert not denied.excluded and not await other.history(slots["current"])
        sources.revoked.add("guide")
        blocked = await check(docs(), [])
        assert all(e.slot is None for e in blocked.excluded if e.reason == "denied")
    print(
        f"合成检索 {len(elapsed)} 组精确命中集合一致 · 中位耗时 {median(elapsed):.3f} ms"
        " · 未调用模型 · Token 0"
    )


async def test_ambiguous_overlapping_scope_not_auto_merged():
    sources = Sources(CASE, notes=(SIMPLE, DETAIL))
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        memory = Memory(SQLStore(sessions), sources, obs, OWNER, clock=lambda: NOW)
        for idx, n in enumerate((SIMPLE, DETAIL)):
            slot = SHORT.model_copy(update={"since": NOW - timedelta(days=idx + 1)})
            ref = await sources.pin("note", n.key, 1)
            await memory.write(command("declare", key=n.key, slot=slot, refs=(ref,)))
        result = await memory.recall(Query(scene="聊天"))
        assert not result.hits and [r.reason for r in result.excluded] == ["scope_conflict"] * 2


async def test_as_of_does_not_restore_expired_default_or_make_old_use_current():
    clock = NOW
    slot = SHORT.model_copy(update={"until": NOW + timedelta(hours=1)})
    sources = Sources(CASE, notes=(SIMPLE,))
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        memory = Memory(SQLStore(sessions), sources, obs, OWNER, clock=lambda: clock)
        ref = await sources.pin("note", SIMPLE.key, 1)
        await memory.write(command("declare", slot=slot, refs=(ref,)))
        clock += timedelta(days=1)
        assert not (await memory.recall(Query(scene="聊天", as_of=NOW))).hits
        authorized = await memory.recall(Query(scene="聊天", as_of=NOW, historical=True))
        assert authorized.hits[0].historical
        with pytest.raises(Conflict):
            await memory.write(command("use", 1, slot=slot))


async def test_reopening_topic_never_sends_archived_text_to_extractor():
    sources = Sources(CASE, notes=NOTES)
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        memory = Memory(SQLStore(sessions), sources, obs, OWNER)
        refs = [await sources.pin("note", n.key, 1) for n in NOTES]
        await memory.write(command("propose", content=LESSON, refs=(refs[0],)))
        await memory.write(command("approve", 1))
        await memory.write(command("archive", 2))
        sent = []

        def record(req):
            sent.append(req.data)
            return dict(kind="none", content=None, reason="无新经验", risk="材料有限")

        same_topic = command("extract", 3, refs=(refs[1],))
        skipped = await memory.write(same_topic, FakeModel(record))
        assert len(sent) == 1 and LESSON.text not in sent[0]
        assert skipped.event.content is None and skipped.event.refs == (refs[1],)
        assert not (await memory.recall(Query(scene="文档复核"))).hits


async def test_disallowed_specific_preference_cannot_expose_or_revert_to_global():
    private = DETAIL.model_copy(update={"share": False})
    sources = Sources(CASE, notes=(SIMPLE, private))
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        memory = Memory(SQLStore(sessions), sources, obs, OWNER)
        for slot, origin in ((SHORT, SIMPLE), (LONG, private)):
            ref = await sources.pin("note", origin.key, 1)
            await memory.write(command("declare", key=origin.key, slot=slot, refs=(ref,)))
        study = Query(scene="学习")
        assert (await memory.recall(study)).hits[0].slot == LONG
        hidden = await memory.recall(study, share=True)
        assert hidden.context == "[]" and private.text not in hidden.model_dump_json()
        assert all(e.slot is None for e in hidden.excluded)
        assert (await memory.recall(Query(scene="聊天"), share=True)).hits[0].slot == SHORT


async def test_superseded_exception_blocks_wrong_general_preference():
    brief = SIMPLE.model_copy(update={"key": "shorter", "text": "学习时尽量简短。"})
    sources = Sources(CASE, notes=(SIMPLE, DETAIL, brief))
    clock = NOW
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        memory = Memory(SQLStore(sessions), sources, obs, OWNER, clock=lambda: clock)
        for slot, n, expected in ((SHORT, DETAIL, 0), (LONG, SIMPLE, 0), (LONG, brief, 1)):
            if expected:
                clock += timedelta(hours=1)
            ref = await sources.pin("note", n.key, 1)
            await memory.write(command("declare", expected, key=n.key, slot=slot, refs=(ref,)))
        then = Query(scene="学习", as_of=NOW)
        assert not (await memory.recall(then)).hits
        assert not (await memory.recall(then, share=True)).hits
        (old,) = (await memory.recall(then.model_copy(update={"historical": True}))).hits
        assert old.historical and old.content.text == SIMPLE.text
        assert (await memory.recall(Query(scene="学习"))).hits[0].content.text == brief.text
        assert (await memory.recall(Query(scene="聊天"))).hits[0].content.text == DETAIL.text
