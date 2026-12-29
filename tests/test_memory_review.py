"""Memory regression cases. All readers, evidence and models use synthetic inputs."""

from contextlib import asynccontextmanager
from dataclasses import replace
from io import StringIO

import pytest
from memory_checks import command

from agentx._evidence_example import SECOND, example_reader, fake
from agentx.evidence.records import Event, Review
from agentx.evidence.schema_v1 import metadata as evidence
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Journal
from agentx.llm import FakeModel
from agentx.memory import Conflict, Memory, Query, Slot
from agentx.memory_demo import CASE, LESSON, OWNER, SLOT, disposable, scripted
from agentx.memory_sources import Note, Sources
from agentx.memory_sql import SQLStore
from agentx.observability import Observability
from agentx.research.demo import example_inputs, example_proposal
from agentx.research.schema_v1 import metadata as research
from agentx.research.service import Research

pytestmark = pytest.mark.asyncio
STYLE = Slot(kind="identity", topic="详略")
STUDY = Query(scene="文档复核")


@asynccontextmanager
async def study():
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        async with sessions.kw["bind"].begin() as tx:
            await tx.run_sync(evidence.create_all)
            await tx.run_sync(research.create_all)
        reader = example_reader()
        initial = example_inputs(reader)
        registry = EvidenceService(reader, Journal(sessions), fake(), obs)
        app = Research(sessions, obs)
        await registry.register(initial.reviews[0])
        await app.update(initial, FakeModel(example_proposal))

        def bind(inputs, *, notes=(), adapter=Sources, ranker=None):
            sources = adapter(CASE, app, studies=(inputs,), notes=notes)
            return Memory(SQLStore(sessions), sources, obs, OWNER, ranker=ranker), sources

        yield bind, initial, reader, registry, app


async def test_current_and_historical_projection_must_qualify_before_scoring():
    seen = []

    class Local:
        name = "embedding-v1"

        def score(self, question, docs):
            seen.extend(docs)
            return (1.0,) * len(docs)

    async with study() as (bind, first, reader, registry, app):
        slot = Slot(kind="research", topic="复查")
        query = Query(scene="文档复核", question="what changed?")
        old, sources = bind(first, ranker=Local())
        pin = await sources.pin("research", "7", 1)
        await old.write(command("register", slot=slot, refs=(pin,)))
        wrong = query.model_copy(update={"subject": "无关对象"})
        assert not (await old.recall(wrong)).hits and not seen
        active = (await old.recall(query)).hits[0]
        assert active.projection == seen[0].text and not active.historical
        both = example_inputs(reader, second=True)
        await registry.register(both.reviews[-1])
        await app.update(both, FakeModel(example_proposal))
        assert not (await old.recall(query)).hits
        current, sources = bind(both, ranker=Local())
        assert not (await current.recall(query)).hits and len(seen) == 1
        retrospective = query.model_copy(update={"historical": True})
        historical = (await current.recall(retrospective)).hits[0]
        assert historical.historical and historical.projection == seen[1].text != seen[0].text
        sources.revoked.add("7")
        assert not (await current.recall(retrospective)).hits and len(seen) == 2


async def test_historical_experience_has_explicit_recovery():
    async with study() as (bind, first, reader, registry, app):
        start, sources = bind(first)
        ref = await sources.pin("research", "7", 1)
        await start.write(command("propose", content=LESSON, refs=(ref,)))
        await start.write(command("approve", 1))
        both = example_inputs(reader, second=True)
        await registry.register(both.reviews[-1])
        await app.update(both, FakeModel(example_proposal))
        memory, sources = bind(both)
        assert not (await memory.recall(STUDY)).hits
        result = await memory.write(command("invalidate", 2))
        assert result.event.status == "invalid" and result.event.content is None
        after = await sources.pin("research", "7", 2)
        await memory.write(command("propose", 3, content=LESSON, refs=(after,)))
        assert not (await memory.recall(STUDY)).hits
        await memory.write(command("approve", 4))
        assert (await memory.recall(STUDY)).hits[0].refs == (after,)
        assert (await memory.history(SLOT))[1].refs == (ref,)


@pytest.mark.parametrize("action", ["propose", "extract"])
@pytest.mark.parametrize(
    "kind,key,retrospective",
    [
        ("research", "7", True),
        ("hypothesis", "7:H2", True),
        ("research", "7", False),
        ("hypothesis", "7:H2", False),
        ("factual", "7:inventory", False),
    ],
)
async def test_business_source_cannot_become_identity(action, kind, key, retrospective):
    async with study() as (bind, first, *_):
        memory, sources = bind(first)
        ref = await sources.pin(kind, key, 1, retrospective=retrospective)
        sent = []

        def answer(req):
            sent.append(req)
            return scripted(req) | {"kind": "identity"}

        cmd = command(
            action, slot=STYLE, refs=(ref,), content=LESSON if action == "propose" else None
        )
        with pytest.raises(PermissionError):
            await memory.write(cmd, FakeModel(answer) if action == "extract" else None)
        assert not sent and not await memory.history(STYLE)
        assert not await memory.call(cmd.key)


async def test_fact_correction_chain_skips_superseded_intermediate():
    async with study() as (bind, first, reader, registry, app):
        memory, sources = bind(first)
        slot = Slot(kind="factual", topic="库存")
        ref = await sources.pin("factual", "7:inventory", 1)
        await memory.write(command("register", slot=slot, refs=(ref,)))
        original = reader._sources["inventory"]
        reader._sources["unrelated"] = original.model_copy(
            update={
                "ref": "unrelated",
                "origin": "other-origin",
                "slot": "other-slot",
                "snapshot": "other",
            }
        )
        old = original.ref
        inputs = first
        for version in (2, 3):
            new = f"inventory{version}"
            reader._sources[new] = original.model_copy(
                update={
                    "revision": version,
                    "ref": new,
                    "snapshot": f"s-{version}",
                    "published_at": SECOND,
                    "fact": original.fact.model_copy(update={"value": str(version)}),
                }
            )
            req = Review(
                research=7,
                run=version + 10,
                as_of=SECOND,
                topic="修订",
                incoming=(new, "unrelated") if version == 3 else (new,),
                events=(Event(target=old, action="correct", related=new, reason="调整"),),
            )
            await registry.register(req)
            inputs = replace(
                inputs, reviews=(*inputs.reviews, req), readers=(*inputs.readers, reader)
            )
            old = new
        current, sources = bind(inputs)
        with pytest.raises(PermissionError):
            await sources.pin("factual", "7:inventory2", 2)
        other = await sources.pin("factual", "7:unrelated", 3)
        with pytest.raises(Conflict, match="no authoritative replacement"):
            await current.write(command("register", 1, key="wrong", slot=slot, refs=(other,)))
        last = await sources.pin("factual", "7:inventory3", 3)
        await current.write(command("register", 1, slot=slot, refs=(last,)))
        assert (await current.recall(STUDY)).hits[0].refs == (last,)


async def test_older_declaration_cannot_revert_same_source_with_fresh_command_key():
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        notes = []

        async def issue(version):
            notes.append(
                Note(
                    key="preference",
                    version=version,
                    text=f"偏好第{version}版",
                    kind="declaration",
                )
            )
            sources = Sources(CASE, notes=tuple(notes))
            ref = await sources.pin("note", "preference", version)
            application = Memory(SQLStore(sessions), sources, obs, OWNER)
            await application.write(command("declare", version - 1, slot=STYLE, refs=(ref,)))
            return application, ref

        old, ref = await issue(1)
        current, active = await issue(2)
        with pytest.raises(Conflict):
            await old.write(command("declare", 2, key="rollback", slot=STYLE, refs=(ref,)))
        assert not (await old.recall(STUDY)).hits
        assert (await current.recall(STUDY)).hits[0].refs == (active,)
        latest, new = await issue(3)
        assert (await latest.recall(STUDY)).hits[0].refs == (new,)


async def test_same_revision_cannot_rewrite_confirmed_declaration():
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        for i, text in enumerate(("详细", "简短")):
            note = Note(key="same", version=1, text=text, kind="declaration")
            source = Sources(CASE, notes=(note,))
            memory = Memory(SQLStore(sessions), source, obs, OWNER)
            cmd = command("declare", i, slot=STYLE, refs=(await source.pin("note", "same", 1),))
            if not i:
                await memory.write(cmd)
            else:
                with pytest.raises(Conflict):
                    await memory.write(cmd)


@pytest.mark.parametrize("action", ["invalidate", "archive"])
async def test_owner_can_replace_retired_protected_lesson_but_not_publish_unreviewed(action):
    from agentx.memory_demo import NOTES, REVISION

    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        sources = Sources(CASE, notes=NOTES)
        store = SQLStore(sessions)
        memory = Memory(store, sources, obs, OWNER)
        reviewer = Memory(store, sources, obs, OWNER.model_copy(update={"role": "reviewer"}))
        pin = await sources.pin("note", "guide", 1)
        await memory.write(command("propose", content=LESSON, refs=(pin,)))
        await memory.write(command("approve", 1, protect=True))
        await memory.write(command(action, 2))
        assert not (await memory.recall(STUDY)).hits
        fresh = await sources.pin("note", "index", 1)
        sources.revoked.add("guide")
        edit = command("propose", 3, content=REVISION, refs=(fresh,))
        with pytest.raises(PermissionError):
            await reviewer.write(edit)
        with pytest.raises(Conflict):
            await memory.write(command("extract", 3, refs=(fresh,)), FakeModel(scripted))
        proposal = await memory.write(edit)
        assert proposal.event.status == "pending" and proposal.event.protected
        assert not (await memory.recall(STUDY)).hits
        with pytest.raises(PermissionError):
            await reviewer.write(command("approve", 4))
        confirmed = await memory.write(command("approve", 4))
        assert confirmed.event.protected and confirmed.event.content == REVISION
        assert (await memory.recall(STUDY)).hits[0].refs == (fresh,)


async def test_exclude_by_metadata_then_verify_only_relevant_sources():
    async with study() as (bind, first, reader, registry, app):
        memory, sources = bind(first)
        pin = await sources.pin("research", "7", 1)
        slot = Slot(kind="research", topic="私有主题", scene="研究")
        await memory.write(command("register", slot=slot, refs=(pin,)))
        checks = []
        read = app.read

        async def count(*args):
            checks.append(1)
            return await read(*args)

        app.read = count
        for query in [
            STUDY,
            Query(scene="研究", kinds=("experience",)),
            Query(scene="研究", topics=("其他主题",)),
        ]:
            answer = await memory.recall(query)
            assert not answer.hits and not checks and "私有主题" not in answer.model_dump_json()
        for count in (1, 2):
            assert (await memory.recall(Query(scene="研究"))).hits
            assert len(checks) == count


async def test_current_preference_added_while_reading_rejects_outdated_snapshot():
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        notes = (
            Note(key="general", version=1, text="通用", kind="declaration"),
            Note(key="specific", version=1, text="例外", kind="declaration"),
        )
        store = SQLStore(sessions)
        sources = Sources(CASE, notes=notes)
        writer = Memory(store, sources, obs, OWNER)
        general, specific = [await sources.pin("note", n.key, 1) for n in notes]
        await writer.write(command("declare", slot=STYLE, refs=(general,)))
        scoped = STYLE.model_copy(update={"scene": "文档复核"})

        class Interrupt(Sources):
            async def resolve(self, *args, **kwargs):
                proof = await super().resolve(*args, **kwargs)
                await writer.write(command("declare", slot=scoped, refs=(specific,), key="new"))
                return proof

        query = Memory(store, Interrupt(CASE, notes=notes), obs, OWNER)
        with pytest.raises(Conflict):
            await query.recall(STUDY)
        assert (await writer.recall(STUDY)).hits[0].slot == scoped


async def test_historical_specific_preference_does_not_release_global_preference():
    class Legacy(Sources):
        # An external authority may allow this purpose and later mark the basis historical.
        async def resolve(self, *args, **kwargs):
            return replace(await super().resolve(*args, **kwargs), allowed_kinds=None)

    async with study() as (bind, first, reader, registry, app):
        general = Note(
            key="general", version=1, kind="declaration", share=True, text="一般简答"
        )
        specific = STYLE.model_copy(update={"scene": "研究"})
        query = Query(scene="研究")
        old, sources = bind(first, notes=(general,), adapter=Legacy)
        declaration = await sources.pin("note", general.key, 1)
        basis = await sources.pin("research", "7", 1)
        await old.write(command("declare", slot=STYLE, refs=(declaration,)))
        await old.write(
            command(
                "propose",
                slot=specific,
                refs=(basis,),
                content=LESSON.model_copy(update={"text": "研究时详述"}),
            )
        )
        await old.write(command("approve", 1, slot=specific))
        assert (await old.recall(query, share=True)).hits[0].slot == specific
        both = example_inputs(reader, second=True)
        await registry.register(both.reviews[-1])
        await app.update(both, FakeModel(example_proposal))
        assert not (await old.recall(query, share=True)).hits
        current, _ = bind(both, notes=(general,), adapter=Legacy)
        result = await current.recall(query, share=True)
        assert "source_history" in {e.reason for e in result.excluded}
        assert not result.hits and all(e.slot is None for e in result.excluded)
        assert not (await current.recall(query)).hits
        assert (await current.recall(Query(scene="聊天"), share=True)).hits[0].slot == STYLE
        strict, _ = bind(both, notes=(general,))
        assert not (await strict.recall(query, share=True)).hits
        with pytest.raises(PermissionError):
            await strict.history(specific)
