"""Small synthetic contract checks. No model downloads, vector index or benchmark fixtures."""

import asyncio
import json
import math
from datetime import UTC, datetime, timedelta
from io import StringIO

import pytest
from memory_checks import command

from agentx.llm import FakeModel, encode
from agentx.memory import Conflict, Memory, Query, Slot
from agentx.memory.ranking import BM25, DEFAULT_RANKER, Baseline, Document, evaluate
from agentx.memory_demo import CASE, LESSON, NOTES, OWNER, SLOT, disposable, scripted
from agentx.memory_sources import Note, Sources
from agentx.memory_sql import SQLStore
from agentx.observability import MemoryExporter, Observability

NOW = datetime(2026, 12, 28, tzinfo=UTC)
EARLIER = NOW - timedelta(seconds=1)
QUERY = Query(scene=SLOT.scene, question="how to troubleshoot?")
DOC = Document("QA", "Atlas", "状态灯", "电池故障")


def test_baseline_distinct_words_and_bigrams_even_across_the_old_field_boundary():
    question = "QA QA q Atlas 状态灯电池"
    assert Baseline().explain(question, (DOC,)) == (
        {"qa": 1.0, "状态": 1.0, "态灯": 1.0, "灯电": 1.0, "电池": 1.0},
    )
    assert Baseline().score(question, (DOC,)) == (5.0,)
    assert Baseline().score("atlas", (DOC,)) == (None,)


def test_bm25_mixed_input_fields_and_no_field_boundary_pseudoword():
    doc = Document("设备ＸＹ", "Atlas", "如何核实 ０１０２", "仅限现场")
    question = "请问如何 核实 xy ATLAS 0102 仅限现场 what"
    model = BM25()
    (row,) = model.explain(question, (doc,))
    assert set(row) == {
        "核实",
        "xy",
        "atlas",
        "0102",
        "仅限",
        "限现",
        "现场",
        "仅限现",
        "限现场",
    }
    assert row["xy"] == pytest.approx(2.2 * 2 / 3.2)
    assert row["atlas"] == row["核实"] == 1.0
    assert model.score(question, (doc,)) == (sum(row.values()),)
    assert model.score("灯电", (DOC,)) == (None,)
    assert model.score("请问 how", (doc,)) == (None,)
    assert model.score("电池", ()) == ()


def test_bm25_idf_saturation_length_and_floor_before_budget():
    docs = (Document("", None, "LED red red", ""), Document("", None, "LED", ""))
    rows = BM25().explain("RED led RED", docs)
    frequent = math.log(3 / 2.5) / math.log(3 / 1.5)
    saturation = 1.2 * (0.25 + 0.75 * 3 / 2)
    assert rows[0]["led"] == pytest.approx(frequent * 2.2 / (1 + saturation))
    assert rows[0]["red"] == pytest.approx(2.2 * 2 / (2 + saturation))
    assert rows[0]["led"] < rows[1]["led"] < rows[0]["red"]
    floor = sum(rows[0].values())
    assert BM25(min_score=floor).score("led red", docs) == (floor, None)
    assert BM25(min_score=floor + 1).explain("led red", docs) == rows
    for invalid in (True, -1.0, float("nan"), float("inf"), "1"):
        with pytest.raises(ValueError):
            BM25(min_score=invalid)


class Local:
    name = "embedding-v1"

    def __init__(self, score):
        self.score = score


@pytest.mark.parametrize(
    "bad", [(), (1,), [1.0], (True,), (0.9, 0.1), (float("nan"),), (float("-inf"),)]
)
def test_invalid_batch_falls_back_as_a_whole(bad):
    assert evaluate(Local(lambda *_: bad), "Atlas", (DOC,)) == (
        "bm25-v1",
        (1.0,),
        "invalid_scores",
    )


def test_unregistered_scorer_is_never_called_and_cancellation_propagates():
    def interrupt(*args):
        raise asyncio.CancelledError

    model = Local(interrupt)
    with pytest.raises(asyncio.CancelledError):
        evaluate(model, "Atlas", (DOC,))
    model.name = "unapproved name"
    assert evaluate(model, "Atlas", (DOC,)) == ("bm25-v1", (1.0,), "unknown_ranker")


def test_authorization_denial_never_downgrades():
    def denied(*args):
        raise PermissionError("sensitive detail")

    with pytest.raises(PermissionError, match="^memory scoring denied$"):
        evaluate(Local(denied), "QA", (DOC,))


@pytest.mark.parametrize("external", [False, True])
def test_bm25_failure_reaches_baseline_once_then_stops(monkeypatch, external):
    attempts = []

    def unavailable(*args):
        attempts.append("external")
        raise ImportError

    def broken(*args):
        attempts.append("bm25")
        raise RuntimeError("internal detail")

    def invalid(*args):
        attempts.append("baseline")
        return (float("nan"),)

    ranker = Local(unavailable) if external else BM25(min_score=0.6)
    expected = ["external", "bm25"] if external else ["bm25"]
    monkeypatch.setattr(BM25, "score", broken)
    assert evaluate(ranker, "QA", (DOC,)) == ("baseline-v1", (1.0,), "scoring_error")
    assert attempts == expected
    attempts.clear()
    monkeypatch.setattr(Baseline, "score", invalid)
    with pytest.raises(RuntimeError, match="no local memory scorer"):
        evaluate(ranker, "QA", (DOC,))
    assert attempts == [*expected, "baseline"]


async def approve(app, sources, slot=SLOT, note="guide"):
    pin = await sources.pin("note", note, 1)
    await app.write(
        command("propose", key="p" + slot.digest, slot=slot, content=LESSON, refs=(pin,))
    )
    return (await app.write(command("approve", 1, key="a" + slot.digest, slot=slot))).event


@pytest.mark.asyncio
async def test_default_and_adapter_fallback_share_the_selected_floor():
    sources = Sources(CASE, notes=NOTES)
    assert DEFAULT_RANKER == BM25(min_score=0.6)

    def missing(*args):
        raise FileNotFoundError

    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        args = SQLStore(sessions), sources, obs, OWNER
        app = Memory(*args)
        for topic in ("chapter", "section"):
            await approve(app, sources, SLOT.model_copy(update={"topic": topic}))
        query = Query(scene=SLOT.scene, question="chapter 附录")
        raw = await Memory(*args, ranker=BM25()).recall(query)
        assert len(raw.hits) == 2 and 0 < raw.scores[1] < 0.6
        selected = await Memory(*args, ranker=BM25(min_score=0.6)).recall(query)
        default = await app.recall(query)
        fallback = await Memory(*args, ranker=Local(missing)).recall(query)
        for answer in (default, fallback):
            assert answer.stats.algorithm == "bm25-v1"
            assert answer.hits == selected.hits == raw.hits[:1]
            assert answer.scores == selected.scores and answer.context == selected.context
            assert answer.excluded[0].reason == "low_relevance"
        assert (
            default.stats.fallback is None and fallback.stats.fallback == "missing_dependency"
        )
        legacy = await Memory(*args, ranker=Baseline()).recall(query)
        assert len(legacy.hits) == 2 and legacy.stats.algorithm == "baseline-v1"


@pytest.mark.asyncio
async def test_scope_authorization_and_versions_precede_vector_scoring():
    seen = []

    def score(question, docs):
        seen.append((question, docs))
        return (0.8,) * len(docs)

    private = Note(key="restricted", version=1, text="只供本地阅读")
    sources = Sources(CASE, notes=(*NOTES, private))
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        store = SQLStore(sessions)
        app = Memory(store, sources, obs, OWNER, clock=lambda: NOW, ranker=Local(score))
        active = await approve(app, sources)
        await approve(app, sources, SLOT.model_copy(update={"topic": "内阅"}), private.key)
        for change in ({"subject": "其他"}, {"scene": "其他"}, {"until": NOW}):
            await approve(app, sources, SLOT.model_copy(update=change))
        pending = SLOT.model_copy(update={"topic": "候选"})
        ref = await sources.pin("note", "guide", 1)
        await app.write(command("propose", slot=pending, refs=(ref,), content=LESSON))

        other = CASE.model_copy(update={"space": "separate"})
        access = OWNER.model_copy(update={"scope": other})
        separate = Memory(store, Sources(other, notes=NOTES), obs, access, ranker=Local(score))
        assert not (await separate.recall(QUERY)).hits
        assert not (await app.recall(QUERY.model_copy(update={"topics": ("其他",)}))).hits
        assert (await app.recall(Query(scene=SLOT.scene))).stats.algorithm == "rules-v1"
        assert not seen

        answer = await app.recall(QUERY, share=True)
        expected = Document(SLOT.topic, None, LESSON.text, LESSON.applies, active.digest)
        assert seen == [(QUERY.question, (expected,))]
        assert answer.scores == (0.8,) and "similar" in answer.hits[0].why
        assert answer.stats.eligible == answer.stats.matched == answer.stats.returned == 1
        assert answer.stats.filtered == 5 and answer.stats.rank_ms >= 0
        assert (await app.history(SLOT))[-1] == active and active.uses == 0
        used = (await app.write(command("use", 2))).event
        await app.recall(QUERY, share=True)
        assert seen[-1][1][0].pin == used.digest != active.digest
        sources.revoked.add("guide")
        assert not (await app.recall(QUERY, share=True)).hits
        sources.revoked.clear()
        await app.write(command("archive", 3))
        assert not (await app.recall(QUERY, share=True)).hits
        assert len(seen) == 2


@pytest.mark.asyncio
async def test_identity_uses_precedence_even_without_terms_and_is_never_scored_externally():
    brief = Note(key="brief", version=1, text="简要", kind="declaration", share=True)
    detail = Note(key="detail", version=1, text="详细", kind="declaration")
    sources = Sources(CASE, notes=(*NOTES, brief, detail))
    seen = []

    def score(_, docs):
        seen.extend(docs)
        return (None,) * len(docs)

    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        app = Memory(SQLStore(sessions), sources, obs, OWNER, ranker=Local(score))
        for n, scene in [(brief, None), (detail, SLOT.scene)]:
            slot = Slot(kind="identity", topic="风格", scene=scene)
            pin = await sources.pin("note", n.key, 1)
            await app.write(command("declare", key=n.key, slot=slot, refs=(pin,)))
        assert (await app.recall(QUERY)).hits[0].content.text == detail.text
        assert not seen
        await approve(app, sources)
        assert not (await app.recall(QUERY, share=True)).hits
        assert len(seen) == 1 and seen[0].topic == SLOT.topic


@pytest.mark.asyncio
async def test_explicit_topics_survive_abstention_and_do_not_expand_the_context():
    sources = Sources(CASE, notes=NOTES)
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        store = SQLStore(sessions)
        old = Memory(store, sources, obs, OWNER, ranker=Baseline())
        await approve(old, sources)
        await approve(old, sources, SLOT.model_copy(update={"topic": "其他"}))
        assert {e.reason for e in (await old.recall(QUERY)).excluded} == {"no_keyword"}
        query = QUERY.model_copy(update={"topics": (SLOT.topic,)})
        answer = await old.recall(query)
        assert answer.stats.algorithm == "baseline-v1"
        assert answer.hits[0].why == ("confirmed", "scene", "topic")
        assert answer.context == encode([answer.hits[0].data()])
        model = Memory(store, sources, obs, OWNER, ranker=BM25(min_score=99))
        assert not (await model.recall(Query(scene=SLOT.scene, question=SLOT.topic))).hits
        explicit = await model.recall(query.model_copy(update={"question": SLOT.topic}))
        assert explicit.context == answer.context
        assert explicit.scores == (None,)
        assert explicit.bytes == len(answer.context.encode())


@pytest.mark.asyncio
async def test_governance_order_then_score_then_budgets():
    sources = Sources(CASE, notes=NOTES)
    weights = {"降级": 1.0, "通用": 0.9, "乙类": 0.2, "甲类": 0.1}
    ranker = Local(lambda _, docs: tuple(weights[d.topic] for d in docs))
    ranker.name = "hybrid-v1"
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        app = Memory(SQLStore(sessions), sources, obs, OWNER, ranker=ranker)
        for topic in weights:
            slot = Slot(
                kind="experience", topic=topic, scene=None if topic == "通用" else SLOT.scene
            )
            await approve(app, sources, slot)
            if topic == "降级":
                fake = FakeModel(lambda r: scripted(r) | {"choice": "demote"})
                await app.write(command("forget", 2, slot=slot), fake)
        result = await app.recall(QUERY)
        assert [h.slot.topic for h in result.hits] == ["乙类", "甲类", "通用", "降级"]
        assert result.scores == (0.2, 0.1, 0.9, 1.0) and "blended" in result.hits[0].why
        one = await app.recall(QUERY.model_copy(update={"limit": 1}))
        assert one.hits == result.hits[:1] and one.scores == (0.2,)
        for constraint in ({"max_bytes": one.bytes}, {"per_kind": {"experience": 1}}):
            answer = await app.recall(QUERY.model_copy(update=constraint))
            assert answer.hits == one.hits and answer.scores == one.scores
            assert answer.stats.matched == 4 and answer.stats.returned == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["revoke", "expire"])
async def test_changes_during_ranking_invalidate_the_batch_even_on_fallback(fault):
    sources = Sources(CASE, notes=NOTES)
    now = NOW
    until = now + timedelta(seconds=1)

    def score(*args):
        nonlocal now
        if fault == "revoke":
            sources.revoked.add("guide")
            raise RuntimeError
        now = until
        return (1.0,)

    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        app = Memory(
            SQLStore(sessions), sources, obs, OWNER, clock=lambda: now, ranker=Local(score)
        )
        await approve(app, sources, SLOT.model_copy(update={"until": until}))
        with pytest.raises(Conflict if fault == "expire" else PermissionError):
            await app.recall(QUERY)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["since", "until"])
@pytest.mark.parametrize(
    "historical,as_of",
    [
        (False, None),
        (True, None),
        (True, NOW),
        (False, EARLIER),
        (True, EARLIER),
    ],
)
async def test_only_past_reviews_can_cross_an_interval_boundary(boundary, historical, as_of):
    now = EARLIER
    edge = NOW + timedelta(seconds=1)
    sources = Sources(CASE, notes=NOTES)

    def score(_, docs):
        nonlocal now
        now = edge + timedelta(seconds=1)
        return (1.0,) * len(docs)

    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        app = Memory(
            SQLStore(sessions), sources, obs, OWNER, clock=lambda: now, ranker=Local(score)
        )
        await approve(app, sources, SLOT.model_copy(update={boundary: edge}))
        if boundary == "since":
            # Keep one other candidate so scoring runs before the second slot becomes active.
            await approve(app, sources, SLOT.model_copy(update={"topic": "旁证"}))
        now = NOW
        query = QUERY.model_copy(update={"historical": historical, "as_of": as_of})
        if historical and as_of == EARLIER:
            (hit,) = (await app.recall(query)).hits
            assert hit.historical and "historical_only" in hit.why
            assert hit.slot.topic == ("旁证" if boundary == "since" else SLOT.topic)
        else:
            with pytest.raises(Conflict, match="interval changed"):
                await app.recall(query)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["archive", "new_preference", "replace_preference"])
@pytest.mark.parametrize(
    "historical,as_of", [(False, None), (True, None), (True, NOW), (True, EARLIER)]
)
async def test_head_changed_between_clock_and_snapshot(change, historical, as_of):
    now = EARLIER
    general = Slot(kind="identity", topic="风格")
    specific = general.model_copy(update={"scene": SLOT.scene})
    notes = (
        Note(key="global", version=1, kind="declaration", text="常规"),
        Note(key="study", version=1, kind="declaration", text="旧例外"),
        Note(key="update", version=1, kind="declaration", text="新例外"),
    )
    sources = Sources(CASE, notes=(*NOTES, *notes))
    seen = []

    def score(_, docs):
        seen.extend(docs)
        return (1.0,) * len(docs)

    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        writer = Memory(SQLStore(sessions), sources, obs, OWNER, clock=lambda: now)
        if change == "archive":
            await approve(writer, sources)
            mutation = command("archive", 2)
            expected = LESSON.text
        else:
            default, old, new = [await sources.pin("note", n.key, n.version) for n in notes]
            await writer.write(command("declare", slot=general, refs=(default,)))
            replace = change == "replace_preference"
            if replace:
                await writer.write(command("declare", slot=specific, key="old", refs=(old,)))
            mutation = command(
                "declare", 1 if replace else 0, slot=specific, key="new", refs=(new,)
            )
            expected = notes[1].text if replace else notes[0].text

        class Interrupt(SQLStore):
            async def events(self, scope, slot=None):
                nonlocal now
                now = NOW + timedelta(seconds=1)
                await writer.write(mutation)
                return await super().events(scope, slot)

        now = NOW
        app = Memory(
            Interrupt(sessions), sources, obs, OWNER, clock=lambda: now, ranker=Local(score)
        )
        answer = await app.recall(
            QUERY.model_copy(update={"historical": historical, "as_of": as_of})
        )
        if as_of == EARLIER:
            (hit,) = answer.hits
            assert (
                hit.historical and "historical_only" in hit.why and hit.content.text == expected
            )
        else:
            assert not answer.hits and not seen


@pytest.mark.asyncio
async def test_snapshot_changed_while_collecting_documents_never_reaches_scorer():
    sources = Sources(CASE, notes=NOTES)
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        store = SQLStore(sessions)
        writer = Memory(store, sources, obs, OWNER)
        await approve(writer, sources)

        class Interrupt(Sources):
            async def resolve(self, *args, **kwargs):
                proof = await super().resolve(*args, **kwargs)
                await writer.write(command("archive", 2))
                return proof

        scorer = Local(lambda *_: pytest.fail("stale snapshot sent to scorer"))
        app = Memory(store, Interrupt(CASE, notes=NOTES), obs, OWNER, ranker=scorer)
        with pytest.raises(Conflict):
            await app.recall(QUERY)


@pytest.mark.asyncio
async def test_missing_model_is_visible_without_leaking_input_or_exception():
    def unavailable(*args):
        raise FileNotFoundError("cannot open secret-location")

    stream, exporter = StringIO(), MemoryExporter()
    sources = Sources(CASE, notes=NOTES)
    async with disposable() as sessions, Observability(stream=stream, exporter=exporter) as obs:
        app = Memory(SQLStore(sessions), sources, obs, OWNER, ranker=Local(unavailable))
        active = await approve(app, sources)
        answer = await app.recall(Query(scene=SLOT.scene, question="secret-query 附录"))
        assert answer.hits and answer.stats.fallback == "missing_dependency"
        assert answer.stats.algorithm == "bm25-v1"
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert rows[-1]["eligible"] == rows[-1]["returned"] == 1 and rows[-1]["filtered"] == 0
    spans = {span.name: dict(span.attributes) for span in exporter.spans}
    assert spans["memory.rank"]["duration_ms"] >= 0
    assert spans["memory.recall"]["fallback"] == rows[-1]["fallback"] == answer.stats.fallback
    assert spans["memory.recall"]["algorithm"] == rows[-1]["algorithm"] == "bm25-v1"
    for value in ("secret-query", "secret-location", active.digest, LESSON.text, SLOT.topic):
        assert value not in str(rows) + str(spans)


@pytest.mark.asyncio
async def test_observability_rejects_unapproved_values_and_irrelevant_operations():
    stream, exporter = StringIO(), MemoryExporter()
    async with Observability(stream=stream, exporter=exporter) as obs:
        with obs.span("memory.recall") as usage:
            usage.algorithm, usage.fallback = "private-name", "private-error"
            usage.eligible, usage.filtered, usage.returned = -1, True, 2**31
        with obs.span("memory.write") as usage:
            usage.algorithm, usage.fallback = "bm25-v1", "missing_dependency"
            usage.eligible, usage.filtered, usage.returned = 3, 2, 1
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(rows) == len(exporter.spans) == 2
    for row in rows + [dict(span.attributes) for span in exporter.spans]:
        assert row.keys().isdisjoint(
            {"eligible", "filtered", "returned", "algorithm", "fallback"}
        )
