"""Offline consumption of four synthetic exports from a pinned provider revision."""

from datetime import datetime, timedelta
from hashlib import sha256
from io import StringIO
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentx.datax_sample import (
    MA5,
    OLD,
    PROVIDER_SHA,
    FrozenDataX,
    RealignmentRequired,
    consume_change,
)
from agentx.evidence.materials import Rejected, Scope
from agentx.evidence.records import Link, Review
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Conflict, memory_journal
from agentx.llm import FakeModel, decode, encode
from agentx.observability import Observability

pytestmark = pytest.mark.asyncio

ROOT = Path(__file__).parent / "fixtures" / "datax_v1"
T1 = datetime.fromisoformat("2025-03-31T07:30:00+00:00")
T2 = datetime.fromisoformat("2025-04-01T07:30:00+00:00")
ORIGINAL = "c8b37f17f7e5b9a0945a714f6ec3e59659f648ea46dbc57f1e7926996553d10e"
CURRENT = "0186fc7b2f476215724cce7370613ec277dbc10e1ea00b2aba08ff35644ef97f"
DIGESTS = {
    "evidence_reference": "a9d18eeb405716585a372f35e0df7606327212562eeea08196be99afeb16ec46",
    "snapshot": "f17777e0ab64c546a1f716a47422c45b46d55ae8e226b919c8e94f131513a331",
    "metric_result": "4b30b3e4b16e8ab6372bdcd6b7baf411aa9fdd33cf3ce04874c1f588a4c856c3",
    "change_manifest": "223edd06f3795dd4887c4dbe8eb7649180341d7db61008cb41aa9030176536d1",
}
LINKS = (
    Link(kind="question", reference="pricing.v1", evidence=OLD),
    Link(kind="conclusion", reference="synthetic-opinion.v1", evidence=OLD),
)


@pytest.fixture
def files():
    return {name: (ROOT / f"{name}.json").read_text() for name in DIGESTS}


def review(run=1, ref=OLD, at=T1):
    return Review(
        research=9,
        run=run,
        as_of=at,
        topic="核对当时可用的报价",
        incoming=(ref,),
        links=LINKS if ref == OLD else (),
    )


def service(inputs, book, obs):
    model = FakeModel(lambda req: pytest.fail("unexpected model invocation"))
    return EvidenceService(inputs, book, model, obs)


def scope(inputs, at=T2):
    return Scope(inputs, 9, "research", at)


async def consume(svc, cursor=ORIGINAL, run=2, at=T2):
    return await consume_change(svc, research=9, cursor=cursor, run=run, as_of=at)


async def test_export_file_identity_and_pinned_earlier_raw_reference_alone(files):
    assert PROVIDER_SHA == "56dfaa61e1d21191129e311a91e4a9bd8c8c8dbf"
    assert {name: sha256(text.encode()).hexdigest() for name, text in files.items()} == DIGESTS
    old = decode(files["evidence_reference"])
    only_old = FrozenDataX({"evidence_reference": files["evidence_reference"]}, research=9)
    item = scope(only_old, T1).read(OLD)
    assert item.snapshot == ORIGINAL
    assert item.fact.value == "20" and item.fact.unit == "CNY" and item.revision == 1
    assert item.document == "demo.daily" and item.subject == "S1"
    assert item.locator == encode({"file": "S1.jsonl", "line": 20, "field": "close"})
    assert sha256(old["raw_utf8"].encode()).hexdigest() in item.fact.lineage
    assert str(decode(old["raw_utf8"])["close"]) == item.fact.value
    assert item.available_at < item.published_at == T1
    with pytest.raises(Rejected):
        scope(only_old).read(MA5)


async def test_strict_as_of_change_cursor_and_original_link_never_drift(files):
    provider = FrozenDataX(files, research=9)
    async with memory_journal() as book, Observability(stream=StringIO()) as obs:
        svc = service(provider, book, obs)
        with pytest.raises(RealignmentRequired):
            await consume(svc)
        confirmed = await svc.register(review())
        assert await svc.register(review()) == confirmed
        with pytest.raises(Rejected):
            await consume(svc, at=T2 - timedelta(microseconds=1))
        for missing in ("unknown", "", CURRENT):
            with pytest.raises(RealignmentRequired):
                await consume(svc, cursor=missing)
        assert (await book.history(scope(provider))).batches == (confirmed,)

        # The application explicitly re-opens the old snapshot, never guesses a missing link.
        original = await book.expand(scope(provider, T1), OLD)
        assert await consume(svc, cursor=original.snapshot) == CURRENT
        assert await consume(svc) == await consume(svc, CURRENT, run=3) == CURRENT
        with pytest.raises(RealignmentRequired):
            await consume(svc, cursor="wrong")
        then, now = await book.history(scope(provider, T1)), await book.history(scope(provider))
        assert then.batches == (confirmed,) and not then.events and MA5 not in then.entries
        assert now.at(1) == confirmed and len(now.batches) == 2
        assert now.entries[OLD].source == await book.expand(scope(provider), OLD) == original
        assert now.related(OLD) == LINKS and not now.related(MA5)
        changed = await book.expand(scope(provider), MA5)
        assert changed.fact.value == "18.20000000" and changed.snapshot == CURRENT
        assert changed.source_at is None and changed.fetched_at is None
        assert decode(changed.fact.lineage[0])["name"] == "MA5"
        revised = decode(changed.fact.lineage[6])
        assert revised["close"] == "21" and revised["revision"] == 2
        assert revised["raw_digest"] != original.fact.lineage[2]
        (event,) = now.events
        assert event.target == OLD and event.action == "review"
        assert event.reason == changed.fact.change_id == CURRENT + "/S1/2025-02-03/close"
        assert now.active(OLD)
        provider.revoked = True
        with pytest.raises(PermissionError):
            await book.expand(scope(provider), OLD)
        with pytest.raises(PermissionError):
            await svc.register(review())
        with pytest.raises(PermissionError):
            await consume(svc)


async def test_metric_registration_alone_is_not_a_consumed_change(files):
    provider = FrozenDataX(files, research=9)
    async with memory_journal() as book, Observability(stream=StringIO()) as obs:
        svc = service(provider, book, obs)
        await svc.register(review())
        await svc.register(review(run=2, ref=MA5, at=T2))
        for cursor in (ORIGINAL, CURRENT):
            with pytest.raises(RealignmentRequired, match="without change receipt"):
                await consume(svc, cursor, run=4)
        result = await book.history(scope(provider))
        assert not result.events and len(result.batches) == 2


async def test_aborted_change_cannot_advance_cursor(files):
    provider = FrozenDataX(files, research=9)
    async with memory_journal() as book, Observability(stream=StringIO()) as obs:
        svc = service(provider, book, obs)
        await svc.register(review())
        with pytest.raises(Conflict):
            await consume(svc, run=1)
        with pytest.raises(RealignmentRequired):
            await consume(svc, CURRENT)
        assert await consume(svc) == CURRENT
        assert len((await book.history(scope(provider))).events) == 1


async def test_missing_inputs_bad_mode_wrong_use_and_time_fail_closed(files):
    provider = FrozenDataX(files, research=9)
    for ref, at in ((OLD, T1), (MA5, T2)):
        with pytest.raises(Rejected):
            scope(provider, at - timedelta(microseconds=1)).read(ref)
        assert scope(provider, at).read(ref).published_at == at
        with pytest.raises(PermissionError):
            Scope(provider, 1, "research", at).read(ref)
        with pytest.raises(PermissionError):
            scope(provider).read(ref, share=True)
    with pytest.raises(Rejected):
        scope(provider).read("latest")
    with pytest.raises(ValidationError):
        Review.model_validate(review().model_copy(update={"incoming": (MA5,)}))
    for name in files:
        missing = {key: value for key, value in files.items() if key != name}
        with pytest.raises(Rejected):
            scope(FrozenDataX(missing, research=9)).read(MA5)


@pytest.mark.parametrize(
    ("sample", "path", "replacement"),
    [
        ("snapshot", "dataset_version", True),
        ("snapshot", "contract_version", "research.draft.2"),
        ("snapshot", "sample_version", "synthetic.v2"),
        ("snapshot", "access_scope", "unlicensed"),
        ("snapshot", "mode", "retrospective"),
        ("snapshot", "coverage.valid_sessions", 59),
        ("snapshot", "calendar", "another"),
        ("snapshot", "entity.entity_id", "S2"),
        ("snapshot", "entity.valid_through", "2024-12-31"),
        ("snapshot", "previous", "different"),
        ("snapshot", "published_at", "2025-04-01T07:30:00"),
        ("evidence_reference", "source_time", None),
        ("evidence_reference", "first_seen_at", "2025-04-01T07:31:00+00:00"),
        ("evidence_reference", "flags", ["estimated"]),
        ("evidence_reference", "flags", ["unknown-quality"]),
        ("evidence_reference", "basis", "adjusted"),
        ("evidence_reference", "price_unit", "USD"),
        ("evidence_reference", "close", "21"),
        ("evidence_reference", "locator.line", 19),
        ("evidence_reference", "raw_digest", "wrong"),
        ("evidence_reference", "raw_utf8", "{}"),
        ("metric_result", "definition.definition_version", 2),
        ("metric_result", "definition.parameters.window", 20),
        ("metric_result", "definition.include_current", 1),
        ("metric_result", "definition.implementation", "float"),
        ("metric_result", "inputs", []),
        ("metric_result", "inputs", ""),
        ("metric_result", "inputs", None),
        ("metric_result", "inputs", "wrong"),
        ("metric_result", "inputs", [None] * 5),
        ("metric_result", "inputs.4.revision", 1),
        ("metric_result", "inputs.4.close", "20"),
        ("metric_result", "inputs.4.source", "other"),
        ("metric_result", "inputs.0.available_at", "2025-05-01T07:10:00+00:00"),
        ("metric_result", "computed_at", "2025-04-02T07:10:00+00:00"),
        ("metric_result", "warmup", True),
        ("metric_result", "gaps", ["missing"]),
        ("metric_result", "value", "18.00000000"),
        ("change_manifest", "cursor_from", CURRENT),
        ("change_manifest", "cursor_to", ORIGINAL),
        ("change_manifest", "changes", []),
        ("change_manifest", "changes.0.before.close", "21"),
        ("change_manifest", "changes.0.after.close", "20"),
        ("change_manifest", "changes.0.kind", "addition"),
        ("change_manifest", "changes.0.change_id", "other"),
    ],
)
async def test_reject_incompatible_or_unverifiable_export(files, sample, path, replacement):
    data = target = decode(files[sample])
    *parents, last = path.split(".")
    for part in parents:
        target = target[int(part) if part.isdigit() else part]
    target[last] = replacement
    files[sample] = encode(data)
    with pytest.raises(Rejected):
        scope(FrozenDataX(files, research=9)).read(MA5)


async def test_wrong_shapes_at_every_nested_field_are_controlled_rejections(files):
    def fields(parent):
        if type(parent) is dict:
            keys = parent.keys()
        elif type(parent) is list:
            keys = range(len(parent))
        else:
            return
        for key in keys:
            yield parent, key
            yield from fields(parent[key])

    for sample, text in files.items():
        data = decode(text)
        for parent, key in fields(data):
            original = parent[key]
            for replacement in (None, True, 0, 1, "", [], {}):
                if type(replacement) is type(original) and replacement == original:
                    continue
                parent[key] = replacement
                mutated = files | {sample: encode(data)}
                parent[key] = original
                with pytest.raises(Rejected):
                    scope(FrozenDataX(mutated, research=9)).read(MA5)
