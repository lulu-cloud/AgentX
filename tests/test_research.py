"""Offline state tests run against the existing synthetic Evidence exercise."""

from dataclasses import replace
from io import StringIO

import pytest
import pytest_asyncio
import sqlalchemy as sa
from pydantic import ValidationError

from agentx._evidence_example import example_reader, fake
from agentx.evidence.materials import Rejected
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Conflict, Journal
from agentx.llm import FakeModel, ModelError, Reply, Request, decode, encode
from agentx.observability import Observability
from agentx.research.context import Context
from agentx.research.demo import demo, disposable, example_inputs, example_proposal
from agentx.research.model import Proposal
from agentx.research.report import chinese, report
from agentx.research.schema_v1 import calls, versions
from agentx.research.service import Research

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def ready():
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        reader = example_reader()
        first = example_inputs(reader)
        evidence = EvidenceService(reader, Journal(sessions), fake(), obs)
        await evidence.register(first.reviews[0])
        yield Research(sessions, obs), first, evidence


async def program(app, inputs):
    history, states = await app.read(inputs)
    ctx = Context(inputs.dossier, history, states[-1] if states else None)
    request = Request("update_research", "", encode(ctx.data()), {}, 5000)
    return ctx.bind(Proposal.model_validate_json(encode(example_proposal(request))))


async def test_offline_demo():
    text = await demo()
    assert "合成演示" in text and "仍为 2 版、8 条证据" in text
    assert "受到挑战 → 待验证" in text


async def test_two_periods_reopen_pin_versions_and_replay(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'state.db'}"
    reader, prompts = example_reader(), []
    first, both = example_inputs(reader), example_inputs(reader, second=True)

    def answer(request):
        prompts.append(decode(request.data))
        return example_proposal(request)

    provider = FakeModel(answer)
    async with Observability(stream=StringIO()) as obs:
        async with disposable(url) as sessions:
            await EvidenceService(reader, Journal(sessions), fake(), obs).register(
                first.reviews[0]
            )
            v1, duplicate = await Research(sessions, obs).update(first, provider)
            assert not duplicate and v1.version == 1
            assert prompts[0]["previous"] is None
            assert "应收账款" not in encode(prompts[0]) and "毛利率从" not in encode(prompts[0])
        async with disposable(url) as sessions:
            await EvidenceService(reader, Journal(sessions), fake(), obs).register(
                both.reviews[1]
            )
            v2, duplicate = await Research(sessions, obs).update(both, provider)
            assert not duplicate and v2.version == 2
            assert prompts[1]["previous"]["view"] == v1.view
            assert prompts[1]["previous"]["questions"][0]["id"] == "Q1.1"
            assert v2.previous_digest == v1.digest and v2.created_at == v1.created_at
            assert v2.resolved[0].question == v1.questions[0]
            assert [q.id for q in v2.questions] == ["Q1.2", "Q2.1"]
            assert set(v2.added) == {"cash", "receivables", "margin", "revenue"}
            assert set(v2.reassessed) == {"orders", "inventory"}
            assert next(c for c in v1.basis if c.evidence == "orders").direction == "oppose"
            changed = next(c for c in v2.basis if c.evidence == "orders")
            assert changed.version == 2 and changed.direction == "unknown"
        async with disposable(url) as sessions:
            app = Research(sessions, obs)
            assert await app.update(first, provider) == (v1, True)
            assert await app.update(both, provider) == (v2, True)
            assert len(prompts) == 2
            history, states = await app.read(first)
            assert states == (v1,) and len(history.entries) == 4
            original = report(history, states, "show")
            assert "cash" not in original["sources"]
            history, states = await app.read(both)
            assert states == (v1, v2) and len(history.entries) == 8
            assert len(report(history, states, "history")["history"]) == 2
            text = chinese(report(history, states, "diff"))
            assert "Q1.2" in text and "本次解决" not in text
            assert "本次提案移出待查清单的问题（需人工核对是否答全）" in text
            answer = v2.resolved[0]
            assert f"{answer.question.id} {answer.question.text}　{answer.explanation}" in text
            async with sessions.begin() as tx:
                assert await tx.scalar(sa.select(sa.func.count()).select_from(calls)) == 8
                for row in await tx.execute(versions.select()):
                    assert all(
                        e.source.excerpt not in row.payload for e in history.entries.values()
                    )


async def test_program_revision_close_propose_and_maintain(ready):
    app, first, evidence = ready
    v1, _ = await app.update(first, FakeModel(example_proposal))
    both = example_inputs(evidence.reader, second=True)
    await evidence.register(both.reviews[-1])
    proposal = await program(app, both)
    h1, h2 = proposal.positions
    proposal = proposal.model_copy(
        update=dict(
            decision="maintain",
            view=None,
            ideas=("期后回款质量可能改善。",),
            positions=(
                h1.model_copy(update=dict(status="closed")),
                h2.model_copy(update=dict(status="revised", replacement="盈利改善依赖回款。")),
            ),
        )
    )
    v2, duplicate = await app.update(both, proposal)
    assert not duplicate and v2.view == v1.view
    assert [h.status for h in v2.hypotheses] == ["closed", "revised", "pending", "pending"]
    revised = v2.hypotheses[2]
    assert revised.replaces == "H2" and not revised.basis and revised.hypothesis.id != "H2"
    assert await app.update(both, proposal) == (v2, True)
    with pytest.raises(Conflict):
        await app.update(both, proposal.model_copy(update=dict(reason="内容改变。")))
    with pytest.raises(Conflict):
        await app.update(both, FakeModel(example_proposal))
    assert (await app.read(first))[1] == (v1,)


@pytest.mark.parametrize(
    ("mutation", "outcome"),
    [
        (lambda x: x.update(run=88), "invalid_output"),
        (lambda x: x.update(conditions=[]), "invalid_output"),
        (lambda x: x.update(view="营业收入增幅为99%。"), "invalid_output"),
        (lambda x: x.update(cites=["A99"]), "rejected"),
        (lambda x: x.update(cites=[]), "rejected"),
        (lambda x: x.update(cites=["A1", "A1"]), "rejected"),
        (lambda x: x.update(decision="maintain", view=None), "rejected"),
        (lambda x: x.update(positions=[]), "rejected"),
        (lambda x: x["positions"][1].update(status="supported"), "rejected"),
        (lambda x: x["positions"][1].update(cites=x["positions"][0]["cites"]), "rejected"),
        (lambda x: x["positions"][1].update(status="revised"), "rejected"),
        (lambda x: x["positions"][1].update(replacement="篡改旧版。"), "rejected"),
        (
            lambda x: x.update(
                resolved=[dict(question="Q1.1", explanation="已解答", cites=["A1"])]
            ),
            "rejected",
        ),
    ],
)
async def test_rejected_model_cannot_commit_or_automatically_retry(ready, mutation, outcome):
    app, inputs, _ = ready

    def wrong(request):
        proposal = example_proposal(request)
        mutation(proposal)
        return proposal

    with pytest.raises(ModelError, match=outcome):
        await app.update(inputs, FakeModel(wrong))
    assert not (await app.read(inputs))[1]
    assert set(await app._stages(7, 1)) == {"reserve", "intent1", "receipt1"}
    with pytest.raises(Conflict):
        await app.update(inputs, FakeModel(example_proposal))
    with pytest.raises(Conflict):
        await app.update(inputs, FakeModel(example_proposal), attempt=3)
    state, duplicate = await app.update(inputs, FakeModel(example_proposal), attempt=2)
    assert state.version == 1 and not duplicate
    retried = decode((await app._stages(7, 1))["receipt2"])
    assert retried["call_id"] == 2 and retried["retry_of"] == 1


async def test_old_alias_cannot_silently_become_an_updated_assessment(ready):
    app, first, evidence = ready
    sent = []

    def answer(request):
        sent.append(decode(request.data))
        return example_proposal(request)

    v1, _ = await app.update(first, FakeModel(answer))
    old = next(a["id"] for a in sent[0]["assessments"] if a["evidence"] == "orders")
    both = example_inputs(evidence.reader, second=True)
    await evidence.register(both.reviews[-1])
    proposal = await program(app, both)
    with pytest.raises(Rejected, match="stale"):
        await app.update(both, proposal.model_copy(update={"cites": (*proposal.cites, old)}))
    assert (await app.read(both))[1] == (v1,)
    assert not await app._stages(7, 2)
    stale = next(a["id"] for a in sent[0]["assessments"] if a["evidence"] == "cost")
    with pytest.raises(Rejected, match="stale"):
        await app.update(both, proposal.model_copy(update={"cites": (stale,)}))


async def test_revocation_subject_change_and_replay(ready):
    app, first, evidence = ready
    reader = evidence.reader
    provider = FakeModel(example_proposal)
    with pytest.raises(PermissionError):
        await app.update(
            replace(
                first, dossier=first.dossier.model_copy(update={"subjects": ("青岚包装",)})
            ),
            provider,
        )
    with pytest.raises(Rejected):
        await app.update(
            replace(first, dossier=first.dossier.model_copy(update={"research": 8})), provider
        )
    with pytest.raises(Rejected):
        await app.update(
            replace(first, reviews=(first.reviews[0].model_copy(update={"run": 3}),)), provider
        )
    reader.allow_model = False
    with pytest.raises(PermissionError):
        await app.update(first, provider)
    assert not await app._stages(7, 1)
    reader.allow_model = True
    await app.update(first, provider)
    reader.revoked.add("orders")
    with pytest.raises(PermissionError):
        await app.update(first, provider)
    with pytest.raises(PermissionError):
        await app.read(first)


async def test_changed_source_during_model_no_resend(ready):
    app, first, evidence = ready

    def revoke(request):
        evidence.reader.revoked.add("cost")
        return example_proposal(request)

    with pytest.raises(PermissionError):
        await app.update(first, FakeModel(revoke))
    evidence.reader.revoked.clear()
    assert not (await app.read(first))[1]
    assert "denied" in (await app._stages(7, 1))["receipt1"]
    with pytest.raises(Conflict):
        await app.update(first, FakeModel(example_proposal), attempt=2)


async def test_unmetered_failure_cannot_retry(ready):
    app, first, _ = ready

    class Unmetered(FakeModel):
        async def generate(self, request):
            return Reply("{}", self.model, None, None)

    provider = Unmetered(example_proposal)
    with pytest.raises(ModelError, match="invalid_output"):
        await app.update(first, provider)
    with pytest.raises(Conflict):
        await app.update(first, provider, attempt=2)
    with pytest.raises(Conflict):
        await app.update(first, provider, confirmed_rollback=True)


async def test_stale_evidence_during_generation_never_commits(ready):
    app, first, evidence = ready
    both = example_inputs(evidence.reader, second=True)

    class Concurrent(FakeModel):
        async def generate(self, request):
            await evidence.register(both.reviews[-1])
            return await super().generate(request)

    provider = Concurrent(example_proposal)
    with pytest.raises(Conflict, match="stale evidence"):
        await app.update(first, provider)
    assert not (await app.read(both))[1]
    with pytest.raises(Conflict, match="missing predecessor"):
        await app.update(both, provider)


async def test_state_tamper_never_accepted(ready):
    app, first, _ = ready
    proposal = await program(app, first)
    state, _ = await app.update(first, proposal)
    fake_state = state.model_copy(update={"view": "未经授权的替换。"})
    async with app.sessions.begin() as tx:
        await tx.execute(
            versions.update().values(
                payload=fake_state.model_dump_json(), digest=fake_state.digest
            )
        )
    with pytest.raises(Rejected, match="mismatch"):
        await app.read(first)
    with pytest.raises(ValidationError):
        Proposal.model_validate(proposal.suggestion.model_copy(update={"reason": "100%"}))


async def test_race(tmp_path, research_race):
    async with (
        disposable(f"sqlite+aiosqlite:///{tmp_path / 'race.db'}") as sessions,
        Observability(stream=StringIO()) as obs,
    ):
        inputs = await research_race(sessions, obs)
        assert len((await Research(sessions, obs).read(inputs))[1]) == 1


async def test_recovery(tmp_path, research_failure):
    await research_failure(lambda: disposable(f"sqlite+aiosqlite:///{tmp_path / 'lost.db'}"))


async def test_insufficient_with_supported_subhypothesis_and_unanswered_questions(ready):
    app, first, _ = ready
    proposal = await program(app, first)
    h1, h2 = proposal.positions
    proposal = proposal.model_copy(
        update={
            "decision": "insufficient",
            "view": None,
            "positions": (h1.model_copy(update={"status": "supported"}), h2),
        }
    )
    with pytest.raises(Rejected, match="missing open question"):
        await app.update(first, proposal.model_copy(update={"questions": ()}))
    snapshot, _ = await app.update(first, proposal)
    assert snapshot.decision == "insufficient"
    assert snapshot.hypotheses[0].status == "supported" and snapshot.questions


async def test_future_publication_and_changed_study_are_denied_before_generation(ready):
    from datetime import timedelta

    app, first, evidence = ready
    reader = evidence.reader
    old = reader._sources["orders"]
    reader._sources["orders"] = old.model_copy(
        update={"published_at": first.reviews[0].as_of + timedelta(seconds=1)}
    )
    with pytest.raises(Rejected):
        await app.update(first, FakeModel(example_proposal))
    assert not await app._stages(7, 1)


async def test_same_subject_independent_topics_no_cross_archive_read(ready):
    app, first, _ = ready
    reader = example_reader()
    reader.research = 82
    other = example_inputs(reader)
    topic = "渠道回款问题"
    other = replace(
        other,
        dossier=other.dossier.model_copy(update={"topic": topic}),
        reviews=(other.reviews[0].model_copy(update={"topic": topic}),),
    )
    await EvidenceService(reader, Journal(app.sessions), fake(), app.obs).register(
        other.reviews[0]
    )
    first_state, _ = await app.update(first, FakeModel(example_proposal))
    other_state, _ = await app.update(other, FakeModel(example_proposal))
    assert first_state.dossier.subjects == other_state.dossier.subjects
    assert first_state.dossier.topic != other_state.dossier.topic
    with pytest.raises(PermissionError):
        await app.read(replace(first, readers=(reader,)))


async def test_cancellation_is_not_a_free_retry(ready):
    import asyncio

    app, first, _ = ready

    class Cancelled(FakeModel):
        async def generate(self, request):
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await app.update(first, Cancelled(example_proposal))
    assert decode((await app._stages(7, 1))["receipt1"])["outcome"] == "cancelled"
    with pytest.raises(Conflict):
        await app.update(first, FakeModel(example_proposal), attempt=2)


async def test_program_requires_the_exact_context_even_when_aliases_and_hypotheses_match(ready):
    from agentx._evidence_example import _view, first_review
    from agentx.evidence.materials import FakeReader
    from agentx.research.context import Inputs
    from agentx.research.model import Dossier

    app, _, _ = ready

    async def inputs_for(rid, subject, ref, label):
        original = example_reader()._sources["inventory"]
        item = original.model_copy(
            update={
                "ref": ref,
                "subject": subject,
                "fact": original.fact.model_copy(update={"label": label}),
            }
        )
        reader = FakeReader((item,), research=rid, allow_model=True)
        request = first_review()
        request = request.model_copy(
            update={
                "research": rid,
                "incoming": (ref,),
                "hypotheses": request.hypotheses[:1],
                "topic": "经营改善是否持续？",
            }
        )
        judgment = _view("inventory", "H1", False) | {"evidence": ref}
        provider = FakeModel(lambda _: {"items": [judgment]})
        await EvidenceService(reader, Journal(app.sessions), provider, app.obs).register(
            request
        )
        dossier = Dossier(research=rid, topic=request.topic, subjects=(subject,))
        return Inputs(dossier, (request,), (reader,))

    packaging = await inputs_for(71, "青岚包装", "inventory", "库存同比")
    logistics = await inputs_for(72, "秋月物流", "rd_cost", "研发费用同比")
    contexts = []
    for inputs in (packaging, logistics):
        history, _ = await app.read(inputs)
        ctx = Context(inputs.dossier, history, None)
        assert list(ctx.assessments) == ["A1"] and list(ctx.active) == ["H1"]
        contexts.append(ctx)
    raw = Proposal.model_validate_json(
        encode(
            dict(
                decision="initial",
                view="青岚包装已有去库存迹象。",
                reason="库存下降。",
                new_information="获得库存数据。",
                cites=["A1"],
                positions=[
                    dict(
                        hypothesis="H1",
                        status="pending",
                        reason="需核对需求。",
                        cites=["A1"],
                        replacement=None,
                    )
                ],
                ideas=[],
                resolved=[],
                questions=["动销如何？"],
                conditions=["核对动销。"],
            )
        )
    )
    issued = contexts[0].bind(raw)
    with pytest.raises(Rejected, match="binding"):
        await app.update(logistics, raw)
    with pytest.raises(Rejected, match="context mismatch"):
        await app.update(logistics, issued)
    assert not await app._stages(72, 1) and not (await app.read(logistics))[1]
    v1, _ = await app.update(packaging, issued)
    assert v1.basis[0].evidence == "inventory"
    assert await app.update(packaging, issued) == (v1, True)


async def test_recovery_requires_boolean_and_original_prepared_program_answer(ready):
    app, first, _ = ready
    original = await program(app, first)

    class Rollback(Research):
        async def _append(self, ctx, state, authorize):
            raise RuntimeError("confirmed rollback")

    with pytest.raises(RuntimeError, match="confirmed rollback"):
        await Rollback(app.sessions, app.obs).update(first, original)
    for invalid in ("false", "true", 1, 0, None):
        with pytest.raises(Rejected, match="boolean"):
            await app.update(first, original, confirmed_rollback=invalid)
    assert not (await app.read(first))[1]
    alternative = original.suggestion.model_copy(update={"view": "另一份结构合法的观点。"})
    modify = calls.update().where(calls.c.stage == "ready")
    async with app.sessions.begin() as tx:
        await tx.execute(modify.values(payload=alternative.model_dump_json()))
    with pytest.raises(Conflict, match="prepared program proposal changed"):
        await app.update(first, original, confirmed_rollback=True)
    assert not (await app.read(first))[1]
    async with app.sessions.begin() as tx:
        await tx.execute(modify.values(payload=original.suggestion.model_dump_json()))
    state, _ = await app.update(first, original, confirmed_rollback=True)
    assert state.view == original.view
    # Simulate even a coordinated change of the ready answer and derived snapshot.
    altered = state.model_copy(update={"view": alternative.view})
    async with app.sessions.begin() as tx:
        await tx.execute(modify.values(payload=alternative.model_dump_json()))
        await tx.execute(
            versions.update().values(payload=altered.model_dump_json(), digest=altered.digest)
        )
    with pytest.raises(Rejected, match="program receipt mismatch"):
        await app.update(first, original)


@pytest.mark.parametrize("action", ["withdraw", "review"])
async def test_event_only_change_exposes_identity_but_not_reason_or_withdrawn_quote(
    ready, action
):
    from agentx._evidence_example import SECOND
    from agentx.evidence.records import Event, Review

    app, first, evidence = ready
    initial = await program(app, first)
    v1, _ = await app.update(first, initial)
    request = Review(
        research=first.dossier.research,
        run=2,
        as_of=SECOND,
        topic=first.dossier.topic,
        incoming=(),
        events=(Event(target="orders", action=action, reason="仅限内部备注"),),
    )
    await evidence.register(request)
    both = replace(first, reviews=(*first.reviews, request), readers=first.readers * 2)
    seen = []

    def answer(query):
        data = decode(query.data)
        seen.append(data)
        return dict(
            decision="insufficient",
            view=None,
            reason="依据需要重新核实。",
            new_information="原有证据状态发生变化。",
            cites=[],
            positions=[
                dict(
                    hypothesis=h["hypothesis"],
                    status="pending",
                    reason="需复查。",
                    replacement=None,
                    cites=[],
                )
                for h in data["active"]
            ],
            ideas=[],
            resolved=[],
            questions=[],
            conditions=["重新核实原始材料。"],
        )

    v2, _ = await app.update(both, FakeModel(answer))
    event = {"target": "orders", "action": action, "related": None}
    assert v2.view == v1.view and seen[0]["events"] == [event]
    assert "仅限内部备注" not in encode(seen[0])
    assert "经销商补库订单增加" not in encode(seen[0])
    assert not any(row["evidence"] == "orders" for row in seen[0]["assessments"])
    history, states = await app.read(both)
    for mode in ("show", "history", "diff"):
        output = report(history, states, mode)
        assert output["events"] == ([[], [event]] if mode == "history" else [event])
        assert "仅限内部备注" not in encode(output)
        assert f"orders · {action}" in chinese(output)
