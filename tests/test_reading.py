"""Offline, fictional reader regression. No model service, reports or credentials."""

from datetime import timedelta

import pytest
from pydantic import ValidationError
from test_evidence import attempted, history, reader, review, source, study

from agentx._evidence_example import FIRST, HYPOTHESES, SECOND, _passage
from agentx.evidence.materials import FieldLocation, Rejected, Source
from agentx.evidence.reasoning import _overreach
from agentx.evidence.records import Event, ReadingPolicy, Reconstruction
from agentx.evidence.store import Conflict
from agentx.llm import FakeModel, Limits, ModelError, decode


class Script:
    """Synthetic judgments are a test fixture, not an acceptance oracle for real research."""

    def __init__(self):
        self.data = []
        self.query = None
        self.directions = {}
        self.conflict = None
        self.rows = []
        self.edit = lambda body: None

    def __call__(self, request):
        data = decode(request.data)
        self.data.append(data)
        extra = [s["id"] for s in data.get("context", [])]
        items = []
        if "passages" in data:
            for p in data["passages"]:
                complete = p["quality"] == "valid"
                claim = dict(
                    subject=p["subject"],
                    period=p["period"],
                    quote=p["text"],
                    kind="management",
                    interpretation="管理层提及经营变动",
                    limitation="仅限当前材料",
                )
                item = dict(
                    ref=p["ref"],
                    status="candidate" if complete else "insufficient",
                    claim=claim if complete else None,
                    question="能否补充上下文？",
                )
                if "context" in data:
                    item.update(also=extra if complete else [], lookup=self.query)
                items.append(item)
        else:
            for evidence in data["evidence"]:
                for h in data["hypotheses"]:
                    ref = evidence["id"]
                    sign = self.directions.get((ref, h["id"]), "unknown")
                    item = dict(
                        evidence=ref,
                        hypothesis=h["id"],
                        direction=sign,
                        relevance="low",
                        credibility="medium",
                        strength="none" if sign == "unknown" else "limited",
                        directness="indirect",
                        rationale="供需信号需要交叉核对",
                        limitation="当前提供的材料中未发现进一步信息",
                        alternative="或有定价压力",
                        question="能否核对行业信息？",
                        conflicts=[self.conflict] if self.conflict else [],
                    )
                    if "context" in data:
                        item.update(also=extra, uses_table="table" in data)
                    items.append(item)
        result = dict(items=items)
        if "context" in data and "evidence" in data:
            result["rows"] = self.rows
        self.edit(result)
        return result


def local(*incoming, run=1, at=FIRST, policy=None, **kwargs):
    return review(
        *incoming,
        run=run,
        at=at,
        hypotheses=HYPOTHESES,
        reading=policy or ReadingPolicy(),
        **kwargs,
    )


def fragment(ref, paragraph, text, **kwargs):
    return _passage(ref, 7, "经营回顾", paragraph, text, **kwargs)


@pytest.mark.parametrize(
    "text",
    [
        "公司没有披露相关信息。",
        "公司对此未作披露。",
        "管理层未作任何说明。",
        "年报中未见任何披露。",
        "本批只谈成本，但公司未作任何披露。",
        "该说明只列项目，管理层也未说明影响。",
        "片段提到库存，年报中未见任何披露。",
        "这段材料只列成本。未说明涨价原因。",
        "该指标未说明趋势，然而管理层对此并没有作出任何说明。",
        "当前片段未见任何披露，但公司未对这一变化进行说明。",
        "片段只列举风险，但事件未发生。",
        "材料只说明成本，未见相关披露且公司也未说明。",
        "管理层未披露风险是否发生。",
        "报告并未明确说明风险。",
        "本批未见，因此公司从未披露。",
        "当前材料没有提到，但年报也未进一步说明。",
        "不能据此断言公司未披露，但事件未发生。",
        "The company did not disclose.",
    ],
)
def test_overstatement(text):
    assert _overreach(text)


@pytest.mark.parametrize(
    "text",
    [
        "当前材料没有提到。",
        "片段仅描述经营压力，未披露具体成本。",
        "本批仅给出数量，未披露均价，也未说明变化原因。",
        "说明未交代相关回款的时点。",
        "该指标未说明利润变化原因。",
        "收入汇总项未说明增幅构成。",
        "材料中未见任何披露。",
        "当前提供的材料未作任何说明。",
        "这段原文只提供订单金额，没有提到回款。",
        "本批未见。",
        "给定片段未说明。",
        "当前提供的材料中未发现相关信息。",
        "不能据此断言公司未披露。",
        "不足以推断管理层没有说明。",
        "无法据此判断事件是否发生。",
    ],
)
def test_local_qualifiers(text):
    assert not _overreach(text)


@pytest.mark.asyncio
async def test_bounded_expansion_keeps_quotes_and_records_actual_use_and_rejections():
    prior = fragment("prior", 2, "采购面临涨价。")
    anchor = fragment("anchor", 3, "因此我们提前备货。")
    other = fragment("later", 4, "该事项另有说明。", quality="insufficient")
    lookup = fragment("detail", 7, "转折在于供应恢复正常。")
    foreign = fragment("foreign", 4, "不得混入别的报告。", snapshot="other")
    denied = fragment("denied", 1, "受限。")
    inputs = reader(prior, anchor, other, lookup, foreign, denied)
    inputs.revoked.add("denied")
    request = local(
        "anchor",
        policy=ReadingPolicy(
            passages=("detail", "later", "foreign", "prior", "denied"), radius=2
        ),
    )
    script = Script()
    script.query = "供应"
    script.conflict = "detail"
    async with study(inputs, FakeModel(script)) as svc:
        batch = await svc.register(request)
        assert batch == await svc.register(request) == (await history(svc)).at(1)
        assert len(script.data) == 2 and "hypotheses" not in script.data[0]
        assert [a.context for a in batch.attempts] == [
            ("anchor", "prior"),
            ("anchor", "prior", "detail"),
        ]
        assert [a.prompt for a in batch.attempts] == ["extract.v2", "assess.v2"]
        assert batch.entries[0].source == anchor
        assert batch.entries[0].basis == ("prior",)
        assert batch.assessments[0].basis == ("prior", "detail")
        assert batch.assessments[0].judgment.conflicts == ("detail",)
        assert batch.receipt.assessed == ("anchor",)
        assert {s.ref: s.reason for s in batch.receipt.reading.steps} == {
            "prior": "adjacent",
            "detail": "literal",
            "denied": "denied",
            "later": "quality",
            "foreign": "outside_selection",
        }
        with pytest.raises(Conflict):
            await svc.register(local("anchor"))
        inputs.revoked.add("detail")
        with pytest.raises(PermissionError):
            await history(svc)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit,expected", [(1, "byte_limit"), (1000, "outside_selection")])
async def test_no_gaps_or_cross_heading_jumps(limit, expected):
    # Only one immediate neighbor. No jump to paragraph five over the different heading.
    inputs = reader(
        source("orders"),
        fragment("first", 2, "前文。"),
        _passage("break", 7, "新章节", 4, "跨章。"),
        fragment("far", 5, "越界。"),
    )
    script = Script()
    script.query = "下一段"
    policy = ReadingPolicy(passages=("first", "break", "far"), radius=2, byte_limit=limit)
    async with study(inputs, FakeModel(script)) as svc:
        batch = await svc.register(local("orders", policy=policy))
        why = {s.ref: s.reason for s in batch.receipt.reading.steps}
        assert why["break"] == why["far"] == "outside_selection"
        assert why["orders"] == "not_available"
        assert why["first"] == ("adjacent" if limit > 1 else expected)
        assert not {"break", "far"} & set(batch.attempts[-1].context)


@pytest.mark.asyncio
async def test_permission_rechecked_during_call_even_for_auxiliary_only():
    inputs = reader(source("orders"), fragment("prior", 2, "补充。"))
    script = Script()
    script.edit = lambda _: inputs.revoked.add("prior")
    async with study(inputs, FakeModel(script)) as svc:
        with pytest.raises(PermissionError):
            await svc.register(local("orders", policy=ReadingPolicy(passages=("prior",))))
        assert not (await history(svc)).batches
        assert [a.outcome for a in await attempted(svc)] == ["denied"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["claim", "assessment", "unknown_ref", "changed_quote"])
async def test_bad_interpretation_or_wrong_ref_cannot_write_business_batch(stage):
    script = Script()

    def edit(answer):
        item = answer["items"][0]
        if stage == "claim" and "claim" in item:
            item["claim"]["interpretation"] = "公司没有披露该信息。"
        if stage == "assessment" and "rows" in answer:
            item["limitation"] = "管理层未说明影响。"
        if stage == "unknown_ref" and "rows" in answer:
            item["also"] = ["unseen"]
        if stage == "changed_quote" and "claim" in item:
            item["claim"]["quote"] += "另有表述。"

    script.edit = edit
    async with study(
        reader(source("orders")), FakeModel(script), Limits(max_attempts=1)
    ) as svc:
        with pytest.raises(ModelError, match="rejected"):
            await svc.register(local("orders"))
        assert not (await history(svc)).batches
        assert (await attempted(svc))[-1].outcome == "rejected"


@pytest.mark.asyncio
async def test_lookup_on_insufficient_passage_cannot_create_new_evidence():
    script = Script()
    script.query = "供应"
    async with study(
        reader(source("partial"), fragment("detail", 1, "供应改善。")), FakeModel(script)
    ) as svc:
        batch = await svc.register(local("partial", policy=ReadingPolicy(passages=("detail",))))
        assert not batch.entries and not batch.assessments
        assert batch.receipt.gaps[0].reason == "insufficient"
        assert batch.receipt.reading.steps[-1].reason == "no_assessment"
        assert len(batch.attempts) == 1 and batch.attempts[0].context == ("partial",)


@pytest.mark.asyncio
async def test_history_diverges_across_hypotheses_and_never_promotes_an_alias():
    # b supports the other hypothesis. Giving it slot two would hide c's contrary signal.
    inputs = reader(
        source("orders"),
        source("wire"),
        source("cost"),
        source("management"),
        source("margin"),
        source("revenue"),
    )
    script = Script()
    script.directions = {
        ("orders", "H1"): "support",
        ("cost", "H2"): "support",
        ("management", "H1"): "oppose",
    }
    async with study(inputs, FakeModel(script)) as svc:
        first = await svc.register(
            review("orders", "wire", "cost", "management", hypotheses=HYPOTHESES)
        )
        assert first.receipt.duplicates == (("wire", "orders"),)
        # Re-evaluate a primary separately. It already covers support.
        selection = ReadingPolicy(history=("cost", "management", "wire"), history_limit=1)
        two = await svc.register(
            local("margin", run=2, at=SECOND, recall=("orders",), policy=selection)
        )
        assert two.attempts[-1].context == ("orders", "margin", "management")
        assert {s.ref: s.reason for s in two.receipt.reading.steps} == {
            "wire": "not_visible",
            "orders": "primary",
            "cost": "slot_limit",
            "management": "new_direction",
        }
        assert (await history(svc, SECOND)).latest["management", "H1"].version == 1
        assert (await history(svc, SECOND)).latest["orders", "H1"].version == 2
        three = await svc.register(
            local(
                "revenue",
                run=3,
                at=SECOND,
                events=(Event(target="management", action="stale", reason="需核对"),),
                policy=ReadingPolicy(history=("management", "orders", "cost")),
            )
        )
        assert {s.ref: s.reason for s in three.receipt.reading.steps} == {
            "margin": "not_granted",
            "management": "inactive",
            "orders": "review_due",
            "cost": "review_due",
        }
        current = await history(svc, SECOND)
        assert current.needs_review("margin", "H1")
        assert current.at(1) == first and three.attempts[-1].context == ("revenue",)


@pytest.mark.asyncio
async def test_withheld_history_and_other_hypothesis_are_explained(monkeypatch):
    inputs = reader(source("orders"), source("cost"), source("management"), source("margin"))
    script = Script()
    async with study(inputs, FakeModel(script)) as svc:
        await svc.register(review("orders", "cost", hypotheses=HYPOTHESES))
        await svc.register(review("management", run=2))
        original = inputs.read

        def restrict(ref, **kw):
            if kw["share"] and ref == "cost":
                raise PermissionError
            return original(ref, **kw)

        monkeypatch.setattr(inputs, "read", restrict)
        result = await svc.register(
            local(
                "margin", run=3, at=SECOND, policy=ReadingPolicy(history=("cost", "management"))
            )
        )
        assert {s.ref: s.reason for s in result.receipt.reading.steps} == {
            "cost": "denied",
            "orders": "not_granted",
            "management": "different_hypothesis",
        }
        assert result.attempts[-1].context == ("margin",)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["future", "cutoff", "other_subject"])
async def test_secondary_selection_cannot_bypass_real_or_reconstructed_visibility(change):
    source_time = dict(source_at=None, disclosed_on=FIRST.date() - timedelta(days=1))
    main = fragment("main", 3, "本文。", **source_time)
    other = fragment("aux", 2, "前文。", **source_time)
    if change == "future":
        other = other.model_copy(update={"published_at": SECOND})
    elif change == "cutoff":
        other = other.model_copy(
            update={"disclosed_on": FIRST.date(), "available_at": FIRST, "published_at": FIRST}
        )
    else:
        other = other.model_copy(update={"subject": "其他公司"})
    window = Reconstruction(
        cutoff=source_time["disclosed_on"],
        limits="事后重建",
        selection_digest="initial",
        proposed_at=FIRST,
        hypotheses_source="测试",
    )
    async with study(reader(main, other), FakeModel(Script())) as svc:
        with pytest.raises(Rejected):
            await svc.register(
                local("main", reconstruction=window, policy=ReadingPolicy(passages=("aux",)))
            )
        assert not await attempted(svc)


@pytest.mark.asyncio
async def test_structured_response_without_page_preserves_version_and_dependencies():
    loc = FieldLocation(
        provider="vendor",
        dataset="stock",
        metric="inventory_yoy",
        definition_version="v1",
        consolidation="行业汇总",
        period_basis="期末同比",
        raw_unit="吨",
        pointer="/result/stock",
    )
    observation = source().model_copy(
        update={"field": loc, "locator": loc.pointer, "snapshot": "a" * 64}
    )
    for changed in (
        {"page": 1},
        {"locator": "/other"},
        {"snapshot": "short"},
        {"fetched_at": None},
    ):
        with pytest.raises(ValidationError):
            Source.model_validate(observation.model_copy(update=changed))
    inputs = reader(observation)
    script = Script()
    async with study(inputs, FakeModel(script)) as svc:
        batch = await svc.register(local("inventory"))
        assert batch.entries[0].source == observation
        assert script.data[0]["evidence"][0]["field"] == loc.model_dump()
        assert len(batch.attempts) == 1
        saved = await history(svc)
        entry = saved.entries["inventory"]
        assert entry.source.page is None and entry.source.fact.lineage
        inputs._sources["inventory"] = observation.model_copy(update={"snapshot": "b" * 64})
        with pytest.raises(Rejected, match="changed"):
            await history(svc)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["extract", "assess"])
@pytest.mark.parametrize("v2", [False, True])
async def test_same_year_is_qualitative_only_for_reading_responses(stage, v2):
    question = "收入和回款能否按同一年度比较？"
    description = "需要核对同一年度内是否在同一月份、同一日期到账。"
    script = Script()

    def edit(answer):
        item = answer["items"][0]
        if ("claim" in item) == (stage == "extract"):
            item["question"] = question
            if stage == "extract":
                item["claim"]["interpretation"] = description
            else:
                item["limitation"] = description

    script.edit = edit
    request = local("orders") if v2 else review("orders", hypotheses=HYPOTHESES)
    async with study(
        reader(source("orders")), FakeModel(script), Limits(max_attempts=1)
    ) as svc:
        if not v2:
            with pytest.raises(ModelError, match="rejected"):
                await svc.register(request)
            assert not (await history(svc)).batches
            return
        batch = await svc.register(request)
        assert (await history(svc)).at(1) == batch
        if stage == "extract":
            assert batch.entries[0].question == question
            assert batch.entries[0].interpretation == description
        else:
            judgment = batch.assessments[0].judgment
            assert judgment.question == question
            assert judgment.limitation == description


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question",
    [
        "能否在一年内收回货款？",
        "能否比较近一年度的回款？",
        "合同一年度内到期吗？",
        "同一年度的价格能否与前三年比较？",
        "同一年度的异常发生在近一年度吗？",
        "同一月份中的次月一日到期吗？",
        "同一日期后的回款能否在一年内到账？",
        "同一年度内是否增长三成？",
        "同一年度内是否经过三个月？",
        "同一年度的回款分两笔吗？",
        "同一年度的金额是否为八万元？",
        "同一年度六月是否回款？",
        "同一年度是否回款３笔？",
        "同一年度的回款增长15%吗？",
        "同一年度的回复见https://example.invalid/record",
    ],
)
async def test_same_year_does_not_exempt_numbers_dates_or_links(question):
    script = Script()

    def edit(answer):
        if "rows" in answer:
            answer["items"][0]["question"] = question

    script.edit = edit
    async with study(
        reader(source("orders")), FakeModel(script), Limits(max_attempts=1)
    ) as svc:
        with pytest.raises(ModelError, match="rejected"):
            await svc.register(local("orders"))
        assert not (await history(svc)).batches
        assert [a.outcome for a in await attempted(svc)] == ["accepted", "rejected"]
        # A later acceptable wording cannot replace the rejected call at its old key.
        script.edit = lambda _: None
        with pytest.raises(Conflict, match="prior request"):
            await svc.register(local("orders"))
        assert len(script.data) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage,field",
    [
        ("extract", "question"),
        ("extract", "interpretation"),
        ("extract", "limitation"),
        ("assess", "rationale"),
        ("assess", "limitation"),
        ("assess", "alternative"),
        ("assess", "question"),
    ],
)
@pytest.mark.parametrize(
    "quantity",
    [
        "分三期",
        "两个星期",
        "三百箱",
        "五个自然日",
        "一个半月",
        "两张发票",
        "四个客户",
        pytest.param("库存等级\N{ROMAN NUMERAL THREE}", id="numeric-before-nfkc"),
        pytest.param("货架序号\N{KANGXI RADICAL ONE}", id="numeric-after-nfkc"),
    ],
)
async def test_same_period_never_exempts_other_quantities(stage, field, quantity):
    script = Script()

    def edit(answer):
        item = answer["items"][0]
        if ("claim" in item) == (stage == "extract"):
            target = item["claim"] if stage == "extract" and field != "question" else item
            target[field] = wording

    script.edit = edit
    async with study(
        reader(source("orders")), FakeModel(script), Limits(max_attempts=1)
    ) as svc:
        for run, period in enumerate(("年度", "月份", "日期"), 1):
            wording = f"请核对同一{period}的记录，涉及{quantity}。"
            with pytest.raises(ModelError, match="rejected"):
                await svc.register(local("orders", run=run))
        assert not (await history(svc)).batches
        rejected = [a for a in await attempted(svc) if a.outcome == "rejected"]
        assert [a.prompt for a in rejected] == [f"{stage}.v2"] * 3


@pytest.mark.asyncio
async def test_same_period_lexical_uses_remain_verbatim_in_both_stages():
    question = "同一年度是否一致？"
    explanation = "同一月份的一次性收益需要核对。"
    script = Script()

    def edit(answer):
        item = answer["items"][0]
        item["question"] = question
        if "claim" in item:
            item["claim"]["interpretation"] = explanation
        else:
            item["rationale"] = explanation

    script.edit = edit
    async with study(reader(source("orders")), FakeModel(script)) as svc:
        batch = await svc.register(local("orders"))
        assert batch.entries[0].question == question
        assert batch.entries[0].interpretation == explanation
        assert batch.assessments[0].judgment.question == question
        assert batch.assessments[0].judgment.rationale == explanation
