"""Cash table, adapter, replay and root budget checks against generated documents only."""

from argparse import Namespace
from io import StringIO

import pytest
import sqlalchemy as sa
from test_reading import Script
from test_study import fixed_clock as fixed_clock
from test_study import load, mock_cli, report, write_plan

from agentx.config import Settings
from agentx.evidence import schema_v1 as db
from agentx.evidence.materials import Rejected
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import memory_journal
from agentx.llm import FakeModel, ModelError, encode
from agentx.observability import Observability
from agentx.study.__main__ import run
from agentx.study.experiment import execute, limits, preview
from agentx.study.materials import PackageReader

pytestmark = pytest.mark.usefixtures("fixed_clock")

NET = "经营活动产生的现金流量净额"
PAID = "购买商品、接受劳务支付的现金"


def cash_plan(tmp_path, mutate=lambda data: None):
    data = report()
    title = "合并现金流量表"
    prefix = data["facts"][0]["ref"].removesuffix("f.revenue")
    anchor = data["passages"][0]

    def row(page, n, text):
        ref = prefix + f"p{page}.{n}"
        data["passages"].append(
            dict(
                anchor,
                ref=ref,
                page=page,
                paragraph=n,
                locator=f"11.pdf#page={page}&paragraph={n}",
                text=text,
                quality="insufficient",
                section=title if page == 4 else "变动说明",
            )
        )
        return ref

    net = NET + " 120,000,000 150,000,000"
    table = dict(
        title=row(4, 1, title),
        unit=row(4, 2, "单位：元"),
        columns=row(4, 3, "项目 附注 本期金额 上期金额"),
        rows=[row(4, 4, PAID + " 420,000,000 320,000,000"), row(4, 5, net)],
        notes=[
            row(3, 1, "采购增加，购买"),
            row(3, 2, net + " -20.00%"),
            row(3, 3, "商品、接受劳务支付的现金同比增加约1.00亿元。"),
        ],
    )
    cell = "11.pdf#page=4&row=5&column="

    def fact(metric, label, value, unit, cols):
        return dict(
            data["facts"][0],
            ref=prefix + "f." + metric,
            metric=metric,
            label="合并" + NET + label,
            value=value,
            unit=unit,
            section=title,
            locator=cell + "2",
            lineage=[cell + c for c in cols],
        )

    data["facts"] = [
        fact("operating_cash_flow", "（年初至期末累计）", "120000000", "元", "2"),
        fact("operating_cash_flow_yoy", "（年初至期末累计同比）", "-20.000000", "%", "23"),
    ]
    mutate(data)
    path = write_plan(tmp_path, data)
    plan = load(path)
    plan["reading"] = dict(table=table)
    plan["incoming"][-1] = {"ref": data["facts"][1]["ref"], "reason": "核对同比口径"}
    path.write_text(encode(plan))
    return path


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d["facts"][0].update(label="合并" + PAID + "（年初至期末累计）"),
        lambda d: d["facts"][0].update(label="合并" + NET + "（单季）"),
        lambda d: d["facts"][0].update(period="2026Q1"),
        lambda d: d["facts"][0].update(section="母公司现金流量表"),
        lambda d: d["facts"][1].update(value="-30.000000"),
        lambda d: d["facts"][1]["lineage"].__setitem__(1, "11.pdf#page=4&row=4&column=3"),
        lambda d: d["passages"][3].update(text="单位：万元"),
        lambda d: d["passages"][3].update(section="合并资产负债表"),
        lambda d: d["passages"][4].update(section="上期金额"),
        lambda d: d["passages"][5].update(section="母公司现金流量表"),
        lambda d: d["passages"][5].update(section="单位：万元"),
        lambda d: d["passages"][5].update(section="合并利润表"),
        lambda d: d["passages"][6].update(section="上季度现金流量表"),
        lambda d: d["passages"][-3].update(text="母公司增加采购，购买"),
        lambda d: d["passages"][4].update(text="项目 附注 上期金额 本期金额"),
        lambda d: d["passages"][5].update(text=NET + " 420,000,000 320,000,000"),
        lambda d: d["passages"][5].update(text=PAID + " 42,000,000 320,000,000"),
        lambda d: d["passages"][-1].update(text="商品、接受劳务支付的现金同比减少约1.00亿元。"),
        lambda d: d["passages"][-1].update(text=PAID + "同比增加约1.00亿元。"),
        lambda d: d["passages"][-2].update(text=NET + " 120,000,000 150,000,000 -30.00%"),
    ],
)
def test_wrong_cash_meaning_rejected_before_model(tmp_path, mutation):
    with pytest.raises(Rejected):
        preview(PackageReader(cash_plan(tmp_path, mutation), allow_model=False))


@pytest.mark.parametrize(
    "prefix",
    [
        "仅为下属子公司",
        "分公司单独列示，",
        "联营企业",
        "本季度",
        "第三季度",
        "当 季",
        "去年同期",
        "上年同期",
        "与上年同期相比，本季度",
        "与去年同期相比，子公司",
        "与上年同期相比，去年同期",
        "以万元为单位，",
    ],
)
def test_note_scope_rejected_despite_matching_amount(tmp_path, prefix):
    def alter(data):
        data["passages"][-3]["text"] = prefix + "购买"

    with pytest.raises(Rejected, match="explanatory"):
        preview(PackageReader(cash_plan(tmp_path, alter), allow_model=False))


@pytest.mark.parametrize(
    "prefix",
    [
        "本期合并口径，",
        "与上年同期相比，",
        "同去年同期比较，报告期内",
        "本期较上年同期增加，",
        "相比去年同期，",
        "本期原料成本增加约两亿元，",
    ],
)
def test_prior_comparator_and_yi_yuan_explanation_keep_consolidated_scope(tmp_path, prefix):
    def alter(data):
        data["passages"][-3]["text"] = prefix + "购买"

    reader = PackageReader(cash_plan(tmp_path, alter), allow_model=False)
    assert preview(reader)["reading_limits"]["additional_grants"] == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("swap", [True, False])
async def test_group_only_with_verified_matches_and_rejected_swap(tmp_path, swap):
    path = cash_plan(tmp_path)
    reader = PackageReader(path, allow_model=True)
    assert preview(reader)["reading_limits"]["additional_grants"] == 8
    refs = reader.plan.reading.table
    script = Script()
    script.rows = [
        dict(ref=refs.rows[0], label=PAID, change="100000000"),
        dict(ref=refs.rows[1], label=NET, change="-30000000"),
    ]
    if swap:
        a, b = script.rows
        a["change"], b["change"] = b["change"], a["change"]
    with pytest.raises(PermissionError):
        reader.scope().read(reader.review.incoming[0][:-1] + "2", share=True)
    async with memory_journal() as book, Observability(Settings(), stream=StringIO()) as obs:
        service = EvidenceService(reader, book, FakeModel(script), obs, limits(2))
        if swap:
            with pytest.raises(ModelError, match="rejected"):
                await service.register(reader.review)
            assert not (await book.history(reader.scope())).batches
            return
        batch = await service.register(reader.review)
        assert batch.assessments[0].basis == refs.refs
        assert len(batch.entries) == 3 and len(batch.assessments) == 6
        assert "table" not in script.data[0]
        assert script.data[1]["table"]["changes"] == ["-30000000", "100000000"]
        assert len(batch.receipt.reading.rows) == 2
        assert set(batch.attempts[1].context) == set(refs.refs + reader.review.incoming)
        saved = await execute(
            PackageReader(path, allow_model=False), book, tmp_path / "archive"
        )
        assert saved["mode"] == "show" and not saved["call_slots"]
        root = tmp_path / "archive/runs/19/1/001"
        assert {s["ref"] for s in load(root / "result.json")["auxiliary"]} == set(refs.refs)
        text = (root / "report.md").read_text()
        assert "100000000 元" in text and "-30000000 元" in text


@pytest.mark.asyncio
async def test_no_partial_table_or_thirteenth_slot(tmp_path):
    plan = cash_plan(tmp_path)
    root = tmp_path / "archive"
    calls = root / "calls"
    root.mkdir(mode=0o700)
    calls.mkdir(mode=0o700)
    for n in range(1, 13):
        (calls / f"{n:03d}").mkdir(mode=0o700)
    async with memory_journal() as book:
        with pytest.raises(ModelError, match="budget"):
            await execute(
                PackageReader(plan, allow_model=True),
                book,
                root,
                executable=mock_cli(tmp_path),
                model="gpt-test",
            )
        assert not (calls / "013").exists()
    data = load(plan)
    data["reading"]["byte_limit"] = 1
    plan.write_text(encode(data))
    reader = PackageReader(plan, allow_model=True)
    script = Script()
    async with memory_journal() as book, Observability(Settings(), stream=StringIO()) as obs:
        with pytest.raises(Rejected, match="whole"):
            await EvidenceService(reader, book, FakeModel(script), obs).register(reader.review)
        assert not script.data


@pytest.mark.asyncio
async def test_legacy_plan_is_previewable_but_no_new_legacy_cli_work(tmp_path):
    path = write_plan(tmp_path, report())
    old = PackageReader(path, allow_model=False)
    assert "reading_limits" not in preview(old)
    assert "reading" not in old.review.model_dump()
    with pytest.raises(PermissionError, match="bounded"):
        await run(Namespace(mode="run", plan=path))


@pytest.mark.asyncio
async def test_new_plan_through_local_subprocess_records_authorized_context(tmp_path):
    data = report()
    data["facts"][0]["label"] = "合并营业收入（年初至期末累计）"
    extra = data["passages"][1]
    extra["text"] = "但新增订单仍有限。"
    plan = write_plan(tmp_path, data)
    plan.write_text(encode({**load(plan), "reading": {"passages": [extra["ref"]]}}))
    root = tmp_path / "archive"
    async with memory_journal() as store:
        saved = await execute(
            PackageReader(plan, allow_model=True),
            store,
            root,
            executable=mock_cli(tmp_path),
            model="gpt-test",
        )
        assert saved["call_slots"] == [1, 2]
        for slot in ("001", "002"):
            request = load(root / "calls" / slot / "request.json")
            assert request["data"]["context"][0]["quote"] == extra["text"]
        result = load(root / "runs/19/1/001/result.json")
        assert result["batch"]["assessments"][0]["basis"] == [extra["ref"]]
        assert len(result["auxiliary"]) == 1 and result["assessments"] == 6
        assert load(root / "runs/19/1/001/limits.json")["root_slot_limit"] == 12


@pytest.mark.parametrize(
    "section", ["母公司现金流量表", "上季度变动说明", "合并资产负债表", "变动说明（万元）"]
)
def test_matching_notes_cannot_change_statement_scope(tmp_path, section):
    def alter(data):
        for row in data["passages"][-3:]:
            row["section"] = section

    with pytest.raises(Rejected):
        preview(PackageReader(cash_plan(tmp_path, alter), allow_model=False))


def test_numbering_artifacts_still_require_explicit_headers_and_balanced_values(tmp_path):
    def noisy(data):
        for row in data["passages"][5:7]:
            row["section"] = "三、（二十"

    assert preview(PackageReader(cash_plan(tmp_path, noisy), allow_model=False))

    def broken(data):
        noisy(data)
        data["passages"][3]["section"] = "三、（二十"

    with pytest.raises(Rejected):
        preview(PackageReader(cash_plan(tmp_path, broken), allow_model=False))

    def changed(data):
        noisy(data)
        data["passages"][5]["text"] = PAID + " 400,000,000 320,000,000"

    with pytest.raises(Rejected):
        preview(PackageReader(cash_plan(tmp_path, changed), allow_model=False))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    [
        "detached_note",
        "rebound_plan",
        "neighbor",
        "legacy",
        "swap_table",
        "window",
        "question",
        "run",
        "hypothesis",
        "role",
        "spending",
        "digest",
    ],
)
async def test_entire_review_is_bound_before_first_intent(tmp_path, mutation):
    path = cash_plan(tmp_path)
    plan = load(path)
    neighbor = plan["incoming"][0]["ref"][:-1] + "2"
    plan["reading"]["passages"] = [neighbor]
    path.write_text(encode(plan))
    reader = PackageReader(path, allow_model=True)
    req = reader.review
    policy = req.reading
    spec = policy.table
    window = req.reconstruction
    changes = {
        "detached_note": dict(incoming=(spec.notes[-1],), reading=None),
        "rebound_plan": dict(run=req.run + 1),
        "neighbor": dict(
            incoming=(neighbor,), reading=policy.model_copy(update={"passages": ()})
        ),
        "legacy": dict(reading=None),
        "swap_table": dict(
            reading=policy.model_copy(
                update={"table": spec.model_copy(update={"rows": spec.rows[::-1]})}
            )
        ),
        "window": dict(reconstruction=window.model_copy(update={"cutoff": req.as_of.date()})),
        "question": dict(topic="另一个问题"),
        "run": dict(run=req.run + 1),
        "hypothesis": dict(hypotheses=(req.hypotheses[0],)),
        "role": dict(incoming=req.incoming[:-1], recall=(req.incoming[-1],)),
        "spending": dict(reading=policy.model_copy(update={"byte_limit": 12000})),
        "digest": dict(reconstruction=window.model_copy(update={"selection_digest": "other"})),
    }
    new = req.model_copy(update=changes[mutation])
    if mutation == "rebound_plan":
        reader.plan = reader.plan.model_copy(update={"run": new.run})
        reader.review = new = reader.plan.review()
    script = Script()
    async with memory_journal() as store, Observability(Settings(), stream=StringIO()) as obs:
        service = EvidenceService(reader, store, FakeModel(script), obs, limits(2))
        with pytest.raises(PermissionError, match="review"):
            await service.register(new)
        async with store._transaction() as tx:
            assert await tx.scalar(sa.select(sa.func.count()).select_from(db.calls)) == 0
        assert not script.data
        assert not (await store.history(reader.scope())).batches


@pytest.mark.asyncio
async def test_review_authorization_rechecked_immediately_before_intent(tmp_path, monkeypatch):
    reader = PackageReader(cash_plan(tmp_path), allow_model=True)
    script = Script()
    seen = []

    def review_gate(req):
        seen.append(req)
        if len(seen) > 1:
            raise PermissionError("review no longer allowed")

    monkeypatch.setattr(reader, "verify_review", review_gate, raising=False)
    async with memory_journal() as store, Observability(Settings(), stream=StringIO()) as obs:
        with pytest.raises(PermissionError, match="review"):
            await EvidenceService(reader, store, FakeModel(script), obs, limits(2)).register(
                reader.review
            )
        assert seen == [reader.review] * 2 and not script.data
        async with store._transaction() as tx:
            assert await tx.scalar(sa.select(sa.func.count()).select_from(db.calls)) == 0
