"""Cash table, adapter, replay and root budget checks against generated documents only."""

from argparse import Namespace
from io import StringIO

import pytest
from test_reading import Script
from test_study import fixed_clock as fixed_clock
from test_study import load, mock_cli, report, write_plan

from agentx.config import Settings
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
