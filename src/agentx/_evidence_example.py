"""Public, fictional materials and an offline response script. No research rules live here."""

from datetime import UTC, date, datetime, timedelta

from agentx.evidence.materials import Fact, FakeReader, Source
from agentx.evidence.records import Hypothesis, Review
from agentx.llm import FakeModel, Request, decode

TOPIC = "青岚包装的需求与盈利质量"
HYPOTHESES = (
    Hypothesis(id="H1", statement="行业需求正在复苏。"),
    Hypothesis(id="H2", statement="未来两个季度公司的盈利能力将改善。"),
)
FIRST = datetime(2025, 5, 2, tzinfo=UTC)
SECOND = datetime(2025, 8, 2, tzinfo=UTC)


def _passage(ref, page, section, paragraph, text, *, later=False, **overrides):
    dt = SECOND if later else FIRST
    period = "2025Q2" if later else "2025Q1"
    doc = "QL-" + period
    source = dict(
        ref=ref,
        subject="青岚包装",
        origin=doc,
        document=doc,
        slot=ref,
        revision=1,
        snapshot=doc + "-v1",
        page=page,
        section=section,
        paragraph=paragraph,
        locator=f"{doc}.pdf#page={page}&paragraph={paragraph}",
        period=period,
        effective_on=date(2025, 6, 30) if later else date(2025, 3, 31),
        source_at=dt - timedelta(hours=4),
        fetched_at=dt - timedelta(hours=3),
        available_at=dt - timedelta(hours=2),
        published_at=dt - timedelta(hours=1),
        passage=text,
        fact=None,
        quality="valid",
    )
    return Source(**(source | overrides))


def example_reader() -> FakeReader:
    """The application supplies specific, licensed paragraphs. Nothing opens a PDF."""
    sales = "经销商补库订单增加，但主要来自折价促销，新单毛利率低于常规订单。"
    return FakeReader(
        (
            _passage("orders", 7, "经营回顾", 3, sales),
            _passage(
                "wire",
                1,
                "转载",
                2,
                sales,
                document="wire-q1",
                snapshot="wire-v1",
                locator="wire.html#p2",
                slot="orders",
            ),
            _passage("cost", 8, "主要原材料", 1, "树脂采购均价环比上涨8%，尚未向下游转嫁。"),
            _passage(
                "management", 12, "管理层讨论", 2, "管理层表示，渠道库存处于低位，但暂缓扩产。"
            ),
            _passage("partial", 13, "其他事项", 4, "该项已恢复正常。", quality="insufficient"),
            _passage(
                "inventory",
                None,
                "产业观察",
                None,
                None,
                subject="包装行业",
                origin="sector-q1",
                document="sector-q1",
                snapshot="sector-v1",
                locator="industry.csv#L2:stock_yoy",
                fact=Fact(
                    label="行业库存同比",
                    value="-12",
                    unit="%",
                    lineage=("industry.stock_yoy.v1", "sector-v1/2"),
                ),
            ),
            _passage("margin", 9, "经营回顾", 1, "毛利率从32%提升至38%。", later=True),
            _passage("revenue", 9, "经营回顾", 2, "营业收入同比增长25%。", later=True),
            _passage("receivables", 18, "资产附注", 3, "应收账款同比增长80%。", later=True),
            _passage("cash", 21, "现金流量", 1, "经营现金流同比下降35%。", later=True),
            _passage("unused", 2, "其他事项", 1, "本段未入选，不应送入模型。", later=True),
        ),
        research=7,
        allow_model=True,
    )


def first_review():
    return Review(
        research=7,
        run=1,
        as_of=FIRST,
        topic=TOPIC,
        hypotheses=HYPOTHESES,
        incoming=("inventory", "orders", "wire", "cost", "management", "partial"),
    )


def second_review(known: set[str]):
    return Review(
        research=7,
        run=2,
        as_of=SECOND,
        topic=TOPIC,
        hypotheses=HYPOTHESES,
        incoming=("margin", "revenue", "receivables", "cash"),
        recall=tuple(ref for ref in ("orders", "inventory") if ref in known),
    )


# Hand-authored fixtures for a scripted model. Never used to constrain real answers.
_CLAIMS = {
    "orders": ("observation", "补库回暖伴随促销让利", "尚无终端动销数据"),
    "cost": ("observation", "原料成本挤压利润空间", "后续调价能力未知"),
    "management": ("management", "管理层对产能投放审慎", "管理层说法需要外部验证"),
    "margin": ("observation", "报告毛利率改善", "产品组合和成本拆分缺失"),
    "revenue": ("observation", "收入增长较快", "缺少收款条件"),
    "receivables": ("observation", "应收余额大幅上升", "缺少账龄结构"),
    "cash": ("observation", "经营现金流走弱", "未拆分营运资金变动"),
}

# keyed by explicit demonstration identifiers, never by matching words or numbers
_VIEWS = {
    ("orders", "H1"): (
        "support",
        "渠道补库显示采购意愿回升",
        "可能只是折价带来的提前采购",
        "促销结束后终端动销如何？",
        (),
    ),
    ("orders", "H2"): (
        "oppose",
        "新单让利直接侵蚀利润空间",
        "规模扩张也可能摊薄成本",
        "正常售价能否恢复？",
        (),
    ),
    ("cost", "H1"): (
        "unknown",
        "成本变化不能单独证明需求回暖",
        "供给收缩也会推高成本",
        "同行订单是否同步改善？",
        (),
    ),
    ("cost", "H2"): (
        "oppose",
        "采购成本尚未转嫁",
        "原料价格可能回落",
        "长期采购合同何时重新定价？",
        (),
    ),
    ("management", "H1"): (
        "oppose",
        "暂缓扩产反映对需求持续性仍有顾虑",
        "现金管理也可能约束扩产",
        "产能利用率是否上升？",
        ("orders",),
    ),
    ("management", "H2"): (
        "unknown",
        "没有披露扩产对盈利的影响",
        "推迟扩产也可能减少折旧",
        "固定成本占比如何？",
        (),
    ),
    ("inventory", "H1"): (
        "support",
        "库存下降与渠道补库信号相符",
        "供给收缩也能降低库存",
        "行业开工率如何？",
        (),
    ),
    ("inventory", "H2"): (
        "neutral",
        "行业去库存不直接决定公司利润",
        "竞争仍可能压低价格",
        "能否取得公司成交价？",
        (),
    ),
    ("margin", "H1"): (
        "unknown",
        "毛利率上升不足以说明销量变化",
        "产品组合可能改善",
        "行业出货量是否上升？",
        (),
    ),
    ("margin", "H2"): (
        "support",
        "毛利率回升缓解了促销挤压的顾虑",
        "可能仅为结构调整",
        "高毛利产品占比能否持续？",
        ("orders",),
    ),
    ("revenue", "H1"): (
        "support",
        "收入改善与补库方向相符",
        "赊销放宽可提前确认收入",
        "剔除赊销后出货量如何？",
        ("cash", "receivables"),
    ),
    ("revenue", "H2"): (
        "support",
        "规模扩大可能摊薄固定成本，但回款走弱",
        "信用销售或推高坏账",
        "收入能否转化为经营现金？",
        ("cash", "receivables"),
    ),
    ("receivables", "H1"): (
        "unknown",
        "应收增速明显高于收入，真实需求仍待核对",
        "可能是客户结构变化",
        "是否放宽了信用条件？",
        ("revenue",),
    ),
    ("receivables", "H2"): (
        "oppose",
        "应收攀升带来潜在减值压力",
        "可能是季末集中发货",
        "逾期账龄有无恶化？",
        ("revenue",),
    ),
    ("cash", "H1"): (
        "unknown",
        "现金流下降与销售回暖并不完全吻合",
        "可能是集中备货",
        "客户回款节奏如何？",
        ("revenue",),
    ),
    ("cash", "H2"): (
        "oppose",
        "收入增长但经营现金流走弱，需核对盈利质量",
        "原料采购可能提前付款",
        "检查账龄与期后回款能否解释差异？",
        ("revenue", "margin"),
    ),
}
_REASSESS = (
    "unknown",
    "最新毛利率回升，旧促销压力的持续性存疑",
    "可能是高毛利产品占比暂时提高",
    "能否按品类核对毛利？",
    ("margin",),
)


def scripted(request: Request) -> dict:
    data = decode(request.data)
    if request.name == "extract_evidence":
        return {"items": [_select(p) for p in data["passages"]]}
    return {
        "items": [
            _view(e["id"], h["id"], bool(data["previous"]))
            for e in data["evidence"]
            for h in data["hypotheses"]
        ]
    }


def _select(p):
    if p["ref"] == "partial":
        return dict(
            ref=p["ref"],
            status="insufficient",
            claim=None,
            question="请调取上一段确认该项指代何种业务？",
        )
    kind, interpretation, limitation = _CLAIMS[p["ref"]]
    claim = dict(
        subject=p["subject"],
        period=p["period"],
        kind=kind,
        quote=p["text"],
        interpretation=interpretation,
        limitation=limitation,
    )
    return dict(ref=p["ref"], status="candidate", claim=claim, question="能否获得独立来源？")


def _view(ref, h, later):
    row = _REASSESS if later and (ref, h) == ("orders", "H2") else _VIEWS[ref, h]
    direction, rationale, alternative, question, conflicts = row
    return dict(
        evidence=ref,
        hypothesis=h,
        direction=direction,
        relevance="high",
        credibility="medium",
        strength="limited" if direction in {"support", "oppose"} else "none",
        directness="indirect",
        rationale=rationale,
        limitation="仅覆盖所选摘录，缺少分项核验",
        alternative=alternative,
        conflicts=conflicts,
        question=question,
    )


def fake(*, wrong_quote=False):
    """Optional single bad answer to demonstrate bounded correction."""

    def answer(request):
        nonlocal wrong_quote
        result = scripted(request)
        if wrong_quote:
            result["items"][0]["claim"]["quote"] = "树脂采购均价环比下降8%。"
            wrong_quote = False
        return result

    return FakeModel(answer)
