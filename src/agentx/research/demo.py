"""Disposable, explicitly scripted example. No paid service, files or accounts."""

from contextlib import asynccontextmanager
from io import StringIO

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from agentx._evidence_example import TOPIC, example_reader, fake, first_review, second_review
from agentx.evidence import schema_v1 as evidence
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Journal
from agentx.llm import FakeModel, Request, decode
from agentx.observability import Observability
from agentx.research.context import Inputs
from agentx.research.model import Dossier
from agentx.research.report import chinese, report
from agentx.research.schema_v1 import metadata
from agentx.research.service import Research


@asynccontextmanager
async def disposable(url="sqlite+aiosqlite:///:memory:"):
    engine = create_async_engine(url, hide_parameters=True)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(evidence.metadata.create_all)
            await conn.run_sync(metadata.create_all)
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


def example_inputs(reader, *, second=False) -> Inputs:
    case = Dossier(research=reader.research, topic=TOPIC, subjects=("青岚包装", "包装行业"))
    reviews = [first_review()]
    if second:
        reviews.append(second_review({"orders", "inventory"}))
    return Inputs(
        case,
        tuple(r.model_copy(update={"research": case.research}) for r in reviews),
        (reader,) * len(reviews),
    )


def example_proposal(request: Request) -> dict:
    data = decode(request.data)
    later = bool(data["previous"])
    aliases = {(a["evidence"], a["hypothesis"]): a["id"] for a in data["assessments"]}
    first = [aliases["orders", "H1"], aliases["management", "H1"]]
    second = [aliases["orders", "H2"], aliases["cost", "H2"]]
    if later:
        first.append(aliases["revenue", "H1"])
        second = [aliases[x, "H2"] for x in ("orders", "margin", "cash")]
    return dict(
        decision="change" if later else "initial",
        view="毛利已有改善，回款压力使盈利质量仍待核实。"
        if later
        else "补库伴随让利，盈利承压。",
        reason="毛利回升削弱旧顾虑，现金流与收入背离。"
        if later
        else "促销与成本共同挤压利润。",
        new_information="毛利改善但现金流下降。" if later else "渠道补库，原料采购成本上涨。",
        cites=second,
        positions=[
            dict(
                hypothesis="H1",
                status="pending",
                reason="仍缺终端动销。",
                cites=first,
                replacement=None,
            ),
            dict(
                hypothesis="H2",
                status="pending" if later else "challenged",
                reason="毛利回升与现金流承压并存。" if later else "折价和原料涨价挤压利润。",
                cites=second,
                replacement=None,
            ),
        ],
        ideas=[],
        resolved=[
            dict(
                question="Q1.1",
                explanation="报告毛利率已提高。",
                cites=[aliases["margin", "H2"]],
            )
        ]
        if later
        else [],
        questions=["应收款期后能否收回？"] if later else ["毛利率是否改善？", "终端动销如何？"],
        conditions=["核对期后回款和账龄。" if later else "核对下期毛利率。"],
    )


async def demo() -> str:
    reader = example_reader()
    inputs = example_inputs(reader, second=True)
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        evidence_service = EvidenceService(reader, Journal(sessions), fake(), obs)
        app = Research(sessions, obs)
        provider = FakeModel(example_proposal)
        lines = ["合成演示 · Fake Model 预设回答 · 临时 SQLite"]
        for step in (example_inputs(reader), inputs):
            await evidence_service.register(step.reviews[-1])
            await app.update(step, provider)
            lines.append(
                chinese(report(*await app.read(step), "diff" if step is inputs else "show"))
            )
        _, duplicate = await app.update(inputs, provider)
        history, states = await app.read(inputs)
        if not duplicate or len(states) != 2:
            raise RuntimeError("replay mismatch")
        lines.append(
            f"重复提交 v2 命中原回执 · 仍为 {len(states)} 版、{len(history.entries)} 条证据"
        )
        return "\n\n".join(lines)
