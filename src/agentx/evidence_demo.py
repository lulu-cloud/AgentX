"""Two studies of a fictional company. Fake by default. No real database or data provider."""

import argparse
import asyncio
import sys
from io import StringIO

from agentx._evidence_example import (
    HYPOTHESES,
    SECOND,
    TOPIC,
    example_reader,
    fake,
    first_review,
    second_review,
)
from agentx.evidence.materials import Scope
from agentx.evidence.records import Batch
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Journal, memory_journal
from agentx.llm import ModelError, Provider
from agentx.observability import MemoryExporter, Observability
from agentx.openai_responses import OpenAIResponses


async def run_demo(journal: Journal, model: Provider, obs: Observability):
    reader = example_reader()
    service = EvidenceService(reader, journal, model, obs)
    first = await service.register(first_review())
    scope = Scope(reader, 7, "research", SECOND)
    # Load persisted, authorized history. Supply only explicitly selected prior inputs.
    old = await journal.history(scope)
    request = second_review(set(old.entries))
    second = await service.register(request)
    repeated = await service.register(request)
    history = await journal.history(scope)
    if repeated != second or history.batches != (first, second):
        raise RuntimeError("replay diverged")
    for ref, evidence in history.entries.items():
        if await journal.expand(scope, ref) != evidence.source:
            raise RuntimeError("source diverged")
    return history


def _show(batch: Batch):
    receipt = batch.receipt
    print(
        f"\n研究 {receipt.request.run} · 截止 {receipt.request.as_of.date()} · "
        f"新增 {len(batch.entries)} 条 · 评估 {len(batch.assessments)} 条"
    )
    if receipt.request.recall:
        print("从历史记录重读", "、".join(receipt.request.recall))
    for alias, original in receipt.duplicates:
        print(f"{alias} 与 {original} 同源，保留定位，不作独立证据")
    for gap in receipt.gaps:
        print(gap.ref, gap.reason, gap.question)
    for item in batch.entries:
        source = item.source
        position = f"第{source.page}页第{source.paragraph}段" if source.page else ""
        print(
            f"{source.ref} [{item.kind}] {source.document} {source.section} "
            f"{position} · {source.locator}"
        )
        print("  原文或结构化观测", source.excerpt)
        if item.interpretation:
            print("  模型解释", item.interpretation, "·", item.limitation, "·", item.question)
    for a in batch.assessments:
        j = a.judgment
        print(
            f"{j.evidence} → {j.hypothesis} v{a.version} {j.direction} "
            f"({j.strength}) · {j.rationale}"
        )
        if j.conflicts:
            print("  冲突", "、".join(j.conflicts))
        print("  其他解释", j.alternative, "· 待查", j.question)
    for a in batch.attempts:
        print(
            f"调用 {a.call_id} {a.prompt}/{a.schema_version} {a.outcome} "
            f"模型 {a.response_model} · 输入/输出 {a.input_tokens}/{a.output_tokens}"
        )


async def _main(args):
    if args.real:
        model = OpenAIResponses.from_env(confirm_paid=args.confirm_paid)
        print("真实模型模式，仅使用获准的虚构片段。输出含模型判断，须人工核对。")
    else:
        model = fake(wrong_quote=args.wrong_quote)
        print("Fake Model 离线模拟，语义答案与用量为预设示例，未验证真实模型效果。")
    print(TOPIC)
    for h in HYPOTHESES:
        print(h.id, h.statement)
    sink = MemoryExporter()
    async with (
        memory_journal() as journal,
        Observability(stream=sys.stderr if args.trace else StringIO(), exporter=sink) as obs,
    ):
        history = await run_demo(journal, model, obs)
    for batch in history.batches:
        _show(batch)
    print(
        f"\n第二次请求重投复用回执。保留 {len(history.entries)} 条证据，"
        f"{sum(len(b.assessments) for b in history.batches)} 条历史评估。逐条原始定位核对通过。"
    )
    print("内存演示库已关闭。未创建后续调查任务。")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--real", action="store_true", help="use the configured Responses API")
    parser.add_argument(
        "--confirm-paid", action="store_true", help="explicitly allow paid requests"
    )
    parser.add_argument(
        "--wrong-quote", action="store_true", help="first fake reply has an incorrect quote"
    )
    parser.add_argument(
        "--trace", action="store_true", help="write sanitized JSON events to stderr"
    )
    args = parser.parse_args()
    if args.real != args.confirm_paid or (args.real and args.wrong_quote):
        parser.error("--real and --confirm-paid must be paired, without --wrong-quote")
    try:
        asyncio.run(_main(args))
    except ModelError as error:
        sys.exit(f"模型调用未完成（{error}）。请核对配置与计量后再决定是否重试。")
    except Exception:
        sys.exit("证据处理未完成。请核对输入、权限和回执。")


if __name__ == "__main__":
    main()
