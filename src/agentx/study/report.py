"""Render only the verified observations and the model's actual judgments."""

import html
import re

from agentx.evidence.materials import Source
from agentx.evidence.records import Assessment, Batch, Evidence
from agentx.study.materials import PackageReader

_DIRECTION = {"support": "支持", "oppose": "反对", "neutral": "中性", "unknown": "无法判断"}


def _safe(text: str) -> str:
    return re.sub(
        r"([\\`*_\[\]{}()#!|~])",
        r"\\\1",
        html.escape(" ".join(text.splitlines()), quote=False),
    )


def markdown(
    reader: PackageReader,
    batch: Batch,
    evidence: list[Evidence],
    previous: list[Assessment],
    info: dict,
    auxiliary: list[Source] | None = None,
) -> str:
    plan = reader.plan
    lines = [
        f"# {_safe(plan.company)}（{plan.symbol}）研究实验",
        "",
        f"研究 {plan.research}，运行 {plan.run}，证据批次 {batch.receipt.revision}。",
        f"研究问题为{_safe(plan.topic)}",
        f"研究截止日为 {plan.cutoff}，本机可见性核验时点为 {plan.as_of.isoformat()}。",
        batch.receipt.request.reconstruction.limits,
        "以下模型判断未经人工确认，不构成投资建议。",
        "",
        "## 研究材料",
        "",
    ]
    for document in reader.reports.values():
        lines += [
            f"- {document.document}，{document.period}，期末 {document.effective_on}，"
            f"披露于 {document.disclosed_on}，本地导出于 {document.published_at.isoformat()}，"
            f"解析版本 {_safe(document.parser)}，PDF SHA-256 `{document.pdf_sha256}`。",
        ]
    for choice in plan.incoming + plan.recall:
        lines.append(f"- 选择 `{choice.ref}` 的原因是{_safe(choice.reason)}")
    if record := batch.receipt.reading:
        lines += [
            "",
            "## 本次辅助阅读",
            "",
            "下列原文或观测仅供查证，不单独投票。模型标注的联读依据仍需人工核对。",
            "未在本批见到一项信息，不能推出报告未披露或事实不存在。",
            "",
        ]
        for s in auxiliary or []:
            lines.extend(
                [
                    f"- `{s.ref}`，{_safe(s.period)}，{_safe(s.section)}，"
                    f"{_safe(s.locator)}，质量 {s.quality}。{_safe(s.excerpt)}"
                ]
            )
        if record.rows:
            lines += [
                "",
                "表格和说明栏片段只可整组核对。模型配对并经程序验算的本期减上期结果如下。",
                "",
            ]
            for row in record.rows:
                lines.append(f"- `{row.ref}` {_safe(row.label)}，差额 {row.change} 元。")
        lines += ["", "### 选择和排除依据", ""]
        for step in record.steps:
            query = f"。补读词 {_safe(step.query)}" if step.query else ""
            anchor = f"，围绕 `{step.anchor}`" if step.anchor else ""
            lines.append(f"- `{step.ref}` {step.role} · {step.reason}{anchor}{query}")
    lines += ["", "## 参与评估的原文和结构化观测", ""]
    for entry in evidence:
        s = entry.source
        lines += [
            f"### `{s.ref}`（{entry.kind}）",
            "",
            f"{_safe(s.period)}，{_safe(s.section)}，定位 {_safe(s.locator)}，"
            f"快照 `{s.snapshot}`。",
            "",
            "> " + "\n> ".join(_safe(line) for line in s.excerpt.splitlines()),
            "",
        ]
        if entry.basis:
            lines.append("提取时联读 " + "、".join(f"`{r}`" for r in entry.basis))
            lines.append("")
        if entry.interpretation:
            lines += [
                f"提取模型认为{_safe(entry.interpretation)} "
                f"局限为{_safe(entry.limitation)} 待核实的问题是{_safe(entry.question)}",
                "",
            ]
    lines += ["## 缺口与重复材料", ""]
    for gap in batch.receipt.gaps:
        lines.append(f"- `{gap.ref}`（{gap.reason}）{_safe(gap.question)}")
    for duplicate, target in batch.receipt.duplicates:
        lines.append(f"- `{duplicate}` 与 `{target}` 同源，未重复计入。")
    if not batch.receipt.gaps and not batch.receipt.duplicates:
        lines.append("本批没有被标记为信息不足、无关或同源重复的片段。")
    lines += [
        "",
        "## 逐项评估",
        "",
        f"假设由{_safe(plan.hypotheses_source)}于 {plan.proposed_at.isoformat()} 提出。",
        "",
    ]
    for hypothesis in plan.hypotheses:
        lines += [f"### {hypothesis.id}　{_safe(hypothesis.statement)}", ""]
        for direction, label in _DIRECTION.items():
            lines += [f"#### {label}", ""]
            group = [
                a
                for a in batch.assessments
                if a.judgment.hypothesis == hypothesis.id and a.judgment.direction == direction
            ]
            if not group:
                lines += ["本批模型未作此类判断。", ""]
            for item in group:
                j = item.judgment
                conflicts = "、".join(f"`{ref}`" for ref in j.conflicts) or "未列出"
                lines += [
                    f"- `{j.evidence}`，评估版本 {item.version}，强度 {j.strength}，"
                    f"相关性 {j.relevance}，可信度 {j.credibility}，直接性 {j.directness}。",
                    f"  - 理由为{_safe(j.rationale)}",
                    f"  - 局限为{_safe(j.limitation)} 其他可能解释是{_safe(j.alternative)}",
                    f"  - 模型标注的冲突为{conflicts}。待调查的问题是{_safe(j.question)}",
                ]
                if item.basis:
                    lines.append("  - 判断时联读 " + "、".join(f"`{r}`" for r in item.basis))
                for old in previous:
                    if (old.judgment.hypothesis, old.judgment.evidence) == (
                        hypothesis.id,
                        j.evidence,
                    ):
                        lines.append(
                            f"  - 旧版 {old.version} 为{_DIRECTION[old.judgment.direction]}，"
                            f"当时的理由为{_safe(old.judgment.rationale)}"
                        )
            lines.append("")
    lines += [
        "## 调用回执",
        "",
        f"原批次记录 {info['attempts']} 次尝试，"
        f"其中 {info['metered_attempts']} 次有用量。订阅货币成本未知。",
        "",
    ]
    for attempt in batch.attempts:
        usage = (
            f"输入 {attempt.input_tokens}，输出 {attempt.output_tokens} tokens"
            if attempt.input_tokens is not None
            else "用量 unavailable"
        )
        lines.append(
            f"- 调用 {attempt.call_id}，{attempt.prompt}，请求 `{attempt.requested_model}`，"
            f"实际模型 `{attempt.response_model or 'unavailable'}`，{usage}，"
            f"{attempt.elapsed_ms} ms，状态 {attempt.outcome}。"
        )
    return "\n".join(lines) + "\n"
