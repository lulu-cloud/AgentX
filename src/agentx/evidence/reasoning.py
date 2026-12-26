"""Two model responsibilities. All source assignment and acceptance checks stay in Python."""

import re
import unicodedata
from collections.abc import Callable

from agentx.evidence.materials import Source
from agentx.evidence.prompts import ASSESS, EXTRACT, Evaluation, Extraction
from agentx.evidence.records import (
    Assessment,
    Evidence,
    Gap,
    History,
    Review,
    admission_decision,
)
from agentx.llm import ModelError, Session, encode


def _prose(*fields: str) -> bool:
    # Quantities and dates belong ONLY in the verified quote. This is a structural guard,
    # not a proof of semantic truth. Interpretations remain explicitly model-authored.
    return all(
        text.strip()
        and not re.search(
            r"\d|[%‰]|://|(?:百|千|万)分之|[零〇一二两三四五六七八九十百千万亿]+"
            r"(?:成|倍|万|亿|元|美元|个点|个百分点|年|月|日)",
            unicodedata.normalize("NFKC", text),
        )
        and not any(unicodedata.category(c).startswith("C") for c in text)
        for text in fields
    )


def _extract_problem(result: Extraction, offered: dict[str, Source]) -> str | None:
    if (
        len(result.items) != len(offered)
        or {item.ref for item in result.items} != offered.keys()
    ):
        return "每个已提供的 ref 必须且只能使用一次。"
    for item in result.items:
        src = offered[item.ref]
        claim = item.claim
        if src.quality == "insufficient" and item.status != "insufficient":
            return "不完整的片段必须返回 insufficient，请提出补充上下文的问题。"
        if (item.status == "candidate") != (claim is not None):
            return "只有 candidate 能且必须带有 claim。"
        if not _prose(item.question):
            return "请给出简短的定性问题，不含数字和链接。"
        if claim:
            if claim.kind == "observation" and src.effective_on > src.available_at.date():
                return "未来期间的展望不可作为已发生的客观事实。"
            if (claim.quote, claim.subject, claim.period) != (
                src.passage,
                src.subject,
                src.period,
            ):
                return "逐字复制本条 text、subject 和 period，保留限定语、单位和标点。"
            if not _prose(claim.interpretation, claim.limitation):
                return "解释和局限只写定性文字，不含数字和链接。"
    return None


def _assess_problem(result: Evaluation, refs: tuple[str, ...], review: Review) -> str | None:
    pairs = {(ref, h.id) for ref in refs for h in review.hypotheses}
    if (
        len(result.items) != len(pairs)
        or {(j.evidence, j.hypothesis) for j in result.items} != pairs
    ):
        return "全部材料与假设的每种组合必须且只能出现一次。"
    for item in result.items:
        if not set(item.conflicts) <= set(refs) - {item.evidence} or len(item.conflicts) != len(
            set(item.conflicts)
        ):
            return "冲突引用只能来自其他已提供的证据，不能重复。"
        directional = item.direction in {"support", "oppose"}
        if directional != (item.strength != "none") or (
            directional and item.relevance in {"none", "unknown"}
        ):
            return "无法判断或中性时强度为 none，支持或反对须有明确相关性与强度。"
        if not _prose(item.rationale, item.limitation, item.alternative, item.question):
            return "理由、局限、其他解释和问题仅限简短定性文字，不含数字和链接。"
    return None


def _segments(sources: tuple[Source, ...]):
    """Never cut a paragraph in half or invent an offset. Each ref pins one supplied passage."""
    group, size = {}, 0
    for source in sources:
        length = len(encode(source.model_dump(mode="json")).encode())
        if group and (size + length > 6000 or len(group) >= 6):
            yield group
            group, size = {}, 0
        group[source.ref] = source
        size += length
    if group:
        yield group


def _window(review: Review) -> dict:
    if window := review.reconstruction:
        return {
            "retrospective_only": True,
            "cutoff": window.cutoff.isoformat(),
            "limits": window.limits,
        }
    return {}


def _timing(review: Review, source: Source) -> dict:
    if review.reconstruction:
        return {
            "disclosed_on": source.disclosed_on.isoformat() if source.disclosed_on else None
        }
    return {"published_at": source.published_at.isoformat()}


async def extract(
    review: Review,
    sources: tuple[Source, ...],
    llm: Session,
    authorize: Callable[[], None],
) -> tuple[list[Evidence], list[Gap]]:
    evidence, gaps = [], []
    for group in _segments(sources):
        # No current opinion, expected direction or history in the extractor input.
        data = {
            **_window(review),
            "topic": review.topic,
            "passages": [
                dict(
                    ref=s.ref,
                    subject=s.subject,
                    period=s.period,
                    section=s.section,
                    page=s.page,
                    paragraph=s.paragraph,
                    document=s.document,
                    quality=s.quality,
                    text=s.passage,
                    **(_timing(review, s) if review.reconstruction else {}),
                )
                for s in group.values()
            ],
        }

        def check(result: Extraction, offered=group):
            with llm.obs.span("evidence.validate") as status:
                problem = _extract_problem(result, offered)
                status.business_decision = (
                    "rejected"
                    if problem
                    else admission_decision(
                        any(item.claim is not None for item in result.items),
                        (item.status for item in result.items if item.claim is None),
                    )
                )
                return problem

        with llm.obs.span("evidence.extract"):
            result = await llm.complete(EXTRACT, data, tuple(group), authorize, check)
        for item in result.items:
            if item.claim is None:
                gaps.append(Gap(ref=item.ref, reason=item.status, question=item.question))
            else:
                evidence.append(
                    Evidence(
                        source=group[item.ref],
                        kind=item.claim.kind,
                        call_id=llm.attempts[-1].call_id,
                        interpretation=item.claim.interpretation,
                        limitation=item.claim.limitation,
                        question=item.question,
                    )
                )
    return evidence, gaps


async def assess(
    review: Review,
    relevant: tuple[Evidence, ...],
    history: History,
    llm: Session,
    authorize: Callable[[], None],
) -> tuple[Assessment, ...]:
    if not review.hypotheses or not relevant:
        return ()
    if len(relevant) * len(review.hypotheses) > 16:
        raise ModelError("context")  # require an explicit, smaller selection
    refs = tuple(e.source.ref for e in relevant)
    data = {
        "topic": review.topic,
        **(_window(review) or {"as_of": review.as_of.isoformat()}),
        "hypotheses": [h.model_dump() for h in review.hypotheses],
        "evidence": [
            dict(
                id=e.source.ref,
                subject=e.source.subject,
                origin=e.source.origin,
                document=e.source.document,
                section=e.source.section,
                period=e.source.period,
                effective_on=e.source.effective_on.isoformat(),
                **_timing(review, e.source),
                quote=e.source.excerpt,
                kind=e.kind,
                interpretation=e.interpretation,
                limitation=e.limitation,
            )
            for e in relevant
        ],
        "previous": [
            dict(
                evidence=ref,
                hypothesis=h.id,
                version=old.version,
                direction=old.judgment.direction,
                needs_review=history.needs_review(ref, h.id, pending=review.events),
            )
            for ref in review.recall
            for h in review.hypotheses
            if (old := history.latest.get((ref, h.id)))
        ],
    }

    def check(result: Evaluation):
        with llm.obs.span("evidence.validate") as status:
            problem = _assess_problem(result, refs, review)
            status.business_decision = "rejected" if problem else "accepted"
            return problem

    with llm.obs.span("evidence.assess"):
        result = await llm.complete(ASSESS, data, refs, authorize, check)
    assessments = []
    for item in result.items:
        old = history.latest.get((item.evidence, item.hypothesis))
        assessments.append(
            Assessment(
                judgment=item,
                version=old.version + 1 if old else 1,
                call_id=llm.attempts[-1].call_id,
            )
        )
    return tuple(
        sorted(assessments, key=lambda a: (a.judgment.evidence, a.judgment.hypothesis))
    )
