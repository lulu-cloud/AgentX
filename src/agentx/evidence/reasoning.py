"""Two model responsibilities. All source assignment and acceptance checks stay in Python."""

import re
import unicodedata
from collections.abc import Callable

from agentx.evidence.materials import Source
from agentx.evidence.prompts import (
    ASSESS,
    EXTRACT,
    READ_ASSESS,
    READ_EXTRACT,
    Evaluation,
    Extraction,
    Judgment,
    ReadingEvaluation,
    ReadingExtraction,
)
from agentx.evidence.reading import Reading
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


def _reading_prose(*fields: str) -> bool:
    for text in fields:
        if _prose(text):
            continue
        # Only reconsider a rejected field containing a same-period comparison.
        # Never alter the stored text or interpret 合同一年度 as an identity.
        view = re.sub(r"(?<!合)同一(?=年度|月份|日期)", "同", text)
        if view == text or not _prose(view):
            return False
        # Exclude unambiguous lexical uses. Any remaining numeral blocks
        # the exception, regardless of its classifier or position in the field.
        rest = re.sub(r"一致|一次性|统一|唯一", "", view)
        # NFKC can expose a numeral or turn a Roman numeral into plain letters.
        for form in (rest, unicodedata.normalize("NFKC", rest)):
            if any(c.isnumeric() or c in "两俩半" for c in form):
                return False
    return True


def _extract_problem(result: Extraction, offered: dict[str, Source]) -> str | None:
    prose = _reading_prose if isinstance(result, ReadingExtraction) else _prose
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
        if not prose(item.question):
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
            if not prose(claim.interpretation, claim.limitation):
                return "解释和局限只写定性文字，不含数字和链接。"
    return None


def _assess_problem(
    result: Evaluation, refs: tuple[str, ...], review: Review, extra: tuple[str, ...] = ()
) -> str | None:
    prose = _reading_prose if isinstance(result, ReadingEvaluation) else _prose
    pairs = {(ref, h.id) for ref in refs for h in review.hypotheses}
    if (
        len(result.items) != len(pairs)
        or {(j.evidence, j.hypothesis) for j in result.items} != pairs
    ):
        return "全部材料与假设的每种组合必须且只能出现一次。"
    for item in result.items:
        if not set(item.conflicts) <= set((*refs, *extra)) - {item.evidence} or len(
            item.conflicts
        ) != len(set(item.conflicts)):
            return "冲突引用只能来自其他已提供的证据，不能重复。"
        directional = item.direction in {"support", "oppose"}
        if directional != (item.strength != "none") or (
            directional and item.relevance in {"none", "unknown"}
        ):
            return "无法判断或中性时强度为 none，支持或反对须有明确相关性与强度。"
        if not prose(item.rationale, item.limitation, item.alternative, item.question):
            return "理由、局限、其他解释和问题仅限简短定性文字，不含数字和链接。"
    return None


_PARTY = r"(?:公司|管理层|报告|全文|年报|季报|半年报)"
_DENIAL = re.compile(
    r"(?:未|没有|从未|不曾|并无|无)"
    r"(?:对[^,。;!?]{1,12}?(?:作出?|做出?|进行|予以))?"
    r"(?:能|曾|有|作出?|做出?|进行|予以|见|发现|任何|相应|相关|明确|具体|直接|"
    r"实际|正式|充分|详细|公开|进一步){0,6}"
    r"(?:披露|交代|说明|提[到及]|公布|透露|发生)"
    rf"|{_PARTY}(?:也|并)?(?:未|没有)(?:提供|给出)"
    r"|(?:不存在|完全没有|无任何)(?:相关)?(?:证据|信息|风险)"
    r"|(?:not|never|no|n't)(?:been|any)?(?:disclos|mention|report)"
)
_LOCAL = re.compile(
    r"(?:但|然而|同时|此外)?(?:在)?"
    r"(?:(?:本|该|这段|本批|所给|给定|当前|当前提供的|已提供的|提供的|这些|上述)?"
    r"(?:材料|片段|段落|摘录|引文|上下文|证据|指标|观测|原文|说明|附注)"
    r"|本批|[a-z\u3400-\u9fff]{1,10}?(?:汇总项|指标|观测值))(?:中|内)?"
)
_CONTINUATION = re.compile(r"(?:但|却|也|亦|并|仍|且|还|尚|同时|均|则){0,3}")
_DISCLAIMER = re.compile(
    r"(?:不能|不可|无法|不足以|不能够|不应)(?:仅)?(?:据此|由此)?"
    r"(?:断言|认定|推断|说明|证明|得出|判断|推出|认为|确定)"
    rf"(?:该)?{_PARTY}?(?:对此)?(?:并)?$"
)


def _overreach(*fields: str) -> bool:
    # A comma can continue a statement about an excerpt. Do not carry that
    # qualifier past a new subject, a sentence boundary or into another field.
    for field in fields:
        text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", field)).casefold()
        for sentence in re.split(r"[。.;!?！？]", text):
            previous_local = False
            for clause in sentence.split(","):
                subject = _LOCAL.match(clause)
                scoped = subject is not None and not re.search(_PARTY, subject[0])
                local = scoped
                for match in _DENIAL.finditer(clause):
                    prefix = clause[: match.start()]
                    if _DISCLAIMER.search(prefix):
                        continue
                    if scoped and prefix.startswith(subject[0]):
                        prefix = prefix[subject.end() :]
                    elif not previous_local:
                        return True
                    if not _CONTINUATION.fullmatch(prefix) or match[0].endswith("发生"):
                        return True
                    local = True
                previous_local = local
    return False


def _additional(items, allowed: set[str]) -> bool:
    return len(items) == len(set(items)) and set(items) <= allowed


def _reading_extract(result: ReadingExtraction, reading: Reading) -> str | None:
    refs = {s["id"] for s in reading.context}
    for item in result.items:
        if not _additional(item.also, refs) or (not item.claim and item.also):
            return "also 只能列入实际参考的不重复辅助段落，未采纳时填空列表。"
        if item.lookup is not None and (
            not 1 <= len(item.lookup.strip()) <= 24
            or item.lookup.strip() != item.lookup
            or not _prose(item.lookup)
        ):
            return "lookup 限一个不带数字的短关键词、章节或邻段请求，最多二十四字。"
        if _overreach(
            item.question,
            *([item.claim.interpretation, item.claim.limitation] if item.claim else []),
        ):
            return "仅指出本批所给材料的局限，不推断整份报告或公司披露情况。"
    return None


def _reading_assess(
    result: ReadingEvaluation, refs: tuple[str, ...], reading: Reading
) -> str | None:
    available = set(refs) | {s["id"] for s in reading.context}
    if len(result.rows) != len(reading.matches) or set(result.rows) != set(reading.matches):
        return "请逐项核对表格行名和本期减上期的差额。无表时 rows 为空列表。"
    for j in result.items:
        if not _additional(j.also, available - {j.evidence}) or (
            j.uses_table and reading.table is None
        ):
            return "also 只能列其他有效依据。无表格不得标记使用表格。"
        if _overreach(j.rationale, j.limitation, j.alternative, j.question):
            return "只讨论本批已给材料，无法代替全报告检查。"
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
    reading: Reading | None = None,
) -> tuple[list[Evidence], list[Gap]]:
    evidence, gaps = [], []
    groups = list(_segments(sources))
    if reading and len(groups) > 1:
        raise ModelError("context")
    for group in groups:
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

        extra = ()
        if reading:
            data["context"] = list(reading.context)
            extra = tuple(s["id"] for s in reading.context)

        def check(result: Extraction, offered=group):
            with llm.obs.span("evidence.validate") as status:
                problem = _extract_problem(result, offered)
                if not problem and reading:
                    problem = _reading_extract(result, reading)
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
            result = await llm.complete(
                READ_EXTRACT if reading else EXTRACT, data, (*group, *extra), authorize, check
            )
        for item in result.items:
            if reading and item.lookup:
                reading.requests.append((item.ref, item.lookup))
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
                        basis=item.also if reading else (),
                    )
                )
    return evidence, gaps


async def assess(
    review: Review,
    relevant: tuple[Evidence, ...],
    history: History,
    llm: Session,
    authorize: Callable[[], None],
    reading: Reading | None = None,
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
                interpretation=None
                if e.basis and e.source.ref in review.recall
                else e.interpretation,
                limitation=None if e.basis and e.source.ref in review.recall else e.limitation,
                **({"field": e.source.field.model_dump()} if e.source.field else {}),
                **({"also": e.basis} if e.basis and e.source.ref not in review.recall else {}),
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

    extra = ()
    if reading:
        reading.recall()
        data["context"] = reading.context
        extra = tuple(s["id"] for s in reading.context)
        if reading.table:
            data["table"] = reading.table

    def check(result: Evaluation):
        with llm.obs.span("evidence.validate") as status:
            problem = _assess_problem(result, refs, review, extra)
            if not problem and reading:
                problem = _reading_assess(result, refs, reading)
            status.business_decision = "rejected" if problem else "accepted"
            return problem

    with llm.obs.span("evidence.assess"):
        result = await llm.complete(
            READ_ASSESS if reading else ASSESS,
            data,
            (*refs, *reading.extra) if reading else refs,
            authorize,
            check,
        )
    assessments = []
    for item in result.items:
        old = history.latest.get((item.evidence, item.hypothesis))
        assessments.append(
            Assessment(
                judgment=Judgment.model_validate(
                    item.model_dump(include=set(Judgment.model_fields))
                ),
                basis=(
                    (*item.also, *(reading.policy.table.refs if item.uses_table else ()))
                    if reading
                    else ()
                ),
                version=old.version + 1 if old else 1,
                call_id=llm.attempts[-1].call_id,
            )
        )
    return tuple(
        sorted(assessments, key=lambda a: (a.judgment.evidence, a.judgment.hypothesis))
    )
