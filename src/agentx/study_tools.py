"""Application-side, read-only adapters over pinned study materials and a prior dossier.

The host selects the dossier, review and shareable subset. No model-supplied path,
research identity, cut-off, policy, source version or SQL query crosses this boundary.
"""

import asyncio
import contextvars
from typing import Annotated, Literal

from pydantic import Field

from agentx.evidence.materials import Frozen, Key, Source
from agentx.evidence.service import _check_window
from agentx.llm import decode, encode, fingerprint
from agentx.research.context import Inputs
from agentx.research.service import Research
from agentx.runtime.contracts import Item, Tool
from agentx.study.materials import PackageReader, ReportPeriod


async def _local_read(fn, *args):
    """Keep the concurrency slot until a bounded read of the pinned files has ended.

    A thread cannot be stopped by cancelling its asyncio waiter. Discard late
    results and propagate cancellation only after the underlying worker exits.
    """
    loop = asyncio.get_running_loop()
    work = loop.run_in_executor(None, contextvars.copy_context().run, fn, *args)
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        while not work.done():
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not work.cancelled():
            work.exception()
        raise


class Empty(Frozen):
    pass


class Period(Frozen):
    period: Literal["all", ReportPeriod] = "all"


class Search(Period):
    keyword: Annotated[str, Field(min_length=1, max_length=80, pattern=r"\S")]


class Section(Frozen):
    ref: Key
    radius: Annotated[int, Field(ge=0, le=3)] = 0


class EvidenceRef(Frozen):
    ref: Key


def _source_item(source: Source, period: str, cutoff: str) -> Item:
    # Never shorten sentences, qualifications, units or price windows. Only the
    # redundant provenance (including component observations) is optional detail.
    label = (
        f"{source.subject} {period} 披露 {source.disclosed_on} 事后重建截至 {cutoff} "
        f"{source.quality} {source.locator} {source.section}"
    )
    if source.period != period:
        label += f" {source.period}"
    if source.fact and source.fact.unit == "ratio":
        label += " ratio 为小数"
    detail = dict(
        snapshot=source.snapshot,
        revision=source.revision,
        available_at=source.available_at.isoformat(),
        published_at=source.published_at.isoformat(),
    )
    if source.fact:
        # Full row digests and file offsets stay in the verified local export.
        if source.slot.startswith("f."):
            detail["cells"] = list(source.fact.lineage)
        else:
            rows = [decode(value) for value in source.fact.lineage]
            detail["lineage"] = [[r["day"], r["close"]] for r in rows]
            detail["fields"] = ["day", "close"]
            detail["channel"] = rows[0]["channel"]
    return Item(source.ref, f"{label}｜{source.excerpt}", encode(detail), source.pin().digest)


class Documents:
    """Exact matching on a small approved projection. Never scan ungranted rows."""

    def __init__(self, reader: PackageReader, refs: tuple[str, ...]):
        if not refs or len(set(refs)) != len(refs) or len(refs) > 64:
            raise ValueError("explicit, bounded reference subset required")
        self.reader = reader
        self._refs = tuple(refs)
        self._snapshot = reader.digest
        reader.selected()  # enforce the export’s joint market and table checks
        self._pins = {s.ref: s.pin() for s in self._read()}

    def _read(self) -> tuple[Source, ...]:
        self.reader.verify_review(self.reader.review)
        if self.reader.digest != self._snapshot:
            raise PermissionError("study changed")
        scope = self.reader.scope()
        rows = []
        for ref in self._refs:
            s = scope.read(ref, share=True)
            _check_window(self.reader.review, s)
            if (
                s.quality != "valid"
                or s.subject != f"{self.reader.plan.symbol} {self.reader.plan.company}"
            ):
                raise PermissionError("invalid study item")
            if hasattr(self, "_pins") and self._pins[ref] != s.pin():
                raise PermissionError("source changed")
            rows.append(s)
        return tuple(rows)

    def _report(self, s: Source):
        # Market sources belong to the disclosure named in the pinned export key.
        key = s.ref.partition(".")[0] if s.fact and not s.slot.startswith("f.") else s.document
        return self.reader.reports[key]

    def _matching(self, period: str):
        return tuple(
            s for s in self._read() if period == "all" or self._report(s).period == period
        )

    def _item(self, s: Source):
        return _source_item(s, self._report(s).period, str(self.reader.plan.cutoff))

    def _reports(self, rows):
        reports = {self._report(s).document: self._report(s) for s in rows}
        return tuple(
            Item(
                "report." + r.document,
                f"{r.symbol} {r.company} {r.period} 期末 {r.effective_on} "
                f"披露 {r.disclosed_on} "
                f"事后重建，观察截至 {self.reader.plan.cutoff}，仅开放部分材料。",
                f"解析版本 {r.parser}。PDF SHA256 {r.pdf_sha256}",
                r.pdf_sha256,
            )
            for r in reports.values()
        )

    async def list_reports(self, args: Empty):
        return self._reports(await _local_read(self._read))

    async def query_metrics(self, args: Period):
        return tuple(
            self._item(s)
            for s in await _local_read(self._matching, args.period)
            if s.fact and s.slot.startswith("f.")
        )

    async def query_timeseries(self, args: Period):
        return tuple(
            self._item(s)
            for s in await _local_read(self._matching, args.period)
            if s.fact and not s.slot.startswith("f.")
        )

    async def search_document(self, args: Search):
        terms = args.keyword.casefold().split()
        return tuple(
            self._item(s)
            for s in await _local_read(self._matching, args.period)
            if s.passage and any(t in (s.section + " " + s.passage).casefold() for t in terms)
        )[:6]

    def section(self, ref: str, radius: int = 0) -> tuple[Item, ...]:
        query = Section(ref=ref, radius=radius)
        rows = self._read()
        anchor = next((s for s in rows if s.ref == query.ref and s.passage), None)
        if anchor is None or not anchor.paragraph:
            return ()
        selected = sorted(
            (
                s
                for s in rows
                if s.passage
                and s.document == anchor.document
                and s.page == anchor.page
                and s.paragraph
                and abs(s.paragraph - anchor.paragraph) <= query.radius
            ),
            key=lambda s: s.paragraph,
        )
        return tuple(self._item(s) for s in selected)

    async def read_section(self, args: Section):
        return await _local_read(self.section, args.ref, args.radius)

    def tools(self, *, financial: bool = True) -> tuple[Tool, ...]:
        result = (
            Tool(
                "list_reports",
                "列出可查报告、披露日与期间。所有检索均限获准节选，未命中不证明未披露。",
                Empty,
                self.list_reports,
                requires_verify=True,
            ),
            Tool(
                "search_document",
                "原文或章节子串检索，空格分词取并集，最多6段。period 用完整报告期，缺省 all。",
                Search,
                self.search_document,
                requires_verify=True,
            ),
            Tool(
                "read_section",
                "传入原段落 ref 重读，可用 radius 补读同页前后各至多3段，仅含获准片段。",
                Section,
                self.read_section,
                requires_verify=True,
            ),
        )
        if financial:
            result += (
                Tool(
                    "query_metrics",
                    "读取财报指标及单位，period 为报告期如 2025FY、2026Q3，缺省 all。",
                    Period,
                    self.query_metrics,
                    requires_verify=True,
                ),
                Tool(
                    "query_timeseries",
                    "读取披露前后已计算的价格窗口。period 为报告期，缺省 all。",
                    Period,
                    self.query_timeseries,
                    requires_verify=True,
                ),
            )
        return result

    async def verify(self, items: tuple[Item, ...]) -> bool:
        rows = await _local_read(self._read)
        return set(items) <= set(self._reports(rows)) | {self._item(s) for s in rows}


class PriorResearch:
    """Read only a sealed prefix. Validate old assessments against the same Evidence."""

    def __init__(self, research: Research, inputs: Inputs, *, expected_digest: str):
        self.research = research
        self.inputs = inputs
        self.expected_digest = expected_digest

    async def _read(self):
        history, states = await self.research.read(self.inputs)
        self.inputs.authorize(history, share=True)
        if len(states) != len(self.inputs.reviews) or states[-1].digest != self.expected_digest:
            raise PermissionError("unexpected research revision")
        state = states[-1]
        rows = []
        for ref, entry in history.entries.items():
            if not history.active(ref):
                raise PermissionError("inactive basis")
            links = []
            for (source, hid), assessment in history.latest.items():
                if source != ref:
                    continue
                if history.needs_review(source, hid):
                    raise PermissionError("outdated assessment")
                j = assessment.judgment
                links.append(
                    f"{hid} v{assessment.version} {j.direction} {j.rationale} {j.limitation}"
                )
            rows.append(
                Item(
                    "evidence." + ref,
                    f"旧证据 {entry.source.subject} {entry.source.period} "
                    f"披露 {entry.source.disclosed_on} {entry.source.locator} "
                    f"{entry.source.section} {entry.source.excerpt} 旧评估，仅限当期 "
                    + " / ".join(links),
                    version=fingerprint([state.digest, ref]),
                )
            )
        summary = encode(
            dict(
                previous_view=state.view,
                limitations=state.reason,
                as_of=state.as_of.isoformat(),
                subjects=state.dossier.subjects,
                questions=[q.text for q in state.questions],
                hypotheses=[
                    (h.hypothesis.id, h.hypothesis.statement, h.status, h.reason)
                    for h in state.hypotheses
                ],
                evidence_refs=[row.ref for row in rows],
            )
        )
        prior = Item(
            f"research.{state.dossier.research}.v{state.version}",
            "事后重建的旧档案，待独立核查。" + summary,
            version=state.digest,
        )
        return prior, tuple(rows)

    async def get_research_state(self, args: Empty):
        prior, _ = await self._read()
        return (prior,)

    async def get_evidence(self, args: EvidenceRef):
        _, rows = await self._read()
        return tuple(x for x in rows if x.ref == args.ref)

    async def verify(self, items: tuple[Item, ...]) -> bool:
        prior, rows = await self._read()
        return set(items) <= {prior, *rows}

    def tools(self):
        return (
            Tool(
                "get_research_state",
                "读上次研究档案、旧假设、未解问题及旧证据编号。",
                Empty,
                self.get_research_state,
                requires_verify=True,
            ),
            Tool(
                "get_evidence",
                "按旧档案中的 evidence_refs 单个编号展开当时的事实、评估和局限。",
                EvidenceRef,
                self.get_evidence,
                requires_verify=True,
            ),
        )
