"""Consume the provider's read-only report export. No PDF extraction or price calculations."""

import re
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import ROUND_HALF_EVEN, Context, Decimal, DecimalException, localcontext
from hashlib import sha256
from itertools import accumulate, pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, model_validator

from agentx.evidence.materials import (
    Fact,
    Frozen,
    Key,
    Label,
    Moment,
    Positive,
    Rejected,
    Scope,
    Source,
)
from agentx.evidence.records import Hypothesis, ReadingPolicy, Reconstruction, Review
from agentx.llm import decode, encode, fingerprint
from agentx.study.finance import check_cash_table, check_metric

type Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Symbol = Annotated[str, Field(pattern=r"^[0-9]{6}\.(SZ|SH)$")]
type DecimalText = Annotated[str, Field(pattern=r"^-?[0-9]{1,24}(\.[0-9]{1,12})?$")]

MARKET_TZ = timezone(timedelta(hours=8))
LIMITS = (
    "仅供事后重建。披露日期精度为日，行情剔除披露当天，前复权时因子历史未知，未复权时可能受除权影响，不能回测。"
    "ratio 为小数比率。行情仅能描述同期现象，不可证明经营变化或财报导致涨跌。"
    "财务流量为累计，余额为期末。请结合反例及新增材料说明旧判断是否变化及原因。"
)


class Package(Frozen):
    path: Annotated[str, Field(min_length=1, max_length=4096)]
    sha256: Hash


class Choice(Frozen):
    ref: Key
    reason: Label


class Plan(Frozen):
    symbol: Symbol
    company: Label
    packages: Annotated[tuple[Package, ...], Field(min_length=1, max_length=4)]
    research: Positive
    run: Positive
    as_of: Moment
    cutoff: date
    topic: Label
    hypotheses: tuple[Hypothesis, Hypothesis]
    proposed_at: Moment
    hypotheses_source: Label
    incoming: Annotated[tuple[Choice, ...], Field(min_length=1, max_length=8)]
    recall: Annotated[tuple[Choice, ...], Field(max_length=7)] = ()
    reading: ReadingPolicy | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (
            self.proposed_at > self.as_of
            or self.cutoff > self.as_of.astimezone(MARKET_TZ).date()
        ):
            raise Rejected("invalid study times")
        if len(self.incoming + self.recall) > 8:
            raise Rejected("too many source-hypothesis pairs")
        return self

    def review(self) -> Review:
        return Review(
            research=self.research,
            run=self.run,
            as_of=self.as_of,
            topic=self.topic,
            incoming=tuple(choice.ref for choice in self.incoming),
            recall=tuple(choice.ref for choice in self.recall),
            hypotheses=self.hypotheses,
            reading=self.reading,
            reconstruction=Reconstruction(
                cutoff=self.cutoff,
                limits=LIMITS,
                proposed_at=self.proposed_at,
                hypotheses_source=self.hypotheses_source,
                selection_digest=fingerprint(self.model_dump(mode="json")),
            ),
        )


def _boolean(value: object) -> bool:
    # Literal[True] and Literal[False] alone can match integers by equality.
    if type(value) is not bool:
        raise Rejected("expected a JSON boolean")
    return value


type Retrospective = Annotated[Literal[True], BeforeValidator(_boolean)]
type NonSimulated = Annotated[Literal[False], BeforeValidator(_boolean)]


# Reuse the exact wire values when filtering an authorized report package.
ReportPeriod = Literal["2025FY", "2026Q1", "2026H1", "2026Q3"]


class ReportHeader(Frozen):
    """Only immutable identity and timing fields survive package construction."""

    version: Literal["research.report.v1"] = Field(alias="schema")
    symbol: Symbol
    company: Label
    document: Annotated[str, Field(pattern=r"^[0-9]{1,20}$")]
    period: ReportPeriod
    effective_on: date
    disclosed_on: date
    cutoff: date
    pdf_sha256: Hash
    parser: Label
    available_at: Moment
    published_at: Moment
    retrospective_only: Retrospective

    def check(self, plan: Plan) -> None:
        ends = {
            "2025FY": "2025-12-31",
            "2026Q1": "2026-03-31",
            "2026H1": "2026-06-30",
            "2026Q3": "2026-09-30",
        }
        if (
            self.symbol != plan.symbol
            or self.company != plan.company
            or self.effective_on.isoformat() != ends[self.period]
            or not self.effective_on < self.disclosed_on <= self.cutoff <= plan.cutoff
            or self.disclosed_on > self.available_at.astimezone(MARKET_TZ).date()
            or not self.available_at <= self.published_at <= plan.as_of
        ):
            raise Rejected("report identity or visibility")


class Report(ReportHeader):
    """Temporary wire representation. Do not keep its mutable dictionaries in the index."""

    outline: tuple[dict, ...]
    passages: tuple[dict, ...]
    facts: tuple[dict, ...]
    market: dict | None


class Location(Frozen):
    ref: Key
    page: Positive
    section: Label
    locator: Label


class Passage(Location):
    paragraph: Positive
    text: Annotated[str, Field(min_length=1, max_length=1200)]
    quality: Literal["valid", "insufficient"]


class Observation(Location):
    metric: Key
    label: Label
    value: DecimalText
    unit: Literal["元", "%", "倍", "百分点"]
    period: str
    lineage: tuple[str, ...]
    quality: Literal["valid"]


_FLOWS = (
    "revenue",
    "cost",
    "profit",
    "operating_cash_flow",
    "rd",
    "capex",
    "net_interest_income",
    "net_profit",
)
_BALANCES = ("receivables", "inventory", "contract_liabilities")
# V1 projection only. DataX owns the accounting definitions and calculations.
_FINANCE = {
    **{name: ("元", 1) for name in (*_FLOWS, *_BALANCES, "adjusted_profit")},
    **{f"{name}_yoy": ("%", 2) for name in _FLOWS},
    **{f"{name}_change": ("%", 2) for name in _BALANCES},
    "gross_margin": ("%", 2),
    "gross_margin_delta": ("百分点", 4),
    "net_margin": ("%", 2),
    "net_margin_delta": ("百分点", 4),
    "cash_profit_ratio": ("倍", 2),
}


def _document(report: ReportHeader, row: str, *, passage: bool) -> Source:
    item = (Passage if passage else Observation).model_validate_json(row)
    prefix = f"d{report.document}.{report.pdf_sha256[:16]}"
    locator = f"{report.document}.pdf#page={item.page}&"
    fact = paragraph = text = None
    if isinstance(item, Passage):
        paragraph, text = item.paragraph, item.text
        slot = f"p{item.page}.{paragraph}"
        if item.locator != f"{locator}paragraph={paragraph}":
            raise Rejected("passage locator")
    else:
        slot = f"f.{item.metric}"
        cell = (
            re.escape(report.document)
            + r"\.pdf#page=[1-9][0-9]*&row=[1-9][0-9]*&column=[1-9][0-9]*"
        )
        if (
            item.period != report.period
            or not item.locator.startswith(locator)
            or _FINANCE.get(item.metric) != (item.unit, len(item.lineage))
            or len(set(item.lineage)) != len(item.lineage)
            or item.locator != item.lineage[0]
            or not all(re.fullmatch(cell, loc) for loc in item.lineage)
        ):
            raise Rejected("financial fact locator")
        fact = Fact(label=item.label, value=item.value, unit=item.unit, lineage=item.lineage)
    if item.ref != f"{prefix}.{slot}":
        raise Rejected("unstable financial reference")
    return Source(
        ref=item.ref,
        origin=report.document,
        slot=slot,
        revision=1,
        document=report.document,
        snapshot=report.pdf_sha256,
        section=item.section,
        page=item.page,
        paragraph=paragraph,
        locator=item.locator,
        subject=f"{report.symbol} {report.company}",
        period=report.period,
        effective_on=report.effective_on,
        source_at=None,
        disclosed_on=report.disclosed_on,
        fetched_at=None,
        available_at=report.available_at.astimezone(MARKET_TZ),
        published_at=report.published_at,
        quality=item.quality,
        passage=text,
        fact=fact,
    )


class PriceFile(Frozen):
    version: Literal["market.v1"] = Field(alias="schema")
    symbol: Symbol
    disclosed_on: date
    cutoff: date
    retrospective_only: Retrospective
    basis: Literal["forward", "unadjusted"]
    source: Literal["archive", "tencent_unadjusted_daily"]
    file: Label
    file_sha256: Hash
    snapshot: Hash
    calendar: Label
    fetched_at: Moment | None = None
    imported_at: Moment
    computed_at: Moment
    simulated: NonSimulated


class PriceInput(Frozen):
    day: date
    line: Positive
    end_line: Positive
    row_sha256: Hash
    close: DecimalText
    value: DecimalText
    provider: str | None
    channel: Literal["archive", "tencent_unadjusted_daily"]
    json_pointer: Annotated[str, Field(pattern=r"^/bars/(0|[1-9][0-9]*)$")] | None = None
    basis: Literal["forward", "unadjusted"]


class Metric(Frozen):
    name: Key
    day: date
    start: date
    value: DecimalText
    unit: Literal["ratio", "CNY", "share"]
    definition: Label
    quality: tuple[Literal["ok"]]
    inputs: Annotated[tuple[PriceInput, ...], Field(min_length=1, max_length=64)]


# Neither authorized source carries verified volume or turnover units in v1.
_PRICE = {
    **{f"PRE_{field}": ("CNY", 1) for field in ("OPEN", "HIGH", "LOW", "CLOSE")},
    **{f"PRE_MA{n}": ("CNY", n) for n in (5, 20, 60)},
    **{f"{side}_RETURN{n}": ("ratio", n + 1) for side in ("PRE", "POST") for n in (5, 20, 60)},
    "PRE_VOLATILITY20": ("ratio", 21),
    "PRE_DRAWDOWN60": ("ratio", 60),
}


def _check_locations(lines: tuple[PriceInput, ...]) -> None:
    """A physical source can recur in several windows only for the same observation."""
    days: dict[date, PriceInput] = {}
    for line in lines:
        # Different OHLC fields share the same row. Compare its identity and close.
        normalized = line.model_copy(update={"value": line.close})
        if days.setdefault(line.day, normalized) != normalized:
            raise Rejected("conflicting price row for one day")
    unique = days.values()
    if len({row.row_sha256 for row in unique}) != len(days):
        raise Rejected("reused price row")
    if len({row.channel for row in unique}) != 1:
        raise Rejected("mixed file representation")
    if lines[0].channel == "tencent_unadjusted_daily":
        # A minified JSON file can contain all observations on one physical line.
        if len({row.json_pointer for row in unique}) != len(days):
            raise Rejected("reused price pointer")
    else:
        # CSV records may span lines and their physical order need not match trading days.
        intervals = sorted((row.line, row.end_line) for row in unique)
        if any(right[0] <= left[1] for left, right in pairwise(intervals)):
            raise Rejected("overlapping price rows")


def _check_selected_prices(sources: tuple[Source, ...]) -> None:
    """Selected windows must describe one price history per file and disclosure."""
    files: dict[str, list[PriceInput]] = {}
    windows: dict[tuple[str, date, str], tuple[date, ...]] = {}
    prices: dict[tuple[str, date], dict[str, Decimal]] = {}
    for source in sources:
        if source.page is not None or source.fact is None:
            continue
        rows = tuple(PriceInput.model_validate_json(row) for row in source.fact.lineage)
        files.setdefault(source.document, []).extend(rows)
        side, field = source.slot.split("_", 1)
        key = (source.document, source.disclosed_on, side)
        # Compare overlapping sessions starting at the disclosure boundary.
        dates = tuple(row.day for row in rows)
        if side == "PRE":
            dates = dates[::-1]
        old = windows.get(key, ())
        overlap = min(len(old), len(dates))
        if dates[:overlap] != old[:overlap]:
            raise Rejected("conflicting disclosure windows")
        if len(dates) > len(old):
            windows[key] = dates
        if len(rows) == 1:
            bar = prices.setdefault((source.document, rows[0].day), {})
            value = Decimal(source.fact.value)
            if bar.setdefault(field, value) != value:
                raise Rejected("conflicting observations of one daily field")
    for bar in prices.values():
        if "OPEN" in bar and not (
            bar.get("LOW", bar["OPEN"]) <= bar["OPEN"] <= bar.get("HIGH", bar["OPEN"])
        ):
            raise Rejected("inconsistent daily range")
    for inputs in files.values():
        _check_locations(tuple(inputs))


def _check_window_value(item: Metric) -> None:
    """Verify only an existing v1 observation. Never fill or emit a replacement metric."""
    closes = tuple(Decimal(row.close) for row in item.inputs)
    try:
        with localcontext(Context(prec=40, rounding=ROUND_HALF_EVEN)):
            if "_RETURN" in item.name:
                expected = closes[-1] / closes[0] - 1
            elif item.name.startswith("PRE_MA"):
                expected = sum(closes) / len(closes)
            elif item.name == "PRE_DRAWDOWN60":
                expected = max(
                    1 - price / peak
                    for price, peak in zip(closes, accumulate(closes, max), strict=True)
                )
            elif item.name == "PRE_VOLATILITY20":
                returns = tuple(end / start - 1 for start, end in pairwise(closes))
                mean = sum(returns) / len(returns)
                expected = (sum((x - mean) ** 2 for x in returns) / len(returns)).sqrt()
            else:
                raise Rejected("unknown price window")
            if expected.quantize(Decimal("0.00000001")) != Decimal(item.value):
                raise Rejected("price result disagrees with inputs")
    except DecimalException:
        raise Rejected("unrepresentable price window") from None


def _price_lineage(item: Metric, archive: PriceFile) -> None:
    if _PRICE.get(item.name) != (item.unit, len(item.inputs)):
        raise Rejected("unsupported metric, unit or input count")
    if len({line.provider for line in item.inputs}) != 1:
        raise Rejected("mixed price providers")
    _check_locations(item.inputs)
    observed = (archive.fetched_at or archive.imported_at).astimezone(MARKET_TZ)
    if item.day > observed.date() or (item.day == observed.date() and observed.hour < 15):
        raise Rejected("price not available when collected")
    use_close = item.name not in {"PRE_OPEN", "PRE_LOW", "PRE_HIGH"}
    for line in item.inputs:
        if (
            Decimal(line.close) <= 0
            or Decimal(line.value) <= 0
            or (use_close and Decimal(line.close) != Decimal(line.value))
        ):
            raise Rejected("price field mismatch")
    value, last = Decimal(item.value), item.inputs[-1]
    if (
        (len(item.inputs) == 1 and value != Decimal(last.value))
        or (item.unit == "CNY" and value <= 0)
        or (item.name == "PRE_HIGH" and value < Decimal(last.close))
        or (item.name == "PRE_LOW" and value > Decimal(last.close))
        or (item.name == "PRE_VOLATILITY20" and value < 0)
        or (item.name == "PRE_DRAWDOWN60" and not 0 <= value <= 1)
        or ("_RETURN" in item.name and value < -1)
    ):
        raise Rejected("invalid price observation")
    if len(item.inputs) > 1:
        _check_window_value(item)


def _market(report: ReportHeader, archive: PriceFile, row: str) -> Source:
    item = Metric.model_validate_json(row)
    raw = archive.source == "tencent_unadjusted_daily"
    expected_file = report.symbol + (".json" if raw else "_daily.csv")
    if (
        archive.file != expected_file
        or raw != (archive.basis == "unadjusted")
        or raw != (archive.fetched_at is not None)
        or (archive.fetched_at and archive.fetched_at > archive.imported_at)
        or any(
            line.channel != archive.source
            or line.basis != archive.basis
            or (line.json_pointer is not None) != raw
            or (raw and line.provider != archive.source)
            or (not raw and line.provider not in (None, "tencent_close_snapshot"))
            for line in item.inputs
        )
    ):
        raise Rejected("inconsistent price source")
    basis = "未复权" if raw else "前复权"
    dates = [line.day for line in item.inputs]
    before = item.name.startswith("PRE_") and item.day < report.disclosed_on
    after = item.name.startswith("POST_") and item.start > report.disclosed_on
    if (
        (archive.symbol, archive.disclosed_on, archive.cutoff)
        != (report.symbol, report.disclosed_on, report.cutoff)
        or not (before or after)
        or not archive.imported_at <= archive.computed_at <= report.published_at
        or dates != sorted(set(dates))
        or (dates[0], dates[-1]) != (item.start, item.day)
        or item.day > archive.cutoff
        or any(line.end_line < line.line for line in item.inputs)
    ):
        raise Rejected("price identity or event window")
    _price_lineage(item, archive)
    # Same security and disclosure date can refer to both FY and Q1 publications.
    # Use one observation group even when DataX exports two different report files.
    group = fingerprint([archive.symbol, str(archive.disclosed_on), archive.snapshot])
    return Source(
        ref=f"{report.document}.{item.name}",
        origin=group,
        slot=item.name,
        revision=1,
        document=archive.file_sha256,
        snapshot=archive.snapshot,
        section=item.definition,
        page=None,
        paragraph=None,
        locator=f"{archive.file}#{item.start}/{item.day}",
        subject=f"{report.symbol} {report.company}",
        period=f"{item.start} 至 {item.day}",
        effective_on=item.day,
        source_at=None,
        disclosed_on=report.disclosed_on,
        fetched_at=archive.fetched_at,
        available_at=archive.computed_at.astimezone(MARKET_TZ),
        published_at=report.published_at,
        quality="valid",
        passage=None,
        fact=Fact(
            label=f"{item.name}（{basis}）",
            value=item.value,
            unit=item.unit,
            lineage=tuple(encode(line.model_dump(mode="json")) for line in item.inputs),
        ),
    )


def _read(path: Path, size: int, digest: str | None = None) -> bytes:
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise Rejected("local file required")
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if len(raw) > size or (digest is not None and sha256(raw).hexdigest() != digest):
        raise Rejected("file size or digest")
    return raw


class PackageReader:
    """Check original bytes on every use. Never substitute a new file at an old path."""

    def __init__(self, plan_path: Path, *, allow_model: bool):
        self.path = plan_path
        raw = _read(plan_path, 64_000)
        self.digest = sha256(raw).hexdigest()
        self.plan = plan = Plan.model_validate_json(encode(decode(raw.decode())))
        if plan.as_of > datetime.now(UTC):
            raise Rejected("study in future")
        self.review = plan.review()
        # The digest includes selection_digest (the full plan), run, roles and window.
        # Pin the canonical value separately from either public object.
        self._approved_review = fingerprint(self.review.model_dump(mode="json"))
        self._share = frozenset(
            self.review.incoming
            + self.review.recall
            + (plan.reading.grants if plan.reading else ())
        )
        self.allow_model = allow_model
        index: dict[str, tuple[Package, ReportHeader, PriceFile | None, str, str]] = {}
        headers: dict[str, ReportHeader] = {}
        for package in plan.packages:
            data = _read(Path(package.path), 32_000_000, package.sha256)
            report = Report.model_validate_json(encode(decode(data.decode())))
            report.check(plan)
            if report.document in headers:
                raise Rejected("ambiguous document")
            header = ReportHeader.model_validate(
                report.model_dump(by_alias=True, include=set(ReportHeader.model_fields))
            )
            headers[report.document] = header.model_copy()
            price, metrics = None, ()
            if report.market is not None:
                market = report.market.copy()
                metrics = market.pop("metrics", None)
                if type(metrics) is not list:
                    raise Rejected("missing price metrics")
                price = PriceFile.model_validate_json(encode(market))
            for kind, rows in (
                ("passage", report.passages),
                ("fact", report.facts),
                ("market", metrics),
            ):
                for row in rows:
                    ref = f"{report.document}.{row['name']}" if kind == "market" else row["ref"]
                    if ref in index:
                        raise Rejected("ambiguous source")
                    # Never expose or retain mutable payloads from the verified file.
                    index[ref] = (package, header, price, kind, encode(row))
        self.reports = MappingProxyType(headers)
        self._index = MappingProxyType(index)

    def verify_review(self, review: Review) -> None:
        """A sharing grant in one role never authorizes a different review."""
        _read(self.path, 64_000, self.digest)
        for current in (review, self.review, self.plan.review()):
            if fingerprint(current.model_dump(mode="json")) != self._approved_review:
                raise PermissionError("unapproved study review")

    def scope(self) -> Scope:
        return Scope(self, self.review.research, self.review.purpose, self.review.as_of)

    def read(
        self, ref: str, *, research: int, purpose: str, as_of: datetime, share: bool
    ) -> Source:
        if (
            research != self.review.research
            or purpose != "research"
            or as_of != self.review.as_of
            or (share and (not self.allow_model or ref not in self._share))
        ):
            raise PermissionError("study access denied")
        if ref not in self._index:
            raise Rejected("missing requested ref")
        package, report, price, kind, row = self._index[ref]
        _read(self.path, 64_000, self.digest)
        _read(Path(package.path), 32_000_000, package.sha256)
        if kind == "market":
            return _market(report, price, row)
        source = _document(report, row, passage=kind == "passage")
        if self.plan.reading and source.fact:
            check_metric(source.slot[2:], source.fact.label, source.section)
        return source

    def verify_table(self, primary: tuple[Source, ...], sources: dict[str, Source]):
        policy = self.plan.reading
        if not policy or not policy.table or set(sources) != set(policy.table.refs):
            raise Rejected("unapproved table")
        return check_cash_table(policy.table, primary, sources)

    def selected(self) -> tuple[Source, ...]:
        self.verify_review(self.review)
        refs = self.review.incoming + self.review.recall
        scope = self.scope()
        sources = tuple(scope.read(ref) for ref in refs)
        _check_selected_prices(sources)
        if self.plan.reading and (table := self.plan.reading.table):
            self.verify_table(sources, {ref: scope.read(ref) for ref in table.refs})
        texts = [s for s in sources if s.passage and s.ref in self.review.incoming]
        # Match Evidence's existing extraction grouping. Do not truncate text to fit.
        if (
            not texts
            or len(texts) > 2
            or sum(len(encode(s.model_dump(mode="json")).encode()) for s in texts) > 6000
        ):
            raise Rejected("choose one or two short incoming passages")
        return sources
