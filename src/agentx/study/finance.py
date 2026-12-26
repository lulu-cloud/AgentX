"""Consumer checks for selected v1 facts and a narrow, explicitly pinned comparison.

No new PDF parsing, fallback data, or replacement facts. Unrecognized layouts stop.
"""

import re
import unicodedata
from decimal import ROUND_HALF_UP, Context, Decimal, localcontext

from agentx.evidence.materials import Rejected, Source
from agentx.evidence.prompts import RowMatch
from agentx.evidence.records import TableRefs

_NET = "经营活动产生的现金流量净额"
_PURCHASE = "购买商品、接受劳务支付的现金"
_INCOME = {
    "revenue": "营业收入",
    "cost": "营业成本",
    "profit": "归母净利润",
    "net_profit": "净利润（含少数股东）",
    "rd": "研发费用",
    "net_interest_income": "利息净收入",
}
_CASH = {"operating_cash_flow": _NET, "capex": "购建固定资产等支付的现金（流出额）"}
_BALANCE = {
    "inventory": "存货",
    "receivables": "应收账款",
    "contract_liabilities": "合同负债",
}
_RATIOS = {"gross_margin": "毛利率", "net_margin": "净利率（含少数股东）"}
_SUMMARY = "主要会计数据和财务指标"


def _meaning(metric: str) -> tuple[str, str]:
    """Full-match the accounting subject and horizon, not just a shared unit."""
    if metric == "adjusted_profit":
        return _SUMMARY, "扣非归母净利润（年初至期末累计）"
    if metric == "cash_profit_ratio":
        return "现金流量表", "经营现金流净额/净利润（含少数股东）（累计）"
    if (name := metric.removesuffix("_change")) in _BALANCE:
        suffix = "（期末）" if name == metric else "（期末较(?:期初|上年末)变动）"
        return "资产负债表", _BALANCE[name] + suffix
    if (name := metric.removesuffix("_delta")) in _RATIOS:
        suffix = "（累计）" if name == metric else "累计同比变化"
        return "利润表", _RATIOS[name] + suffix
    name = metric.removesuffix("_yoy")
    suffix = "（年初至期末累计）" if name == metric else "（年初至期末累计同比）"
    if name in _CASH:
        return "现金流量表", _CASH[name] + suffix
    return "利润表", _INCOME[name] + suffix


def check_metric(metric: str, label: str, section: str):
    # The v1 adapter has already checked the metric id, unit, cell count and period.
    statement, pattern = _meaning(metric)
    if statement != _SUMMARY:
        statement = (
            r"(?:[0-9]+、)?(?:未经审计)?合并(?:及公司|年初到报告期末)?"
            + statement
            + r"(?:–按中国会计准则编制)?(?:\(续\)|（续）)?"
        )
    if not re.fullmatch("合并" + pattern, label) or not re.fullmatch(statement, section):
        raise Rejected("financial subject or consolidation mismatch")


_NUMBER = r"(-?(?:[0-9]{1,3}(?:,[0-9]{3}){1,7}|[0-9]{1,24})(?:\.[0-9]{1,2})?)"


def _amounts(s: Source, subject: str) -> tuple[Decimal, Decimal]:
    row = re.fullmatch(subject + r"\s+" + _NUMBER + r"\s+" + _NUMBER, s.passage)
    if not row:
        raise Rejected("wrong comparison subject or columns")
    return tuple(Decimal(n.replace(",", "")) for n in row.groups())


# An export may misread a footnote number as a section. Accept only numbering
# debris shared by both rows, never a different title, scope, unit or period.
_ORDINAL = r"(?:[0-9]{1,3}|[一二三四五六七八九十百]{1,5})"
_NUMBERING = re.compile(rf"{_ORDINAL}[、.][（(]?{_ORDINAL}[）)]?")
_NOTE_SECTION = re.compile(
    r"(?:[0-9]+、)?(?:主要)?(?:财务数据|财务指标|现金流量)?(?:同比)?变动(?:情况|说明)"
)
_BASE_PERIOD = r"(?:上年(?:度)?|去年)(?:同期)?"
_COMPARISON = re.compile(
    rf"(?:与|和|同){_BASE_PERIOD}(?:相比|比较|对比)|(?:较|比|相比于?|对比){_BASE_PERIOD}"
)
_OTHER_SCOPE = re.compile(
    r"母公司|本部|(?:子|孙|分|联营|合营|参股)(?:公司|企业)|分部|个别报表|单体|非合并|未合并|"
    r"(?:本|单|当|前|上|下|第?[一二三四1-4])季|[Qq][1-4]|(?:当|单|本|上)月|"
    r"上期|上年|去年|前期|[0-9]{4}年|单位|币种|美元|港元|资产负债表|利润表|"
    r"(?<![0-9零一二两三四五六七八九十百千万])[万亿千]元"
)


def _conflicting_scope(prefix: str) -> bool:
    # Strip only explicit comparisons. A prior period acting as the subject
    # or a narrower reporting entity still conflicts, even with matching values.
    text = "".join(unicodedata.normalize("NFKC", prefix).split())
    return bool(_OTHER_SCOPE.search(_COMPARISON.sub("", text)))


def check_cash_table(
    spec: TableRefs,
    primary: tuple[Source, ...],
    sources: dict[str, Source],
) -> tuple[RowMatch, ...]:
    """Only the approved two-row, current vs prior, yuan-denominated projection."""
    if len(spec.rows) != 2 or len(spec.notes) not in (0, 3):
        raise Rejected("unsupported table projection")
    title, unit, columns, paid, net, *notes = (sources[ref] for ref in spec.refs)
    if (
        not all(s.passage for s in sources.values())
        or len({(s.document, s.snapshot, s.period) for s in sources.values()}) != 1
        or len({s.page for s in (title, unit, columns, paid, net)}) != 1
        or not title.paragraph
        < unit.paragraph
        < columns.paragraph
        < paid.paragraph
        < net.paragraph
        or not re.fullmatch(r"(?:[0-9]+、)?合并现金流量表", title.passage)
        or any(s.section != title.passage for s in (title, unit, columns))
        or paid.section != net.section
        or (paid.section != title.passage and not _NUMBERING.fullmatch(paid.section))
        or unit.passage != "单位：元"
        or columns.passage != "项目 附注 本期金额 上期金额"
    ):
        raise Rejected("table header, order, unit or period mismatch")
    facts = {
        s.slot: s
        for s in primary
        if (s.document, s.snapshot, s.period) == (net.document, net.snapshot, net.period)
    }
    amount = facts.get("f.operating_cash_flow")
    growth = facts.get("f.operating_cash_flow_yoy")
    cell = f"{net.document}.pdf#page={net.page}&row={net.paragraph}&column="
    if (
        not amount
        or not growth
        or (
            amount.section != title.passage
            or growth.section != title.passage
            or amount.fact.lineage != (cell + "2",)
            or growth.fact.lineage != (cell + "2", cell + "3")
        )
    ):
        raise Rejected("unbound table observation")
    with localcontext(Context(prec=60, rounding=ROUND_HALF_UP)):
        current, previous = _amounts(net, _NET)
        out, before = _amounts(paid, _PURCHASE)
        if (
            previous <= 0
            or min(out, before) < 0
            or Decimal(amount.fact.value) != current
            or Decimal(growth.fact.value)
            != ((current / previous - 1) * 100).quantize(Decimal("0.000001"))
        ):
            raise Rejected("cash amounts disagree with reported observations")
        if notes:
            _check_note(notes, net, out - before, current, previous)
        return (
            RowMatch(ref=paid.ref, label=_PURCHASE, change=format(out - before, "f")),
            RowMatch(ref=net.ref, label=_NET, change=format(current - previous, "f")),
        )


def _check_note(notes, net, out_change, current, previous):
    # Reconcile the two halves only against the independently selected table.
    # Never create a new passage, paste fragments into a quote, or infer a row by distance.
    left, middle, right = notes
    if (
        len({(s.page, s.section) for s in notes}) != 1
        or not _NOTE_SECTION.fullmatch(left.section)
        or left.page == net.page
        or middle.paragraph != left.paragraph + 1
        or right.paragraph != middle.paragraph + 1
        or not middle.passage.startswith(net.passage + " ")
    ):
        raise Rejected("unbound explanatory fragments")
    percent = ((current / previous - 1) * 100).quantize(Decimal("0.01"))
    note = re.search(
        _PURCHASE + r"同比(增加|减少)约([0-9]{1,16}\.[0-9]{2})亿元。$",
        left.passage + right.passage,
    )
    if note and _conflicting_scope(note.string[: note.start()]):
        raise Rejected("conflicting explanatory scope")
    if (
        middle.passage != f"{net.passage} {percent}%"
        or not note
        or not note.start() < len(left.passage) < note.start() + len(_PURCHASE)
        or Decimal(note[2]) * (1 if note[1] == "增加" else -1)
        != (out_change / 100_000_000).quantize(Decimal("0.01"))
    ):
        raise Rejected("cash explanation disagrees with table")
