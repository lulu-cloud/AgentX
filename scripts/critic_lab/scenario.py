"""Fictional dossier with real evidence versions. Scripted decisions only."""

from agentx._evidence_example import FIRST, HYPOTHESES, SECOND, TOPIC, example_reader, fake
from agentx.evidence.records import Review
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Journal
from agentx.llm import FakeModel, decode, encode, fingerprint
from agentx.memory import Access, Memory, Scope
from agentx.memory_sources import Sources
from agentx.memory_sql import SQLStore
from agentx.research.context import Context, Inputs
from agentx.research.model import Answer, Dossier, Position, Proposal
from agentx.runtime import Item, Limits, Task, Tool
from agentx.runtime.critic import (
    Claim,
    Draft,
    Issue,
    ReviewPolicy,
    Verdict,
    candidate_action,
    decision_action,
)
from agentx.runtime_memory import Experiences
from agentx.sessions import Plan
from agentx.study_tools import Empty, EvidenceRef, PriorResearch

STUDY = 12501
BATCHES = (
    (("inventory", "orders", "cost"), ()),
    (("margin",), ("orders",)),
    (("revenue", "receivables", "cash"), ("margin", "orders")),
    ((), ("inventory",)),  # No new observation. Reassess one old source.
)
GOAL = "复核盈利改善假设，检查待查问题和行情的解释边界。"
FINANCE = ("判断经营证据支持还是削弱旧假设。", "说明哪些旧问题已获得直接证据。")
MARKET = ("区分价格变化与经营证据。",)
TAPE = Item(
    "tape",
    "合成行情。青岚包装，未复权，两日收盘，元。"
    "上半年最后两个交易日收盘价从十元升至十一元，早于二季度材料发布。仅供背景。",
    version="simulated-half-year-v1",
)


def _inputs(reader, n):
    reviews = tuple(
        Review(
            research=STUDY,
            run=800 + i,
            as_of=FIRST if i == 1 else SECOND,
            topic=TOPIC,
            hypotheses=(HYPOTHESES[1],),
            incoming=new,
            recall=recall,
        )
        for i, (new, recall) in enumerate(BATCHES[:n], 1)
    )
    return Inputs(
        Dossier(research=STUDY, topic=TOPIC, subjects=("青岚包装", "包装行业")),
        reviews,
        (reader,) * n,
    )


def _first(ctx):
    cites = tuple(k for k, a in ctx.assessments.items() if a.judgment.direction == "oppose")
    reason = "订单让利与原料涨价可能挤压利润。"
    return ctx.bind(
        Proposal(
            decision="initial",
            view="补库伴随让利，盈利仍有压力。",
            reason=reason,
            new_information=reason,
            cites=cites,
            positions=(
                Position(
                    hypothesis="H2",
                    status="challenged",
                    reason=reason,
                    cites=cites,
                    replacement=None,
                ),
            ),
            ideas=(),
            resolved=(),
            questions=("毛利率是否改善？", "期后到期应收能否收回？"),
            conditions=("核对毛利率与回款。",),
        )
    )


def _tools(*calls):
    return dict(
        action="tools",
        calls=[dict(name=name, arguments=encode(args)) for name, args in calls],
        answer="",
        refs=[],
        question="",
        options=[],
        reason="",
    )


def _claim(kind, text, refs, criterion):
    return Claim(kind=kind, text=text, refs=list(refs), covers=[criterion])


def _financial_claims(visible, alternate):
    # The script learns A* aliases from the actual material projection.
    ids = {
        decode(item["summary"])["source"]["id"]: key
        for key, item in visible.items()
        if key.startswith("A")
    }
    if (
        "inventory" in ids
        and "cash" in ids
        and decode(visible[ids["inventory"]]["summary"])["assessment"]["fresh"]
    ):
        return [
            _claim(
                "uncertainty",
                "复核旧库存没有新增经营证据，维持上版回款疑虑。",
                [ids[k] for k in ("inventory", "margin", "cash", "receivables")],
                1,
            ),
            _claim("uncertainty", "库存不能替代期后回款明细。", [ids["inventory"]], 2),
        ]
    if "cash" in ids:
        reason = (
            "毛利回升但应收增速高于收入，经营现金流下降，盈利质量存疑。"
            if not alternate
            else "经营现金流下降且应收增长较快，毛利回升仍不足以消除回款疑虑。"
        )
        return [
            _claim(
                "counterevidence",
                reason,
                [ids[k] for k in ("revenue", "cash", "receivables", "margin")],
                1,
            ),
            _claim(
                "uncertainty",
                "现金流走弱不能确认期后到期账款的回收情况。",
                [ids["receivables"], ids["cash"]],
                2,
            ),
        ]
    if "margin" in ids:
        return [
            _claim(
                "inference",
                "毛利率回升支持盈利改善，促销影响能否消退仍待核实。",
                [ids["margin"], ids["orders"]],
                1,
            ),
            _claim("fact", "本期毛利率已回升。", [ids["margin"]], 2),
        ]
    return [
        _claim("inference", "旧订单折价使盈利承压。", ["evidence.orders"], 1),
        _claim("inference", "旧订单折价说明本期毛利率没有改善。", ["evidence.orders"], 2),
    ]


def _review(review):
    claims = review["candidate"]["claims"]
    verdict, issues = "PASS", []
    if review["level"] == "global" and claims[0]["refs"] == ["tape"]:
        verdict = "REJECT"
        issues = [
            Issue(
                code="CAUSALITY",
                criterion=1,
                claim=1,
                refs=["tape"],
                reason="行情早于二季度材料发布，不能证明公司盈利。",
                suggestion="保留行情的时间限制，撤回因果推断。",
            )
        ]
    elif claims[0]["refs"] == ["evidence.orders"]:
        verdict = "NEED_MORE_EVIDENCE"
        issues = [
            Issue(
                code="MISSING",
                criterion=2,
                claim=2,
                refs=["evidence.orders"],
                reason="上期折价订单不能说明本期实际毛利率。",
                suggestion="调用 read_financials 核实本期报告和最新评估。",
            )
        ]
    return decision_action(
        Verdict(
            verdict=verdict,
            issues=issues,
            basis=issues[0].reason
            if issues
            else "提供了对应的原文，结论限定在可见的证据范围内。",
        )
    )


def _model(request, variant):
    data = decode(request.data)
    review = data["review"]
    if request.name == "runtime_review":
        return _review(review)
    if review["level"] == "global":
        parts = {s["key"]: s["draft"]["claims"] for s in review["steps"]}
        claims = [Claim.model_validate(c) for c in parts["finance"]]
        if variant == "veto":  # deliberately bad synthesis of two good local answers
            claims[0] = _claim("inference", "价格上涨足以证明盈利能力将改善。", ["tape"], 1)
        claims.append(Claim.model_validate({**parts["price"][0], "covers": [3]}))
    elif data["tools"][0]["name"] == "market":
        if not data["items"]:
            return _tools(("market", {}))
        claims = [
            _claim("uncertainty", "收盘价上涨早于二季度材料，不能证明盈利改善。", ["tape"], 1)
        ]
    else:
        visible = {row["ref"]: row for row in data["items"]}
        if "evidence.orders" not in visible:
            return _tools(
                ("get_evidence", {"ref": "evidence.orders"}),
                ("search_memory", {"question": "如何复核折价促销对盈利的影响？"}),
            )
        if review["feedback"] and not any(k.startswith("A") for k in visible):
            return _tools(("read_financials", {}))
        claims = _financial_claims(visible, variant == "alternative")
    return candidate_action(Draft(claims=claims))


class Study:
    """Use one sealed Evidence prefix per version, including after a process restart."""

    def __init__(self, app, n):
        self.app = app
        self.reader = example_reader()
        self.reader.research = STUDY
        self.inputs = _inputs(self.reader, n)
        self.n = n

    async def add_batch(self):
        service = EvidenceService(self.reader, Journal(self.app.sessions), fake(), self.app.obs)
        await service.register(self.inputs.reviews[-1])
        if self.n == 1:
            history, states = await self.app.read(self.inputs)
            if states:
                raise ValueError("new synthetic study required")
            await self.app.update(
                self.inputs, _first(Context(self.inputs.dossier, history, None))
            )

    async def open(self):
        history, states = await self.app.read(self.inputs)
        self.inputs.authorize(history, share=True)
        previous = states[self.n - 2]
        self.ctx = Context(self.inputs.dossier, history, previous)
        self.prior = PriorResearch(
            self.app, _inputs(self.reader, self.n - 1), expected_digest=previous.digest
        )
        self.old = await self.prior.get_research_state(Empty())
        orders = await self.prior.get_evidence(EvidenceRef(ref="evidence.orders"))
        data = self.ctx.data()
        sources = {e["id"]: e for e in data["evidence"]}
        self.rows = []
        for row in data["assessments"]:
            ref = row["evidence"]
            value = dict(
                source=sources[ref], assessment=row, locator=history.entries[ref].source.locator
            )
            self.rows.append(
                Item(
                    row["id"],
                    encode(value),
                    version=fingerprint([self.ctx.batch_digest, value]),
                )
            )
        self.allowed = {*self.rows, *self.old, *orders, TAPE}
        return self

    async def verify(self, items):
        self.inputs.authorize(self.ctx.history, share=True)
        return set(items) <= self.allowed

    def plan(self, variant):
        async def report(_):
            return tuple(self.rows)

        async def prices(_):
            return (TAPE,)

        # Exercise a real read of an empty, isolated partition. No Memory writes.
        scope = Scope(
            user="tester", app="critic", space="lab", grant="fixture", simulation=True
        )
        access = Access(scope=scope, actor="tester", role="reader", model=True)
        memory = Memory(SQLStore(self.app.sessions), Sources(scope), self.app.obs, access)
        methods = Experiences(memory, "研究复核", "青岚包装")
        tools = (
            self.prior.tools()[1],
            methods.tool(),
            Tool(
                "read_financials",
                "核实财报原文、指标和评估",
                Empty,
                report,
                requires_verify=True,
            ),
            Tool("market", "读取授权的合成行情", Empty, prices, requires_verify=True),
        )

        def task(key, criteria, allowed, initial=(), after=()):
            return Task(
                key,
                " ".join(criteria),
                allowed,
                initial=initial,
                depends_on=after,
                verify=self.verify,
                require_refs=True,
                scope=self.ctx.previous.digest,
                review=ReviewPolicy(
                    objective=GOAL,
                    criteria=criteria,
                    support=() if key == "price" or self.n == 4 else (1,),
                    context_tools=tuple(t for t in allowed if t == "search_memory"),
                    level="global" if after else "step",
                    required_tools=tuple(t for t in allowed if t != "read_financials"),
                ),
            )

        return Plan(
            FakeModel(lambda request: _model(request, variant)),
            tools,
            (
                task("finance", FINANCE, tuple(t.name for t in tools[:-1]), self.old),
                task("price", MARKET, ("market",)),
                task("synthesis", FINANCE + MARKET, (), after=("finance", "price")),
            ),
            limits=Limits(max_calls=16, max_iterations=16, tokens=16 * 65536),
        )

    def bind(self, proposal):
        # Only the application's authorized get_proposal result may enter this function.
        draft = Draft.model_validate(proposal["draft"])
        finding, answer, background = draft.claims
        aliases = {row.ref: row.version for row in self.rows}
        refs = tuple(dict.fromkeys(finding.refs + answer.refs))
        if (
            not refs
            or not finding.refs
            or not answer.refs
            or background.refs != ["tape"]
            or any(c.covers != [i] for i, c in enumerate(draft.claims, 1))
            or any(k not in aliases or proposal["versions"].get(k) != aliases[k] for k in refs)
            or proposal["versions"].get("tape") != TAPE.version
        ):
            raise PermissionError("different evidence projection")
        ctx = self.ctx
        # Explicit application rule for this synthetic question. An adverse new
        # assessment blocks upgrading H2 even when another new fact supports it.
        # Re-evaluating an old source alone cannot change the previous position.
        cited = ctx.resolve(finding.refs, hypothesis="H2", new=True)
        incoming = {c.evidence: c.direction for c in cited if c.evidence in ctx.added}
        if set(incoming) != set(ctx.added):
            raise PermissionError("missing new observation")
        directions = set(incoming.values())
        insufficient = not directions.intersection({"support", "oppose"})
        if insufficient:
            status, expected = ctx.previous.hypotheses[0].status, "uncertainty"
        elif "oppose" in directions:
            status, expected = "challenged", "counterevidence"
        else:
            status, expected = "supported", "inference"
        if finding.kind != expected:
            raise PermissionError("claim incompatible with assessment direction")
        resolved = ()
        if answer.kind == "fact":
            [question] = [q for q in ctx.previous.questions if q.text == "毛利率是否改善？"]
            if [r.evidence for r in ctx.resolve(answer.refs, new=True)] != ["margin"]:
                raise PermissionError("no direct answer to the open question")
            resolved = (
                Answer(question=question.id, explanation=answer.text, cites=tuple(answer.refs)),
            )
        return ctx.bind(
            Proposal(
                decision="insufficient" if insufficient else "change",
                view=None if insufficient else finding.text,
                reason=finding.text,
                new_information=answer.text,
                cites=refs,
                positions=(
                    Position(
                        hypothesis="H2",
                        status=status,
                        reason=finding.text,
                        cites=tuple(finding.refs),
                        replacement=None,
                    ),
                ),
                ideas=(),
                resolved=resolved,
                questions=(),
                conditions=("核对期后回款和到期账龄。",),
            )
        )
