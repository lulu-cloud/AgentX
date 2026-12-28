"""Deterministic state transition, shared by model and ordinary program proposals."""

from datetime import datetime

from agentx.evidence.materials import Rejected
from agentx.evidence.records import Hypothesis
from agentx.research.context import Context
from agentx.research.model import Proposal, Question, Resolution, Snapshot, Standing


def _positions(ctx: Context, proposal: Proposal) -> tuple[Standing, ...]:
    ids = [p.hypothesis for p in proposal.positions]
    if len(ids) != len(set(ids)) or set(ids) != ctx.active.keys():
        raise Rejected("need one position per active hypothesis")
    rows = list(ctx.retired.values())
    old = {s.hypothesis.id: s for s in ctx.previous.hypotheses} if ctx.previous else {}
    ideas = []
    statements = {h.statement for h in ctx.active.values()} | {
        h.hypothesis.statement for h in rows
    }
    for item in proposal.positions:
        hid = item.hypothesis
        basis = ctx.resolve(item.cites, hypothesis=hid)
        directions = {c.direction for c in basis}
        if (
            (item.status == "supported" and "support" not in directions)
            or (item.status == "challenged" and "oppose" not in directions)
            or (item.status in ("revised", "closed") and not basis)
            or (item.status == "revised") != bool(item.replacement)
        ):
            raise Rejected("unsupported hypothesis transition")
        rows.append(
            Standing(
                hypothesis=ctx.active[hid],
                status=item.status,
                reason=item.reason,
                basis=basis,
                replaces=old[hid].replaces if hid in old else None,
            )
        )
        if item.replacement:
            ideas.append((item.replacement, hid, item.reason))
    ideas.extend((idea, None, proposal.reason) for idea in proposal.ideas)
    for index, (statement, predecessor, reason) in enumerate(ideas, 1):
        hid = f"RS.{ctx.version}.{index}"
        if (
            statement in statements
            or hid in ctx.active
            or hid in ctx.retired
            or len(statement) > 160
        ):
            raise Rejected("ambiguous new hypothesis")
        statements.add(statement)
        rows.append(
            Standing(
                hypothesis=Hypothesis(id=hid, statement=statement),
                status="pending",
                reason=reason,
                basis=(),  # The predecessor's assessments never apply to a new statement.
                replaces=predecessor,
            )
        )
    if sum(h.status not in ("closed", "revised") for h in rows) > 12:
        raise Rejected("too many open hypotheses")
    return tuple(rows)


def apply(ctx: Context, proposal: Proposal, key: str, now: datetime) -> Snapshot:
    proposal = Proposal.model_validate(proposal)
    previous = ctx.previous
    decision = proposal.decision
    if (
        (decision == "initial" and previous)
        or (decision in ("change", "maintain") and not previous)
        or (decision in ("initial", "change")) != bool(proposal.view)
        or (proposal.view and previous and proposal.view == previous.view)
    ):
        raise Rejected("inconsistent view change")
    basis = ctx.resolve(
        proposal.cites, new=bool(ctx.fresh) or decision in ("initial", "change")
    )
    outstanding = {q.id: q for q in previous.questions} if previous else {}
    resolved = []
    for answer in proposal.resolved:
        if answer.question not in outstanding:
            raise Rejected("not an open question")
        resolved.append(
            Resolution(
                question=outstanding.pop(answer.question),
                explanation=answer.explanation,
                basis=ctx.resolve(answer.cites, new=True),
            )
        )
    for index, text in enumerate(proposal.questions, 1):
        qid = f"Q{ctx.version}.{index}"
        if text in {q.text for q in outstanding.values()} | {
            answer.question.text for answer in resolved
        }:
            raise Rejected("repeated question")
        outstanding[qid] = Question(id=qid, text=text)
    if decision == "insufficient" and not outstanding:
        raise Rejected("missing open question")
    return Snapshot(
        dossier=ctx.dossier,
        version=ctx.version,
        run=ctx.review.run,
        created_at=previous.created_at if previous else now,
        updated_at=now,
        as_of=ctx.review.as_of,
        request_digest=key,
        batch_digest=ctx.batch_digest,
        previous_digest=previous.digest if previous else None,
        decision=decision,
        view=proposal.view or (previous.view if previous else "资料不足，暂不形成确定观点。"),
        reason=proposal.reason,
        new_information=proposal.new_information,
        added=ctx.added,
        reassessed=ctx.reassessed,
        basis=basis,
        hypotheses=_positions(ctx, proposal),
        resolved=tuple(resolved),
        questions=tuple(outstanding.values()),
        conditions=proposal.conditions,
    )
