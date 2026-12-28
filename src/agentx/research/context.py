"""Only an exact sequence of authorized, committed Evidence batches can ground a dossier."""

from dataclasses import dataclass

from agentx.evidence.materials import Reader, Rejected, Scope
from agentx.evidence.records import Assessment, History, Review
from agentx.evidence.service import _check_window
from agentx.evidence.store import Journal, _digest
from agentx.llm import fingerprint
from agentx.research.model import Citation, Dossier, ProgramProposal, Proposal, Snapshot


def events(review: Review) -> list[dict]:
    # Only the already authorized identities and action, never a free-form reason.
    return [
        e.model_dump(mode="json", include={"target", "action", "related"})
        for e in review.events
    ]


@dataclass(frozen=True)
class Inputs:
    dossier: Dossier
    reviews: tuple[Review, ...]
    readers: tuple[Reader, ...]

    def __post_init__(self):
        if not self.reviews or len(self.reviews) != len(self.readers):
            raise Rejected("missing review or reader")

    def scopes(self) -> tuple[Scope, ...]:
        case = Dossier.model_validate(self.dossier)
        if len(set(case.subjects)) != len(case.subjects) or case.topic != self.reviews[0].topic:
            raise Rejected("invalid research scope")
        scopes = []
        last = None
        for reader, review in zip(self.readers, self.reviews, strict=True):
            review = Review.model_validate(review)
            current = review.reconstruction
            if (
                review.research != case.research
                or (last and last.as_of > review.as_of)
                or (last and bool(last.reconstruction) != bool(current))
                or (last and current and last.reconstruction.cutoff > current.cutoff)
            ):
                raise Rejected("different research or future batch")
            if verify := getattr(reader, "verify_review", None):
                verify(review)
            scopes.append(Scope(reader, case.research, review.purpose, review.as_of))
            last = review
        return tuple(scopes)

    async def load(self, journal: Journal) -> History:
        scopes = self.scopes()
        history = await journal.history(
            scopes[-1], by_revision=tuple(zip(self.reviews, scopes, strict=True))
        )
        if tuple(b.receipt.request for b in history.batches) != self.reviews:
            raise Rejected("missing or different evidence batch")
        self.authorize(history)
        return history

    def authorize(self, history: History, *, share: bool = False) -> None:
        for scope, batch in zip(self.scopes(), history.batches, strict=True):
            receipt = batch.receipt
            for pin in receipt.pins:
                source = scope.verify(pin, share=share)
                if source.subject not in self.dossier.subjects:
                    raise PermissionError("subject outside dossier")
                _check_window(receipt.request, source)
            if any(entry.source.pin() not in receipt.pins for entry in batch.entries):
                raise Rejected("unpinned evidence")
            pins = {pin.ref for pin in receipt.pins}
            for event in receipt.request.events:
                if event.target not in pins or (event.related and event.related not in pins):
                    raise Rejected("unpinned event reference")


class Context:
    """Aliases are positions in immutable history. Superseded ids never get recycled."""

    def __init__(self, dossier: Dossier, history: History, previous: Snapshot | None):
        self.dossier, self.history, self.previous = dossier, history, previous
        self.batch = history.batches[-1]
        self.version = self.batch.receipt.revision
        self.review = self.batch.receipt.request
        self.batch_digest = _digest(self.batch)
        self.added = tuple(e.source.ref for e in self.batch.entries)
        self.reassessed = tuple(r for r in self.batch.receipt.assessed if r not in self.added)
        self.retired = {}
        self.active = {}
        if previous:
            for item in previous.hypotheses:
                if item.status in ("closed", "revised"):
                    self.retired[item.hypothesis.id] = item
                else:
                    self.active[item.hypothesis.id] = item.hypothesis
        self.assessments: dict[str, Assessment] = {}
        self.fresh = set()
        seen = {}
        index = 0
        for batch in history.batches:
            hypotheses = batch.receipt.request.hypotheses
            for h in hypotheses:
                if (
                    history.hypotheses[h.id] != h
                    or self.active.get(h.id, h) != h
                    or (h.id in self.retired and self.retired[h.id].hypothesis != h)
                ):
                    raise Rejected("changed hypothesis requires new identity")
                if h.id not in self.retired:
                    self.active[h.id] = h
            for item in batch.assessments:
                index += 1
                judgment = item.judgment
                ref, hid = key = judgment.evidence, judgment.hypothesis
                if (
                    hid not in {h.id for h in hypotheses}
                    or ref not in batch.receipt.assessed
                    or ref not in history.entries
                    or item.version != seen.get(key, 0) + 1
                ):
                    raise Rejected("invalid assessment history")
                seen[key] = item.version
                if (
                    hid in self.active
                    and history.active(ref)
                    and not history.needs_review(ref, hid)
                    and history.latest[key] == item
                ):
                    alias = f"A{index}"
                    self.assessments[alias] = item
                    if batch is self.batch:
                        self.fresh.add(alias)

    def resolve(self, ids, *, hypothesis=None, new=False) -> tuple[Citation, ...]:
        if (
            len(ids) != len(set(ids))
            or not set(ids) <= self.assessments.keys()
            or (new and self.fresh.isdisjoint(ids))
        ):
            raise Rejected("missing or stale assessment")
        result = []
        for alias in ids:
            item = self.assessments[alias]
            row = item.judgment
            if hypothesis is not None and hypothesis != row.hypothesis:
                raise Rejected("different hypothesis")
            result.append(
                Citation(
                    evidence=row.evidence,
                    hypothesis=row.hypothesis,
                    version=item.version,
                    direction=row.direction,
                )
            )
        return tuple(result)

    def request_context(self) -> list:
        # data includes the exact alias → evidence, hypothesis and assessment version mapping.
        return [
            self.dossier.model_dump(mode="json"),
            self.batch_digest,
            fingerprint(self.data()),
            self.previous.digest if self.previous else None,
        ]

    def bind(self, proposal: Proposal) -> ProgramProposal:
        if type(proposal) is not Proposal:
            raise Rejected("expected an unbound suggestion")
        return ProgramProposal(
            context_digest=fingerprint(self.request_context()), **proposal.model_dump()
        )

    def data(self) -> dict:
        old = self.previous
        window = self.review.reconstruction
        refs = {a.judgment.evidence for a in self.assessments.values()}
        return dict(
            topic=self.dossier.topic,
            subjects=self.dossier.subjects,
            current_question=self.review.topic,
            retrospective_only=bool(window),
            cutoff=str(window.cutoff) if window else self.review.as_of.isoformat(),
            limits=window.limits if window else None,
            active=[
                dict(
                    hypothesis=h.id,
                    statement=h.statement,
                    allowed_cites=[
                        k for k, a in self.assessments.items() if a.judgment.hypothesis == h.id
                    ],
                )
                for h in self.active.values()
            ],
            previous=old.model_dump(
                mode="json",
                include={"view", "reason", "basis", "hypotheses", "questions", "conditions"},
            )
            if old
            else None,
            added=self.added,
            reassessed=self.reassessed,
            **({"events": events(self.review)} if self.review.events else {}),
            evidence=[
                dict(
                    id=ref,
                    origin=e.source.origin,
                    subject=e.source.subject,
                    period=e.source.period,
                    effective_on=str(e.source.effective_on),
                    disclosed_on=str(e.source.disclosed_on) if e.source.disclosed_on else None,
                    section=e.source.section,
                    kind=e.kind,
                    quality=e.source.quality,
                    quote=e.source.excerpt,
                    limitation=e.limitation,
                )
                for ref, e in self.history.entries.items()
                if ref in refs
            ],
            assessments=[
                dict(id=k, fresh=k in self.fresh, version=a.version, **a.judgment.model_dump())
                for k, a in self.assessments.items()
            ],
        )
