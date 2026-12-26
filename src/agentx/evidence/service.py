"""Explicit Evidence operation: authorize, extract, assess, then atomically register."""

from collections.abc import Iterable

from agentx.evidence.materials import Reader, Rejected, Scope, Source
from agentx.evidence.prompts import ASSESS, EXTRACT, READ_ASSESS, READ_EXTRACT
from agentx.evidence.reading import Reading
from agentx.evidence.reasoning import assess, extract
from agentx.evidence.records import (
    Batch,
    Evidence,
    History,
    Receipt,
    Review,
    admission_decision,
)
from agentx.evidence.store import Conflict, Journal
from agentx.llm import Limits, Provider, Session, fingerprint
from agentx.observability import Observability


def _check_window(review: Review, source: Source) -> None:
    window = review.reconstruction
    if window is None:
        if source.disclosed_on is not None:
            raise Rejected("date-only visibility requires reconstruction")
        return
    if (
        source.disclosed_on is None
        or source.disclosed_on > window.cutoff
        or source.effective_on > window.cutoff
    ):
        raise Rejected("outside reconstruction window")


def _distinct(sources: Iterable[Source], history: History):
    seen = {e.source.group: e.source for e in history.entries.values()}
    new, aliases, revisions = {}, [], {}
    for source in sorted(sources, key=lambda s: s.ref):
        if source.fact and source.quality != "valid":
            raise Rejected("insufficient fact")
        if source.origin is not None:
            slot = source.origin, source.slot
            if revisions.setdefault(slot, source.revision) != source.revision:
                raise Rejected("conflicting revisions in one review")
        old = seen.get(source.group)
        if old is None:
            new[source.ref] = seen[source.group] = source
        elif old.meaning != source.meaning:
            raise Rejected("conflicting observations for one origin revision")
        else:
            aliases.append((source.ref, old.ref))
    return new, tuple(aliases)


def _events(review: Review, history: History, new: dict[str, Source]):
    inactive = set()
    for event in review.events:
        target = event.target
        if target not in history.entries or target in inactive:
            raise Rejected("invalid event target")
        if event.action not in ("supplement", "review"):
            inactive.add(target)
        if event.action in ("correct", "supplement"):
            if event.related not in new:
                raise Rejected("missing related evidence")
        elif event.related is not None:
            raise Rejected("unexpected evidence link")
        if event.action == "correct":
            old, after = history.entries[target].source, new[event.related]
            if (
                old.origin is None
                or (old.origin, old.slot, old.subject, old.period)
                != (after.origin, after.slot, after.subject, after.period)
                or after.revision <= old.revision
                or after.published_at < old.published_at
                or not history.active(target)
            ):
                raise Rejected("invalid correction")
    for source in new.values():
        if source.origin is None:
            continue
        for e in history.entries.values():
            old = e.source
            if (old.origin, old.slot) == (source.origin, source.slot):
                if (
                    source.revision <= old.revision
                    or source.published_at < old.published_at
                    or (source.subject, source.period, source.effective_on)
                    != (old.subject, old.period, old.effective_on)
                ):
                    raise Rejected("old or ambiguous revision")
                if history.active(old.ref) and not any(
                    event.action == "correct"
                    and event.target == old.ref
                    and event.related == source.ref
                    for event in review.events
                ):
                    raise Rejected("explicit correction required")
    if any(ref in inactive or not history.active(ref) for ref in review.recall):
        raise Rejected("inactive or missing evidence")


class EvidenceService:
    def __init__(
        self,
        reader: Reader,
        journal: Journal,
        provider: Provider,
        obs: Observability,
        limits: Limits | None = None,
    ):
        self.reader = reader
        self.journal = journal
        self.provider = provider
        self.obs = obs
        self.limits = limits or Limits()

    async def register(self, request: Review) -> Batch:
        with self.obs.span("evidence.review", research_id=request.research, run_id=request.run):
            return await self._run(Review.model_validate(request, strict=True))

    async def _run(self, review: Review) -> Batch:
        scope = Scope(self.reader, review.research, review.purpose, review.as_of)
        # Some adapters grant a complete operation, not interchangeable source ids.
        # Check it before journal access, then at each existing authorization point.
        verify_review = getattr(scope.reader, "verify_review", None)
        if verify_review is not None:
            verify_review(review)
        key = fingerprint(
            [
                review.model_dump(mode="json"),
                self.provider.name,
                self.provider.model,
                (READ_EXTRACT if review.reading else EXTRACT).identity,
                (READ_ASSESS if review.reading else ASSESS).identity,
                self.limits.model_dump(),
            ]
        )
        with self.obs.span("evidence.read"):
            history = await self.journal.history(scope)
        if old := history.at(review.run):
            if old.receipt.request_digest != key:
                raise Conflict("run key reused")
            with self.obs.span("evidence.register") as status:
                status.business_decision = "duplicate"
            return old
        await self.journal._check_new(review, len(history.batches))
        for h in review.hypotheses:
            if h.id in history.hypotheses and history.hypotheses[h.id] != h:
                raise Rejected("changed hypothesis requires new identity")

        with self.obs.span("evidence.read"):
            sources = tuple(scope.read(ref) for ref in review.incoming)
            for source in sources:
                _check_window(review, source)
            new, aliases = _distinct(sources, history)
            _events(review, history, new)
            prior = tuple(history.entries[ref] for ref in review.recall)
            for item in prior:
                _check_window(review, item.source)
            dependencies = dict.fromkeys(
                (
                    *review.recall,
                    *(e.target for e in review.events),
                    *(ref for _, ref in aliases),
                )
            )
            pins = tuple(
                dict.fromkeys(
                    [s.pin() for s in sources]
                    + [
                        history.entries[ref].source.pin()
                        for ref in dependencies
                        if ref in history.entries
                    ]
                )
            )

            reading = (
                Reading(
                    review,
                    scope,
                    history,
                    (*new.values(), *(e.source for e in prior)),
                    _check_window,
                )
                if review.reading
                else None
            )

        def all_pins():
            return (*pins, *reading.pins) if reading else pins

        def authorize(*, share=False):
            try:
                if verify_review is not None:
                    verify_review(review)
                for pin in all_pins():
                    scope.verify(pin, share=share)
            except Rejected:
                raise PermissionError("source no longer verifiable") from None

        async def record(attempt):
            await self.journal._record(review, attempt)

        llm = Session(self.provider, self.obs, self.limits, record)
        text = tuple(s for s in new.values() if s.passage is not None)
        extracted, gaps = await extract(
            review, text, llm, lambda: authorize(share=True), reading
        )
        for src in new.values():
            if src.fact:
                extracted.append(
                    Evidence(
                        source=src,
                        kind="structured",
                        interpretation=None,
                        limitation=None,
                        question=None,
                        call_id=None,
                    )
                )
        entries = tuple(sorted(extracted, key=lambda e: e.source.ref))
        accepted = {e.source.ref for e in entries}
        if any(e.related and e.related not in accepted for e in review.events):
            raise Rejected("unconfirmed related evidence")
        relevant = prior + entries
        if not {link.evidence for link in review.links} <= accepted.union(review.recall):
            raise Rejected("unconfirmed evidence link")
        assessments = await assess(
            review, relevant, history, llm, lambda: authorize(share=True), reading
        )
        authorize()
        batch = Batch(
            receipt=Receipt(
                request=review,
                request_digest=key,
                revision=len(history.batches) + 1,
                pins=all_pins(),
                reading=reading.log() if reading else None,
                duplicates=aliases,
                gaps=tuple(gaps),
                assessed=tuple(e.source.ref for e in relevant) if assessments else (),
            ),
            entries=entries,
            assessments=assessments,
            attempts=tuple(llm.attempts),
        )
        with self.obs.span("evidence.register") as status:
            try:
                await self.journal._save(batch, authorize)
            except Conflict:
                # Two writers of a model-free fact can reach the unique key together.
                concurrent = (await self.journal.history(scope)).at(review.run)
                if concurrent and concurrent.receipt.request_digest == key:
                    status.business_decision = "duplicate"
                    return concurrent
                raise
            status.business_decision = admission_decision(
                bool(entries), (gap.reason for gap in gaps)
            )
        authorize()
        return batch
