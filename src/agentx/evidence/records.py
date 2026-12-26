"""Immutable business records. A hypothesis is a versioned input, never modified here."""

from collections.abc import Iterable
from datetime import date
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agentx.evidence.materials import (
    Frozen,
    Key,
    Label,
    Moment,
    Pin,
    Positive,
    Rejected,
    Source,
)
from agentx.evidence.prompts import Judgment, Kind, Prose, RowMatch
from agentx.llm import Attempt


class Hypothesis(Frozen):
    id: Key  # supplied by the application, specific to a single hypothesis revision
    statement: Label


class Link(Frozen):
    """An application-owned reference. The model cannot create or publish a conclusion."""

    evidence: Key
    kind: Literal["question", "conclusion"]
    reference: Key  # versioned, visible in the same research case


class Event(Frozen):
    target: Key
    action: Literal[
        "supplement", "correct", "invalidate", "withdraw", "stale", "irrelevant", "review"
    ]
    reason: Label
    related: Key | None = None


class Reconstruction(Frozen):
    """Business cutoff distinct from the time we can actually read the snapshot."""

    cutoff: date
    limits: Label
    selection_digest: Key
    proposed_at: Moment
    hypotheses_source: Label


class TableRefs(Frozen):
    """An application-checked table is a group. No single fragment is admitted."""

    title: Key
    unit: Key
    columns: Key
    rows: Annotated[tuple[Key, ...], Field(min_length=2, max_length=4)]
    notes: Annotated[tuple[Key, ...], Field(max_length=4)] = ()

    @property
    def refs(self) -> tuple[str, ...]:
        return (self.title, self.unit, self.columns, *self.rows, *self.notes)


class ReadingPolicy(Frozen):
    """Exact additional sharing grants. Empty by default. One round, no external tools."""

    passages: Annotated[tuple[Key, ...], Field(max_length=24)] = ()
    history: Annotated[tuple[Key, ...], Field(max_length=32)] = ()
    table: TableRefs | None = None
    radius: Annotated[int, Field(ge=0, le=2)] = 1
    history_limit: Annotated[int, Field(ge=0, le=4)] = 3
    byte_limit: Annotated[int, Field(ge=1, le=12_000)] = 9_000

    @property
    def grants(self) -> tuple[str, ...]:
        return self.passages + self.history + (self.table.refs if self.table else ())


class ReadingStep(Frozen):
    ref: Key
    role: Literal["neighbor", "history", "lookup", "table"]
    reason: Key
    anchor: Key | None = None
    query: Label | None = None
    sent_bytes: int = 0


class ReadingLog(Frozen):
    steps: tuple[ReadingStep, ...]
    rows: tuple[RowMatch, ...]


class Review(Frozen):
    research: Positive
    run: Positive
    as_of: Moment
    topic: Label
    incoming: Annotated[tuple[Key, ...], Field(max_length=24)]
    hypotheses: Annotated[tuple[Hypothesis, ...], Field(max_length=4)] = ()
    recall: Annotated[tuple[Key, ...], Field(max_length=12)] = ()
    events: Annotated[tuple[Event, ...], Field(max_length=24)] = ()
    links: Annotated[tuple[Link, ...], Field(max_length=24)] = ()
    purpose: Literal["research"] = "research"
    reading: ReadingPolicy | None = Field(default=None, exclude_if=lambda v: v is None)
    reconstruction: Reconstruction | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if self.reconstruction and self.reconstruction.proposed_at > self.as_of:
            raise Rejected("hypotheses from future")
        if not (self.incoming or self.recall or self.events):
            raise Rejected("empty review")
        refs = self.incoming + self.recall
        if self.reading:
            if not self.hypotheses or not refs:
                raise Rejected("reading requires primary sources and hypotheses")
            refs += self.reading.grants
        if len(set(refs)) != len(refs):
            raise Rejected("repeated selector")
        if len({h.id for h in self.hypotheses}) != len(self.hypotheses):
            raise Rejected("ambiguous hypothesis")
        if len(set(self.links)) != len(self.links) or any(
            link.evidence not in self.incoming + self.recall for link in self.links
        ):
            raise Rejected("invalid evidence links")
        return self


class Evidence(Frozen):
    # Only a licensed excerpt or a structured result, never a full document.
    source: Source
    kind: Kind | Literal["structured"]
    interpretation: Prose | None
    limitation: Prose | None
    question: Prose | None
    call_id: Positive | None
    basis: tuple[Key, ...] = Field(default=(), exclude_if=lambda v: not v)


class Assessment(Frozen):
    version: Positive
    call_id: Positive
    judgment: Judgment
    basis: tuple[Key, ...] = Field(default=(), exclude_if=lambda v: not v)


class Gap(Frozen):
    ref: Key
    reason: Literal["insufficient", "irrelevant"]
    question: Prose


def admission_decision(accepted: bool, gap_reasons: Iterable[str]) -> str:
    """Describe evidence admission, independently of whether validation/storage succeeded."""
    states = set(gap_reasons)
    if accepted:
        states.add("accepted")
    if len(states) > 1:
        return "mixed"
    return next(iter(states), "no_candidates")


class Receipt(Frozen):
    request: Review
    request_digest: Key
    revision: Positive
    pins: tuple[Pin, ...]
    duplicates: tuple[tuple[Key, Key], ...]
    gaps: tuple[Gap, ...]
    assessed: tuple[Key, ...]
    reading: ReadingLog | None = Field(default=None, exclude_if=lambda v: v is None)


class Batch(Frozen):
    receipt: Receipt
    entries: tuple[Evidence, ...]
    assessments: tuple[Assessment, ...]
    attempts: tuple[Attempt, ...]


class History:
    """A short, authorized history for one research case. No materialized current truth."""

    def __init__(self, batches: tuple[Batch, ...]):
        self.batches = batches
        self.entries: dict[str, Evidence] = {}
        self.citable_aliases: dict[str, Pin] = {}
        for batch in batches:
            self.entries.update((e.source.ref, e) for e in batch.entries)
            # Source deduplication precedes extraction. Only an already admitted
            # original can make its reprint citable in this batch. No backfilling.
            pins = {pin.ref: pin for pin in batch.receipt.pins}
            for alias, target in batch.receipt.duplicates:
                if target in self.entries and alias != target and alias in pins:
                    self.citable_aliases[alias] = pins[alias]
        self.hypotheses = {h.id: h for b in batches for h in b.receipt.request.hypotheses}
        self.latest = {
            (a.judgment.evidence, a.judgment.hypothesis): a
            for b in batches
            for a in b.assessments
        }
        self.events = tuple(event for b in batches for event in b.receipt.request.events)

    def related(self, evidence: str) -> tuple[Link, ...]:
        return tuple(
            dict.fromkeys(
                link
                for batch in self.batches
                for link in batch.receipt.request.links
                if link.evidence == evidence
            )
        )

    def at(self, run: int) -> Batch | None:
        return next((b for b in self.batches if b.receipt.request.run == run), None)

    def active(self, ref: str) -> bool:
        return ref in self.entries and not any(
            e.target == ref and e.action not in ("supplement", "review") for e in self.events
        )

    def needs_review(
        self, evidence: str, hypothesis: str, *, pending: tuple[Event, ...] = ()
    ) -> bool:
        """All inputs to the latest assessment may have informed its interpretation."""
        target = self.latest.get((evidence, hypothesis))
        if target is None:
            return True
        changed = {event.target for event in pending}
        for batch in reversed(self.batches):
            if target in batch.assessments:
                # A supplemental passage can alter several judgments, even when
                # it never became a standalone entry or an explicit conflict.
                refs = set(batch.receipt.assessed)
                if batch.receipt.reading:
                    for attempt in batch.attempts:
                        refs.update(attempt.context)
                return not changed.isdisjoint(refs)
            changed.update(e.target for e in batch.receipt.request.events)
        return True
