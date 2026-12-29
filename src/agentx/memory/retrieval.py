"""Rank a freshly rebuilt, permission-filtered set. The complete encoded hit is budgeted."""

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated

from pydantic import Field

from agentx.llm import encode
from agentx.memory.model import Content, Event, Frozen, Guard, Kind, Label, Moment, Ref, Slot
from agentx.memory.ranking import Baseline, Document, Ranker, Scores, evaluate
from agentx.memory.ranking import _terms as _terms


class Query(Frozen):
    scene: Label
    subject: Label | None = None
    topics: tuple[Label, ...] = ()
    kinds: tuple[Kind, ...] = ()
    question: Annotated[str, Field(max_length=2048)] = ""
    as_of: Moment | None = None
    historical: bool = False
    limit: Annotated[int, Field(ge=0, le=100)] = 8
    max_bytes: Annotated[int, Field(ge=2, le=128_000)] = 16_000
    per_kind: dict[Kind, Annotated[int, Field(ge=0, le=100)]] = Field(default_factory=dict)


class Hit(Frozen):
    slot: Slot
    version: int
    content: Content | None
    projection: str | None
    refs: tuple[Ref, ...]
    historical: bool
    simulation: bool
    why: tuple[str, ...]


class Excluded(Frozen):
    reason: str
    slot: Slot | None = None


class RetrievalStats(Frozen):
    algorithm: str
    fallback: str | None
    rank_ms: float
    eligible: int
    filtered: int
    matched: int
    returned: int


class Recall(Frozen):
    hits: tuple[Hit, ...]
    excluded: tuple[Excluded, ...]
    context: str
    bytes: int
    elapsed_ms: float
    scores: Scores = ()
    stats: RetrievalStats | None = None


@dataclass(frozen=True, slots=True)
class Candidate:
    event: Event
    projection: str | None
    past: bool

    def document(self) -> Document:
        e = self.event
        return Document(
            e.slot.topic,
            e.slot.subject,
            e.content.text if e.content else self.projection,
            e.content.applies if e.content else "",
            e.digest,
        )


def outside(event: Event, query: Query, at: datetime, now: datetime):
    slot = event.slot
    if event.status != "active":
        return event.status
    if (slot.since and at < slot.since) or (
        slot.until and (at if query.historical else now) >= slot.until
    ):
        return "outside_time"
    if query.kinds and slot.kind not in query.kinds:
        return "kind"
    if slot.scene and slot.scene != query.scene:
        return "scene"
    if slot.subject and slot.subject != query.subject:
        return "subject"
    if query.topics and slot.topic not in query.topics:
        return "topic"
    return None


def specificity(slot: Slot):
    return sum(bool(v) for v in (slot.scene, slot.subject, slot.since or slot.until))


def eligible(event: Event, guard: Guard, query: Query, at: datetime, now: datetime):
    slot = event.slot
    past = query.historical and at < now
    if not event.content and query.subject:
        subjects = guard.proofs[0].subjects
        if subjects and query.subject not in subjects:
            return "subject"
    if not all(p.current for p in guard.proofs):
        if not query.historical or slot.kind not in {"research", "hypothesis", "factual"}:
            return "source_history"
        past = True
    projection = None if event.content else guard.proofs[0].text
    return Candidate(event, projection, past)


def _entry(candidate: Candidate, query: Query, score: float | None, algorithm: str):
    event = candidate.event
    slot = event.slot
    why = ["confirmed" if event.content else "authorized_reference"]
    if slot.scene:
        why.append("scene")
    if slot.subject:
        why.append("subject")
    if query.topics:
        why.append("topic")
    if score is not None:
        why.append(
            {"embedding-v1": "similar", "hybrid-v1": "blended"}.get(algorithm, "keyword")
        )
    if event.demoted:
        why.append("demoted")
    if candidate.past:
        why.append("historical_only")
    hit = Hit(
        slot=slot,
        version=event.version,
        content=event.content,
        projection=candidate.projection,
        refs=event.refs,
        historical=candidate.past,
        simulation=event.scope.simulation,
        why=tuple(why),
    )
    order = (event.demoted, candidate.past, -specificity(slot), -(score or 0), slot.digest)
    return order, hit, score


def rank(checked: list[Candidate | Excluded], query: Query, ranker: Ranker):
    # Relevance is computed after eligibility. Identity precedence uses the whole authorized
    # set, independent of lexical matches and unavailable to the pluggable ranker.
    docs = tuple(
        c.document()
        for c in checked
        if isinstance(c, Candidate) and c.event.slot.kind != "identity"
    )
    algorithm, scores, fallback = evaluate(ranker, query.question, docs)
    choices = iter(scores)
    selected, excluded = [], []
    for candidate in checked:
        if isinstance(candidate, Excluded):
            excluded.append(candidate)
            continue
        slot = candidate.event.slot
        if slot.kind == "identity":
            (score,) = Baseline().score(query.question, (candidate.document(),))
            selected.append(_entry(candidate, query, score, Baseline.name))
            continue
        score = next(choices)
        if score is None and query.question and not query.topics:
            reason = "no_keyword" if algorithm == Baseline.name else "low_relevance"
            excluded.append(Excluded(reason=reason, slot=slot))
        else:
            selected.append(_entry(candidate, query, score, algorithm))
    selected.sort(key=lambda item: item[0])
    return selected, excluded, algorithm, fallback


def trim(candidates, excluded, query: Query, hidden: dict[str, int]):
    identities = {}
    for order, hit, _ in candidates:
        if hit.slot.kind == "identity":
            identities.setdefault(hit.slot.topic, []).append(order[2])
    hits, counts, encoded, scores = [], {}, [], []
    size = 2
    for order, hit, score in candidates:
        slot = hit.slot
        if slot.kind == "identity":
            if hidden.get(slot.topic, -1) >= specificity(slot):
                excluded.append(Excluded(reason="denied"))
                continue
            matches = identities[slot.topic]
            if min(matches) < order[2]:
                excluded.append(Excluded(reason="more_specific", slot=slot))
                continue
            if matches.count(order[2]) > 1:
                excluded.append(Excluded(reason="scope_conflict", slot=slot))
                continue
        blob = encode(hit.data())
        cost = len(blob.encode()) + int(bool(encoded))
        if len(hits) >= query.limit:
            reason = "count_budget"
        elif counts.get(slot.kind, 0) >= query.per_kind.get(slot.kind, query.limit):
            reason = "kind_budget"
        elif size + cost > query.max_bytes:
            reason = "byte_budget"
        else:
            hits.append(hit)
            scores.append(score)
            counts[slot.kind] = counts.get(slot.kind, 0) + 1
            encoded.append(blob)
            size += cost
            continue
        excluded.append(Excluded(reason=reason, slot=slot))
    return tuple(hits), "[" + ",".join(encoded) + "]", size, tuple(scores)
