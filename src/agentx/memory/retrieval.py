"""Rank a freshly rebuilt, permission-filtered set. The complete encoded hit is budgeted."""

import re
from datetime import datetime
from typing import Annotated

from pydantic import Field

from agentx.llm import encode
from agentx.memory.model import Content, Event, Frozen, Guard, Kind, Label, Moment, Ref, Slot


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


class Recall(Frozen):
    hits: tuple[Hit, ...]
    excluded: tuple[Excluded, ...]
    context: str
    bytes: int
    elapsed_ms: float


def _terms(text):
    terms = set(re.findall(r"[a-z0-9]{2,}", text.casefold()))
    for word in re.findall(r"[一-鿿]+", text):
        terms.update(word[i : i + 2] for i in range(len(word) - 1))
    return terms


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


def rank(event: Event, guard: Guard, query: Query, at: datetime, now: datetime):
    slot = event.slot
    past = query.historical and at < now
    if excluded := outside(event, query, at, now):
        return excluded
    if not event.content and query.subject:
        subjects = guard.proofs[0].subjects
        if subjects and query.subject not in subjects:
            return "subject"
    if not all(p.current for p in guard.proofs):
        if not query.historical or slot.kind not in {"research", "hypothesis", "factual"}:
            return "source_history"
        past = True
    projection = None if event.content else guard.proofs[0].text
    body = event.content.text + event.content.applies if event.content else projection
    matched = _terms(query.question) & _terms(slot.topic + " " + body)
    if query.question and not matched and not query.topics and slot.kind != "identity":
        return "no_keyword"
    why = ["confirmed" if event.content else "authorized_reference"]
    if slot.scene:
        why.append("scene")
    if slot.subject:
        why.append("subject")
    if query.topics:
        why.append("topic")
    if matched:
        why.append("keyword")
    if event.demoted:
        why.append("demoted")
    if past:
        why.append("historical_only")
    hit = Hit(
        slot=slot,
        version=event.version,
        content=event.content,
        projection=projection,
        refs=event.refs,
        historical=past,
        simulation=event.scope.simulation,
        why=tuple(why),
    )
    order = (event.demoted, past, -specificity(slot), -len(matched), slot.digest)
    return order, hit


def trim(candidates, excluded, query: Query, hidden: dict[str, int]):
    identities = {}
    for order, hit in candidates:
        if hit.slot.kind == "identity":
            identities.setdefault(hit.slot.topic, []).append(order[2])
    hits, counts, encoded = [], {}, []
    size = 2
    for order, hit in sorted(candidates, key=lambda x: x[0]):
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
            counts[slot.kind] = counts.get(slot.kind, 0) + 1
            encoded.append(blob)
            size += cost
            continue
        excluded.append(Excluded(reason=reason, slot=slot))
    return tuple(hits), "[" + ",".join(encoded) + "]", size
