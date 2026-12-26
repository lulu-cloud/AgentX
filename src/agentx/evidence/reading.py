"""Bounded, secondary reading. Only primary evidence receives judgments and versions."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from agentx.evidence.materials import Pin, Rejected, Scope, Source
from agentx.evidence.prompts import Judgment, RowMatch
from agentx.evidence.records import History, ReadingLog, ReadingStep, Review
from agentx.llm import encode


def _size(data: object) -> int:
    return len(encode(data).encode())


def _excerpt(s: Source, role: str) -> dict:
    return {
        "id": s.ref,
        "role": role,
        "document": s.document,
        "origin": s.origin,
        "period": s.period,
        "section": s.section,
        "locator": s.locator,
        "effective_on": str(s.effective_on),
        **({"disclosed_on": str(s.disclosed_on)} if s.disclosed_on else {}),
        "quality": s.quality,
        "quote": s.excerpt,
        **({"field": s.field.model_dump()} if s.field else {}),
    }


def _terms(text: str) -> set[str]:
    # Cheap, deterministic tie-break for short Chinese passages. Not semantic retrieval.
    return set(re.findall(r"(?=([\u3400-\u9fff]{2}))", text))


def _signs(old: list[Judgment]) -> frozenset[tuple[str, str]]:
    return frozenset(
        (j.hypothesis, j.direction) for j in old if j.direction in {"support", "oppose"}
    )


@dataclass(frozen=True)
class _Candidate:
    source: Source
    signs: frozenset[tuple[str, str]]
    conflict: bool
    corresponding: bool
    overlap: int


class Reading:
    """Ephemeral view for one bounded call pair. Immutable decision metadata is saved."""

    def __init__(
        self,
        review: Review,
        scope: Scope,
        history: History,
        primary: tuple[Source, ...],
        check_window: Callable[[Review, Source], None],
    ):
        self.review, self.scope, self.history = review, scope, history
        self.policy = review.reading
        self.steps: list[ReadingStep] = []
        self.extra: dict[str, Source] = {}
        self.context: list[dict] = []
        self.requests: list[tuple[str, str]] = []
        self.table: dict | None = None
        self.matches: tuple[RowMatch, ...] = ()
        self.remaining = self.policy.byte_limit
        self.primary = primary
        self.check_window = check_window
        if not primary or len({s.subject for s in primary}) != 1:
            raise Rejected("one study subject required")
        for batch in history.batches:
            prior = batch.receipt.request.reconstruction
            if (prior is None) != (review.reconstruction is None) or (
                prior and prior.cutoff > review.reconstruction.cutoff
            ):
                raise Rejected("incompatible history window")
        self.occupied = {s.group for s in primary}
        self.pool = {}
        self.anchors = {s.ref: s for s in primary if s.passage and s.ref in review.incoming}
        if len(self.anchors) > 2:
            raise Rejected("too many reading anchors")
        self._table()
        # Reserve one third of the residual byte budget when history is requested.
        # An optional keyword match cannot crowd out the entire prior record.
        self.reserve = (
            self.remaining // 3 if self.policy.history and self.policy.history_limit else 0
        )
        self._neighbors()

    @property
    def pins(self) -> tuple[Pin, ...]:
        return tuple(s.pin() for s in self.extra.values())

    def log(self) -> ReadingLog:
        # No assessment follows an all-gap extraction. Record the deferred request
        # without adding its potential match to either the pins or the sent set.
        pending = tuple(
            ReadingStep(ref=ref, anchor=ref, query=query, role="lookup", reason="no_assessment")
            for ref, query in self.requests
        )
        return ReadingLog(steps=(*self.steps, *pending), rows=self.matches)

    def _step(self, ref, role, reason, **details):
        self.steps.append(ReadingStep(ref=ref, role=role, reason=reason, **details))

    def _read(self, ref: str) -> Source:
        s = self.scope.read(ref, share=True)
        self.check_window(self.review, s)
        if s.subject != self.primary[0].subject:
            raise Rejected("different reading subject")
        return s

    def _table(self):
        table = self.policy.table
        if not table:
            return
        verifier = getattr(self.scope.reader, "verify_table", None)
        if not verifier:
            raise Rejected("no table verifier")
        sources = {ref: self._read(ref) for ref in table.refs}
        groups = {s.group for s in sources.values()}
        old = {e.source.group for e in self.history.entries.values()}
        if len(groups) != len(sources) or not groups.isdisjoint(old | self.occupied):
            raise Rejected("duplicate table source")
        self.matches = verifier(self.primary, sources)
        if tuple(m.ref for m in self.matches) != table.rows:
            raise Rejected("wrong table rows")
        self.table = {
            "title": table.title,
            "unit": table.unit,
            "columns": table.columns,
            "rows": table.rows,
            "notes": table.notes,
            "changes": sorted(m.change for m in self.matches),
            "sources": [_excerpt(s, "table") for s in sources.values()],
        }
        size = _size(self.table)
        if size > self.remaining:
            raise Rejected("table must fit as a whole")
        self.remaining -= size
        self.extra.update(sources)
        for ref, s in sources.items():
            self.occupied.add(s.group)
            self._step(ref, "table", "bundle", sent_bytes=size if ref == table.title else 0)

    def _add(self, source: Source, role: str, reason: str, **detail) -> bool:
        item = _excerpt(source, role)
        size = _size(item)
        if source.group in self.occupied:
            self._step(source.ref, role, "duplicate", **detail)
        elif size > self.remaining - self.reserve:
            self._step(source.ref, role, "byte_limit", **detail)
        else:
            self.remaining -= size
            self.extra[source.ref] = source
            self.occupied.add(source.group)
            self._step(source.ref, role, reason, sent_bytes=size, **detail)
            self.context.append(item)
            return True
        return False

    def _neighbors(self):
        previous = {e.source.group for e in self.history.entries.values()}
        for ref in self.policy.passages:
            try:
                s = self._read(ref)
            except PermissionError:
                self._step(ref, "neighbor", "denied")
                continue
            if not s.passage or s.quality != "valid":
                self._step(ref, "neighbor", "quality")
            elif s.group in previous:
                self._step(ref, "neighbor", "history_only")
            else:
                self.pool[ref] = s
        # Never jump over an omitted/restricted passage or cross a heading or page.
        for anchor in self.anchors.values():
            for direction in (-1, 1):
                for distance in range(1, self.policy.radius + 1):
                    row = self._relative(anchor, direction * distance)
                    if not row:
                        break
                    if row.ref not in self.extra and not self._add(
                        row, "neighbor", "adjacent", anchor=anchor.ref
                    ):
                        break

    def _relative(self, anchor: Source, offset: int) -> Source | None:
        for s in self.pool.values():
            if (s.document, s.snapshot, s.section, s.page, s.period) == (
                anchor.document,
                anchor.snapshot,
                anchor.section,
                anchor.page,
                anchor.period,
            ) and s.paragraph == anchor.paragraph + offset:
                return s
        return None

    def lookup(self, ref: str, query: str):
        """At most one literal lookup per extractor item. Never run a generated command."""
        anchor = self.anchors[ref]
        if query in ("上一段", "下一段"):
            result = self._relative(anchor, -1 if query == "上一段" else 1)
        else:
            result = next(
                (
                    s
                    for s in self.pool.values()
                    if (s.document, s.snapshot, s.period)
                    == (anchor.document, anchor.snapshot, anchor.period)
                    and (query in s.passage or query in s.section)
                ),
                None,
            )
        if result is None:
            self._step(ref, "lookup", "not_available", anchor=ref, query=query)
        else:
            self._add(result, "lookup", "literal", anchor=ref, query=query)

    def _candidates(self) -> list[_Candidate]:
        terms = _terms(
            self.review.topic + " ".join(h.statement for h in self.review.hypotheses)
        )
        out = []
        for ref in sorted(set(self.policy.history) - self.history.entries.keys()):
            self._step(ref, "history", "not_visible")
        for ref, entry in sorted(self.history.entries.items()):
            s = entry.source
            if ref in self.review.recall:
                self._step(ref, "history", "primary")
                continue
            if ref not in self.policy.history:
                self._step(ref, "history", "not_granted")
                continue
            if (
                not self.history.active(ref)
                or any(
                    e.target == ref and e.action not in ("review", "supplement")
                    for e in self.review.events
                )
                or s.quality != "valid"
            ):
                self._step(ref, "history", "inactive")
                continue
            try:
                if self._read(ref) != s:
                    raise Rejected("historical source changed")
            except PermissionError:
                self._step(ref, "history", "denied")
                continue
            old = self._current(ref)
            if not old:
                known = any((ref, h.id) in self.history.latest for h in self.review.hypotheses)
                self._step(ref, "history", "review_due" if known else "different_hypothesis")
                continue
            out.append(
                _Candidate(
                    s,
                    _signs(old),
                    any(j.conflicts for j in old),
                    s.fact is not None and any(p.slot == s.slot for p in self.primary),
                    len(terms & _terms(s.excerpt)),
                )
            )
        return out

    def _current(self, ref: str) -> list[Judgment]:
        return [
            old.judgment
            for h in self.review.hypotheses
            if (old := self.history.latest.get((ref, h.id)))
            and not self.history.needs_review(ref, h.id, pending=self.review.events)
        ]

    def recall(self):
        for ref, query in self.requests:
            self.lookup(ref, query)
        self.requests.clear()
        for ref in sorted(self.pool.keys() - self.extra.keys()):
            if not any(step.ref == ref for step in self.steps):
                self._step(ref, "neighbor", "outside_selection")
        # No recency sort. Prefer uncovered directions and contradictions,
        # then matching metrics and topical overlap. Stable ties by ref.
        self.reserve = 0
        candidates = self._candidates()
        covered = {s for ref in self.review.recall for s in _signs(self._current(ref))}
        count = 0
        while candidates:

            def rank(c: _Candidate):
                # New hypotheses with the same sign must not crowd out contrary evidence.
                return (
                    bool({d for _, d in c.signs} - {d for _, d in covered}),
                    any(
                        h == prior and d != sign
                        for h, d in c.signs - covered
                        for prior, sign in covered
                    ),
                    c.conflict,
                    c.corresponding,
                    c.overlap,
                    bool(c.signs - covered),
                )

            chosen = max(candidates, key=rank)
            candidates.remove(chosen)
            if count == self.policy.history_limit:
                self._step(chosen.source.ref, "history", "slot_limit")
                continue
            reason = next(
                (
                    reason
                    for hit, reason in zip(
                        rank(chosen),
                        (
                            "new_direction",
                            "counterpoint",
                            "conflict",
                            "same_metric",
                            "topic",
                            "hypothesis",
                        ),
                        strict=True,
                    )
                    if hit
                ),
                "other",
            )
            if self._add(chosen.source, "history", reason):
                covered.update(chosen.signs)
                count += 1
