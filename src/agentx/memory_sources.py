"""Application adapters. Notes are explicitly supplied by the caller, never discovered."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Literal

import sqlalchemy as sa
from pydantic import Field

from agentx.codex_cli import CodexCLI
from agentx.evidence.records import History
from agentx.evidence.schema_v1 import batches
from agentx.evidence.store import _digest
from agentx.llm import encode, fingerprint
from agentx.memory.model import Access, Frozen, Key, Moment, Positive, Ref, Scope, Verified
from agentx.research.context import Inputs
from agentx.research.schema_v1 import versions
from agentx.research.service import Research


class MemoryCLI(CodexCLI):
    """One shared private root for the authorized Phase 4 experiment, including failures."""

    slot_limit = 16


class Note(Frozen):
    key: Key
    version: Positive
    text: Annotated[str, Field(pattern=r"\S", max_length=16_000)]
    share: bool = False
    kind: Literal["material", "declaration", "temporary"] = "material"
    available_at: Moment | None = None
    expires_at: Moment | None = None


def _project(kind, item, version, history, states):
    """Project only the requested object. No local copies in the Memory tables."""
    if kind == "factual":
        batch = history.batches[version - 1]
        entry = history.entries[item]
        src = entry.source
        if (
            entry not in batch.entries
            or entry.kind != "structured"
            or src.fact is None
            or src.quality != "valid"
            or not history.active(item)
            or any(event.target == item for event in history.events)
        ):
            raise PermissionError("unavailable fact")
        window = batch.receipt.request.reconstruction
        data = dict(
            subject=src.subject,
            period=src.period,
            observation=src.excerpt,
            reference=src.ref,
            revision=src.revision,
            snapshot=src.snapshot,
            locator=src.locator,
            effective_on=str(src.effective_on),
            retrospective_only=bool(window),
            limits=window.limits if window else None,
        )
        return data, True, _digest(batch)

    if len(states) != len(history.batches):
        raise PermissionError("missing research revision")
    state = states[version - 1]
    current = state == states[-1]
    window = history.batches[version - 1].receipt.request.reconstruction
    data = dict(
        version=version,
        topic=state.dossier.topic,
        subjects=state.dossier.subjects,
        as_of=state.as_of.isoformat(),
        retrospective_only=bool(window),
        cutoff=str(window.cutoff) if window else None,
        limits=window.limits if window else None,
        conditions=state.conditions,
    )
    if kind == "hypothesis" and item:
        standing = next(s for s in state.hypotheses if s.hypothesis.id == item)
        current = current and standing.status not in ("closed", "revised")
        data.update(hypothesis=standing.model_dump(mode="json"), claim_type="待核验假设")
        citations = standing.basis
    elif kind == "research" and not item:
        data.update(
            state.model_dump(
                mode="json",
                include={
                    "view",
                    "reason",
                    "decision",
                    "new_information",
                    "questions",
                    "resolved",
                    "basis",
                    "hypotheses",
                },
            )
        )
        citations = tuple(
            dict.fromkeys(
                [
                    *state.basis,
                    *(c for h in state.hypotheses for c in h.basis),
                    *(c for a in state.resolved for c in a.basis),
                ]
            )
        )
    else:
        raise ValueError("invalid research reference")

    prefix = History(history.batches[:version])
    observations = []
    for citation in citations:
        ref, hid = citation.evidence, citation.hypothesis
        assessment = prefix.latest[ref, hid]
        source = prefix.entries[ref].source
        if (
            source.quality != "valid"
            or not history.active(ref)
            or assessment.version != citation.version
            or history.needs_review(ref, hid)
        ):
            raise PermissionError("obsolete basis")
        observations.append(
            dict(
                citation=citation.model_dump(mode="json"),
                observation=source.excerpt,
                period=source.period,
                rationale=assessment.judgment.rationale,
                limitation=assessment.judgment.limitation,
            )
        )
    data.update(observations=observations, historical_only=not current)
    return data, current, state.digest


class Sources:
    """One trusted grant per instance. Re-check access and original files on every use."""

    def __init__(
        self,
        scope: Scope,
        research: Research | None = None,
        *,
        studies: tuple[Inputs, ...] = (),
        notes: tuple[Note, ...] = (),
        allowed: Callable[[Access], bool] | None = None,
    ):
        self._scope = Scope.model_validate(scope)
        self._app = research
        self._allowed = allowed
        self._cases = {c.dossier.research: c for c in studies}
        self._notes = {(n.key, n.version): Note.model_validate(n) for n in notes}
        if len(self._cases) != len(studies) or len(self._notes) != len(notes):
            raise ValueError("ambiguous source")
        self.revoked: set[str] = set()

    def authorize(self, access: Access):
        if access.scope != self._scope or (self._allowed and self._allowed(access) is not True):
            raise PermissionError("denied")

    async def pin(
        self, kind: str, key: str, version: int, *, retrospective: bool = False
    ) -> Ref:
        if type(retrospective) is not bool or (
            retrospective and kind not in ("research", "hypothesis")
        ):
            raise ValueError("invalid retrospective scope")
        scheme = "review-" + kind if retrospective else kind
        return (await self._read(scheme, key, version, False)).ref

    async def resolve(self, access: Access, ref: Ref, *, share: bool) -> Verified:
        self.authorize(access)
        if share and not access.model:
            raise PermissionError("external sharing denied")
        proof = await self._read(ref.kind, ref.key, ref.version, share)
        if proof.ref != ref:
            raise PermissionError("pin no longer valid")
        return proof

    async def _read(self, kind, key, version, share):
        def bind(digest):
            return Ref(
                kind=kind,
                key=key,
                version=version,
                binding=fingerprint([self._scope.digest, kind, key, version, digest]),
            )

        bind("")  # reject non-integers, zero and negative offsets before indexing
        if key in self.revoked:
            raise PermissionError("denied")
        if kind == "note":
            note = self._notes.get((key, version))
            if not note or note.kind == "temporary":
                raise PermissionError("missing or temporary note")

            def check_note():
                now = datetime.now(UTC)
                if (
                    key in self.revoked
                    or self._notes.get((key, version)) != note
                    or (share and not note.share)
                    or (note.available_at and now < note.available_at)
                    or (note.expires_at and now >= note.expires_at)
                    or any(k == key and v > version for k, v in self._notes)
                ):
                    raise PermissionError("note unavailable")

            check_note()
            return Verified(
                bind(note.digest),
                note.text,
                True,
                check_note,
                declaration=note.kind == "declaration",
            )
        if not self._app or kind not in {
            "research",
            "hypothesis",
            "factual",
            "review-research",
            "review-hypothesis",
        }:
            raise PermissionError("unknown authority")
        try:
            rid, separator, item = key.partition(":")
            inputs = self._cases[int(rid)]
            if rid != str(inputs.dossier.research) or bool(separator) != bool(item):
                raise ValueError
            history, states = await self._app.read(inputs)
            data, current, digest = _project(
                kind.removeprefix("review-"), item, version, history, states
            )
            if kind.startswith("review-"):
                data["purpose"] = "历史复盘，仅作经验来源，不能作为当前事实"
                digest = fingerprint([digest, states[-1].digest])
                current = True
        except (KeyError, ValueError, StopIteration, IndexError, OSError):
            raise PermissionError("invalid source") from None

        def check():
            if key in self.revoked or rid in self.revoked:
                raise PermissionError("revoked source")
            try:
                inputs.authorize(history, share=share)
            except (ValueError, OSError):
                raise PermissionError("source changed") from None

        async def lock(tx):
            # Research.read can legitimately read an old prefix. Check for missing later
            # revisions including events (withdraw, review, etc.) at the actual DB head.
            for table, column, expected in (
                (batches, batches.c.revision, [_digest(b) for b in history.batches]),
                (versions, versions.c.version, [s.digest for s in states]),
            ):
                found = await tx.scalars(
                    sa.select(table.c.digest)
                    .where(table.c.research == inputs.dossier.research)
                    .order_by(column)
                    .with_for_update(read=True)
                )
                if list(found) != expected:
                    raise PermissionError("incomplete or superseded source history")

        async with self._app.sessions.begin() as tx:
            await lock(tx)
        check()
        subjects = (data["subject"],) if kind == "factual" else inputs.dossier.subjects
        replaces = ()
        if kind == "factual":
            # Walk only explicit, chronologically linked corrections in this study.
            # Never authorize an intermediate revision as a current fact.
            ancestors = {item}
            for change in reversed(history.events):
                if change.action == "correct" and change.related in ancestors:
                    ancestors.add(change.target)
            replaces = tuple(f"{rid}:{old}" for old in sorted(ancestors - {item}))
        elif kind == "hypothesis" and (old := data["hypothesis"]["replaces"]):
            replaces = (f"{rid}:{old}",)
        return Verified(
            bind(digest),
            encode(data),
            current,
            check,
            lock,
            subjects=subjects,
            replaces=replaces,
            allowed_kinds=("experience",)
            if kind.startswith("review-")
            else (kind, "experience"),
        )
