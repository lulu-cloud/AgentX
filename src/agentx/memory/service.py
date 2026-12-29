"""One controlled write path, fresh authorization on every outward path."""

from collections.abc import Callable
from datetime import UTC, datetime
from time import monotonic_ns

from agentx.llm import Attempt, Provider, Session, fingerprint
from agentx.memory.governance import (
    LIMITS,
    PROMPTS,
    check_command,
    decide,
    dependencies,
    payload,
    validate,
)
from agentx.memory.model import (
    Access,
    Authority,
    Call,
    Command,
    Conflict,
    Event,
    Guard,
    Ref,
    Result,
    Slot,
    Store,
)
from agentx.memory.ranking import DEFAULT_RANKER, Ranker
from agentx.memory.retrieval import (
    Candidate,
    Excluded,
    Query,
    Recall,
    RetrievalStats,
    eligible,
    outside,
    rank,
    specificity,
    trim,
)
from agentx.observability import Observability


def _now():
    return datetime.now(UTC)


class Memory:
    def __init__(
        self,
        store: Store,
        authority: Authority,
        obs: Observability,
        access: Access,
        *,
        clock: Callable[[], datetime] = _now,
        ranker: Ranker | None = None,
    ):
        self._store, self._authority, self._obs = store, authority, obs
        self._access = Access.model_validate(access)
        self._scope = self._access.scope
        self._clock = clock
        self._ranker = DEFAULT_RANKER if ranker is None else ranker

    def _authorize(self):
        self._authority.authorize(self._access)

    def _audit(self):
        self._authorize()
        if self._access.role not in {"reviewer", "owner"}:
            raise PermissionError("review rights required")

    async def _guard(self, slot: Slot, refs: tuple[Ref, ...], *, share=False) -> Guard:
        with self._obs.span("memory.authorize"):
            self._authorize()
            if type(share) is not bool or (share and not self._access.model):
                raise PermissionError("external sharing denied")
            proofs = []
            for ref in dict.fromkeys(refs):
                proof = await self._authority.resolve(self._access, ref, share=share)
                if proof.ref != ref:
                    raise PermissionError("different source")
                if proof.allowed_kinds is not None and slot.kind not in proof.allowed_kinds:
                    raise PermissionError("source not allowed for this purpose")
                proofs.append(proof)
            guard = Guard(self._authorize, tuple(proofs))
            guard.check()
            return guard

    async def version(self, slot: Slot) -> int:
        """Reviewers can isolate a known slot even when its contents are inaccessible."""
        with self._obs.span("memory.audit"):
            self._audit()
            events = await self._store.events(self._scope, Slot.model_validate(slot))
            self._audit()
            return len(events)

    async def history(self, slot: Slot, *, version: int | None = None) -> tuple[Event, ...]:
        with self._obs.span("memory.audit"):
            self._audit()
            slot = Slot.model_validate(slot)
            events = await self._store.events(self._scope, slot)
            if version is not None and (
                type(version) is not int or not 1 <= version <= len(events)
            ):
                raise ValueError("unknown revision")
            selected = events if version is None else (events[version - 1],)
            guard = await self._guard(
                slot, tuple(r for event in selected for r in event.inputs + event.refs)
            )
            await self._store.verify(self._scope, events[-1:], guard)
            guard.check()
            return selected

    async def call(self, key: str) -> tuple[Call, ...]:
        with self._obs.span("memory.audit"):
            self._audit()
            calls = await self._store.calls(self._scope, key)
            if not calls:
                self._audit()
                return ()
            guard = await self._guard(calls[0].slot, tuple(r for c in calls for r in c.refs))
            await self._store.verify(self._scope, (), guard)
            if calls != await self._store.calls(self._scope, key):
                raise Conflict("call changed during review")
            guard.check()
            return calls

    async def pending(self) -> tuple[Event, ...]:
        with self._obs.span("memory.audit"):
            self._audit()
            events = await self._store.events(self._scope)
            selected, proofs = [], []
            for event in {e.slot: e for e in events}.values():
                if event.status in {"pending", "conflict"}:
                    try:
                        guard = await self._guard(event.slot, event.inputs + event.refs)
                    except PermissionError:
                        continue
                    if all(p.current for p in guard.proofs):
                        proofs.extend(guard.proofs)
                        selected.append(event)
            guard = Guard(self._authorize, tuple(proofs))
            await self._store.verify(self._scope, tuple(selected), guard)
            guard.check()
            return tuple(selected)

    async def erase(self, slot: Slot, *, confirmed: bool):
        """Dedicated retention credentials. No body is needed to purge."""
        with self._obs.span("memory.erase"):
            self._authorize()
            if confirmed is not True or self._access.role != "owner":
                raise PermissionError("confirmed owner action required")
            await self._store.erase(
                self._scope, Slot.model_validate(slot), Guard(self._authorize)
            )

    async def recall(self, query: Query, *, share: bool = False) -> Recall:
        with self._obs.span("memory.recall") as usage:
            started = monotonic_ns()
            query = Query.model_validate(query)
            self._authorize()
            if query.historical:
                self._audit()
            if type(share) is not bool or (
                share and (not self._access.model or query.historical)
            ):
                raise PermissionError("sharing unavailable")
            now = self._clock()
            at = query.as_of or now
            if at > now:
                raise ValueError("future query")
            # Match eligible(): as_of equal to now still returns current hits. A write
            # between sampling the clock and reading the partition may already supersede one.
            past_review = query.historical and at < now
            events = await self._store.events(self._scope)
            # Build only a request-local index. Never fall back to a superseded version.
            heads = {e.slot: e for e in events}
            snapshot = {e.slot: e for e in events if e.at <= at}
            checked: list[Candidate | Excluded] = []
            proofs = []
            hidden = {}
            for slot, head in heads.items():
                event = snapshot.get(slot)
                if not event or (event != head and not past_review):
                    reason = "superseded" if event else "future"
                else:
                    # Structural exclusions never return identifiers. Avoid loading
                    # irrelevant source text solely to report that it was excluded.
                    reason = outside(event, query, at, now)
                visible_slot = None
                if not reason:
                    try:
                        guard = await self._guard(slot, event.refs, share=share)
                    except PermissionError:
                        reason = "denied"
                    else:
                        proofs.extend(guard.proofs)
                        entry = eligible(event, guard, query, at, now)
                        if not isinstance(entry, str):
                            checked.append(entry)
                            continue
                        reason = entry
                        if slot.kind != "identity":
                            visible_slot = slot
                # Even an authorized source can be historical. All excluded
                # exceptions applicable at either endpoint block broader preferences.
                if slot.kind == "identity" and (
                    (event and not outside(event, query, at, at))
                    or (not past_review and not outside(head, query, now, now))
                ):
                    hidden[slot.topic] = max(specificity(slot), hidden.get(slot.topic, -1))
                checked.append(Excluded(reason=reason, slot=visible_slot))
            guard = Guard(self._authorize, tuple(proofs))

            async def verify():
                await self._store.verify(
                    self._scope, tuple(heads.values()), guard, complete=True
                )
                guard.check()
                if past_review:
                    return
                # A slow local scorer can cross an expiry or a new preference's start.
                end = self._clock()
                if any(
                    bool(outside(e, query, now, now)) != bool(outside(e, query, end, end))
                    for e in heads.values()
                    if e.slot.since or e.slot.until
                ):
                    raise Conflict("memory interval changed during read")

            # Never pass a stale batch to the local scorer. Release all database locks
            # before scoring and validate the full partition again before returning.
            if query.question and any(
                isinstance(c, Candidate) and c.event.slot.kind != "identity" for c in checked
            ):
                await verify()
            with self._obs.span("memory.rank"):
                before = monotonic_ns()
                selected, excluded, algorithm, fallback = rank(checked, query, self._ranker)
                rank_ms = (monotonic_ns() - before) / 1e6
            with self._obs.span("memory.trim"):
                hits, context, size, scores = trim(selected, excluded, query, hidden)
            await verify()
            filtered = sum(isinstance(c, Excluded) for c in checked)
            stats = RetrievalStats(
                algorithm=algorithm,
                fallback=fallback,
                rank_ms=rank_ms,
                eligible=len(checked) - filtered,
                filtered=filtered,
                matched=len(selected),
                returned=len(hits),
            )
            usage.algorithm, usage.fallback = algorithm, fallback
            usage.eligible, usage.filtered, usage.returned = stats.eligible, filtered, len(hits)
            return Recall(
                hits=hits,
                excluded=tuple(excluded),
                context=context,
                bytes=size,
                elapsed_ms=(monotonic_ns() - started) / 1e6,
                scores=scores,
                stats=stats,
            )

    async def write(
        self,
        command: Command,
        provider: Provider | None = None,
        *,
        confirmed_rollback: bool = False,
    ) -> Result:
        with self._obs.span("memory.write"):
            self._authorize()
            cmd = Command.model_validate(command)
            prompt = PROMPTS.get(cmd.action)
            if bool(prompt) != (provider is not None) or type(confirmed_rollback) is not bool:
                raise ValueError("invalid model or recovery arguments")
            history = await self._store.events(self._scope, cmd.slot)
            if len(history) < cmd.expected:
                raise Conflict("missing predecessor")
            prefix = history[: cmd.expected]
            prior = prefix[-1] if prefix else None
            check_command(self._access, cmd, prior)
            inputs = dependencies(cmd, prior)
            guard = await self._guard(cmd.slot, inputs, share=bool(prompt))
            if cmd.action != "register" and not all(p.current for p in guard.proofs):
                raise Conflict("historical basis requires revalidation")
            request = fingerprint(
                [
                    self._access.data(),
                    cmd.data(),
                    prior.digest if prior else None,
                    [
                        provider.name,
                        provider.model,
                        prompt.identity,
                        LIMITS.model_dump(),
                        fingerprint(payload(cmd, prior, guard)),
                    ]
                    if prompt
                    else None,
                ]
            )
            if len(history) > cmd.expected:
                saved = history[cmd.expected]
                if saved.request != request:
                    raise Conflict("operation or version already used")
                guard = await self._guard(
                    cmd.slot, saved.inputs + saved.refs, share=bool(prompt)
                )
                await self._store.verify(self._scope, history[-1:], guard)
                guard.check()
                return Result(event=saved, duplicate=True)

            advice = None
            if prompt:
                calls = await self._store.calls(self._scope, cmd.key)
                if confirmed_rollback:
                    if (
                        len(calls) != 2
                        or calls[-1].request != request
                        or calls[-1].attempt.outcome != "accepted"
                        or not calls[-1].advice
                    ):
                        raise Conflict("no verified suggestion to recover")
                    advice = calls[-1].advice
                elif calls:
                    raise Conflict("reconcile original call before proceeding")
                else:
                    advice = await self._propose(
                        cmd, prior, prompt, provider, request, inputs, guard
                    )
            event = decide(self._access, cmd, request, prefix, guard, advice, self._clock())
            with self._obs.span("memory.commit"):
                await self._store.append(event, guard)
            saved = await self._store.events(self._scope, cmd.slot)
            if len(saved) < event.version or saved[event.version - 1] != event:
                raise Conflict("committed receipt unavailable")
            await self._store.verify(self._scope, saved[-1:], guard)
            guard.check()
            return Result(event=event, duplicate=False)

    async def _propose(self, cmd, prior, prompt, provider, request, inputs, guard):
        prepared = None

        def check(value):
            nonlocal prepared
            try:
                validate(cmd, value)
            except ValueError:
                return "请核对候选类型和适用范围。"
            prepared = value
            return None

        async def record(attempt: Attempt):
            accepted = attempt.outcome == "accepted"
            call = Call(
                scope=self._scope,
                slot=cmd.slot,
                key=cmd.key,
                actor=self._access.actor,
                previous=prior.digest if prior else None,
                at=self._clock(),
                request=request,
                refs=inputs,
                attempt=attempt,
                advice=prepared if accepted else None,
            )
            pending = attempt.outcome == "pending"
            if pending:
                # Only the winner of the unique claim may append a terminal receipt.
                await self._store.record(call, guard)
            try:
                if pending:
                    await self._store.preflight(call, guard)
                    guard.check()
                else:
                    await self._store.record(call, guard if accepted else None)
            except (PermissionError, Conflict):
                # Keep valid metering, never a derived answer after loss of authority.
                # Erasure also forbids re-creating even a metering row in that slot.
                if pending or accepted:
                    failure = call.model_copy(
                        update={
                            "advice": None,
                            "attempt": attempt.model_copy(update={"outcome": "denied"}),
                        }
                    )
                    await self._store.record(failure, None)
                raise

        with self._obs.span("memory.model"):
            return await Session(provider, self._obs, LIMITS, record).complete(
                prompt,
                payload(cmd, prior, guard),
                tuple(ref.binding for ref in inputs),
                guard.check,
                check,
            )
