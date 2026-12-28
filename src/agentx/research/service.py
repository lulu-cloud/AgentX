"""One request per Evidence revision, independent model receipts, atomic state append."""

from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agentx.evidence.materials import Rejected
from agentx.evidence.records import History
from agentx.evidence.schema_v1 import batches
from agentx.evidence.store import Conflict, Journal, _digest
from agentx.llm import Attempt, Limits, Provider, Session, fingerprint
from agentx.observability import Observability
from agentx.research.context import Context, Inputs
from agentx.research.model import UPDATE, ProgramProposal, Proposal, Snapshot
from agentx.research.reduce import apply
from agentx.research.schema_v1 import calls, versions

LIMITS = Limits(
    max_calls=1,
    max_attempts=1,
    input_bytes=96_000,
    output_tokens=12_000,
    overhead_tokens=32_000,
    tokens=150_000,
    timeout_s=180,
    allow_unreported_model=True,
)


class Research:
    def __init__(self, sessions: async_sessionmaker[AsyncSession], obs: Observability):
        self.sessions, self.obs = sessions, obs

    async def read(self, inputs: Inputs) -> tuple[History, tuple[Snapshot, ...]]:
        rid = inputs.dossier.research
        with self.obs.span("research.read", research_id=rid, run_id=inputs.reviews[-1].run):
            history = await inputs.load(Journal(self.sessions))
            async with self.sessions.begin() as tx:
                rows = (
                    await tx.execute(
                        versions.select()
                        .where(
                            versions.c.research == rid,
                            versions.c.version <= len(inputs.reviews),
                        )
                        .order_by(versions.c.version)
                    )
                ).all()
                records = {
                    (r.run, r.stage): r.payload
                    for r in await tx.execute(
                        calls.select().where(
                            calls.c.research == rid,
                            calls.c.run.in_([r.run for r in rows]),
                            calls.c.stage.in_(("reserve", "ready")),
                        )
                    )
                }
            # Reconstruct each decision over its own prefix. Never rebind to today's latest.
            states = []
            for index, row in enumerate(rows, 1):
                state = Snapshot.model_validate_json(row.payload)
                ready = records.get((row.run, "ready"))
                if (
                    not ready
                    or row.version != index
                    or row.run != state.run
                    or state.digest != row.digest
                    or records.get((row.run, "reserve")) != state.request_digest
                ):
                    raise Rejected("invalid research receipt")
                ctx = Context(
                    inputs.dossier,
                    History(history.batches[:index]),
                    states[-1] if states else None,
                )
                proposal = Proposal.model_validate_json(ready)
                if (
                    state.request_digest.startswith("program:")
                    and ctx.bind(proposal).request_digest != state.request_digest
                ):
                    raise Rejected("program receipt mismatch")
                if apply(ctx, proposal, state.request_digest, state.updated_at) != state:
                    raise Rejected("research history mismatch")
                states.append(state)
            inputs.authorize(history)
            return history, tuple(states)

    async def _stages(self, rid: int, run: int) -> dict[str, str]:
        async with self.sessions.begin() as tx:
            rows = await tx.execute(
                calls.select().where(calls.c.research == rid, calls.c.run == run)
            )
            return {row.stage: row.payload for row in rows}

    async def _record(self, ctx: Context, stages: dict[str, str]):
        try:
            async with self.sessions.begin() as tx:
                await tx.execute(
                    calls.insert(),
                    [
                        dict(
                            research=ctx.dossier.research,
                            run=ctx.review.run,
                            stage=stage,
                            payload=payload,
                        )
                        for stage, payload in stages.items()
                    ],
                )
        except sa.exc.IntegrityError:
            raise Conflict("concurrent request, reconcile original key") from None

    async def _append(self, ctx: Context, state: Snapshot, authorize) -> None:
        rid = state.dossier.research
        try:
            async with self.sessions.begin() as tx:
                # A current (locking) read on InnoDB, with no network call in this transaction.
                evidence = await tx.scalars(
                    sa.select(batches.c.digest)
                    .where(batches.c.research == rid)
                    .order_by(batches.c.revision)
                    .with_for_update(read=True)
                )
                if list(evidence) != [_digest(b) for b in ctx.history.batches]:
                    raise Conflict("stale evidence")
                head = await tx.scalar(
                    sa.select(versions.c.digest)
                    .where(versions.c.research == rid)
                    .order_by(versions.c.version.desc())
                    .limit(1)
                )
                if head != state.previous_digest:
                    raise Conflict("stale version")
                await tx.execute(
                    versions.insert().values(
                        research=rid,
                        run=state.run,
                        version=state.version,
                        digest=state.digest,
                        payload=state.model_dump_json(),
                    )
                )
                authorize()
        except sa.exc.IntegrityError:
            raise Conflict("concurrent version or duplicate key") from None

    async def update(
        self,
        inputs: Inputs,
        source: Provider | ProgramProposal,
        *,
        attempt: int = 1,
        confirmed_rollback: bool = False,
    ) -> tuple[Snapshot, bool]:
        """A duplicate returns the original receipt. Absence after reserve never means retry."""
        if type(confirmed_rollback) is not bool:
            raise Rejected("rollback confirmation must be boolean")
        if isinstance(source, Proposal) and not isinstance(source, ProgramProposal):
            raise Rejected("program proposal requires context binding")
        rid, run = inputs.dossier.research, inputs.reviews[-1].run
        with self.obs.span("research.update", research_id=rid, run_id=run):
            history, states = await self.read(inputs)
            expected = len(inputs.reviews) - 1
            if len(states) < expected or type(attempt) is not int or not 1 <= attempt <= 8:
                raise Conflict("missing predecessor or invalid attempt")
            ctx = Context(inputs.dossier, history, states[expected - 1] if expected else None)
            program = isinstance(source, ProgramProposal)
            if program:
                source = ProgramProposal.model_validate(source)
                if source.context_digest != fingerprint(ctx.request_context()):
                    raise Rejected("program context mismatch")
                key = source.request_digest
            else:
                origin = [
                    "model",
                    source.name,
                    source.model,
                    UPDATE.identity,
                    LIMITS.model_dump(),
                ]
                key = fingerprint([*ctx.request_context(), origin])
            if len(states) > expected:
                if states[-1].request_digest != key:
                    raise Conflict("key reused with different content")
                return states[-1], True
            stages = await self._stages(rid, run)
            if stages and stages.get("reserve") != key:
                raise Conflict("key reused with different content")
            async with self.sessions.begin() as tx:
                latest = await tx.scalar(
                    sa.select(sa.func.max(batches.c.revision)).where(batches.c.research == rid)
                )
                if latest != ctx.version:
                    raise Conflict("not current evidence")
            if confirmed_rollback:
                if "ready" not in stages:
                    raise Conflict("no verified proposal to recover")
                proposal = Proposal.model_validate_json(stages["ready"])
                if program and (
                    proposal != source.suggestion or ctx.bind(proposal).request_digest != key
                ):
                    raise Conflict("prepared program proposal changed")
            elif program:
                if stages:
                    raise Conflict("reconcile original request before retry")
                proposal = source.suggestion
                apply(ctx, proposal, key, datetime.now(UTC))
                await self._record(ctx, {"reserve": key, "ready": proposal.model_dump_json()})
            else:
                proposal = await self._propose(inputs, ctx, source, key, stages, attempt)
            state = apply(ctx, proposal, key, datetime.now(UTC))
            with self.obs.span("research.commit"):
                await self._append(
                    ctx, state, lambda: inputs.authorize(history, share=not program)
                )
            _, saved = await self.read(inputs)
            if saved[-1] != state:
                raise Rejected("readback mismatch")
            return state, False

    async def _propose(self, inputs, ctx, provider, key, stages, attempt) -> Proposal:
        if attempt == 1:
            if stages:
                raise Conflict("reconcile original request before retry")
        else:
            # Manual retry only after a terminal, metered rejection. No blind re-send.
            payload = stages.get(f"receipt{attempt - 1}")
            last = Attempt.model_validate_json(payload) if payload else None
            if (
                not last
                or last.outcome not in ("invalid_output", "rejected")
                or last.input_tokens is None
                or f"intent{attempt}" in stages
                or "ready" in stages
            ):
                raise Conflict("unconfirmed or ineligible retry")

        ready = None

        async def record(call: Attempt):
            if call.outcome == "pending":
                parts = {f"intent{attempt}": call.model_dump_json()}
                if attempt == 1:
                    parts["reserve"] = key
            else:
                parts = {f"receipt{attempt}": call.model_dump_json()}
                if call.outcome == "accepted":
                    parts["ready"] = ready.model_dump_json()
            await self._record(ctx, parts)

        def check(value: Proposal):
            nonlocal ready
            with self.obs.span("research.validate"):
                try:
                    apply(ctx, value, key, datetime.now(UTC))
                except Rejected:
                    return "请核对有效引用、假设、问题和更新规则。"
                ready = value
                return None

        data = ctx.data()
        return await Session(
            provider, self.obs, LIMITS, record, prior_calls=attempt - 1
        ).complete(
            UPDATE,
            data,
            tuple(entry["id"] for entry in data["evidence"]),
            lambda: inputs.authorize(ctx.history, share=True),
            check,
        )
