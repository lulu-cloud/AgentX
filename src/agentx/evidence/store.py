"""Append one evidence batch at a time. Separate durable call records from business commits."""

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager, nullcontext

import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from agentx.evidence import schema_v1 as db
from agentx.evidence.materials import Rejected, Scope, Source
from agentx.evidence.records import Assessment, Batch, Evidence, History, Receipt, Review
from agentx.llm import Attempt, fingerprint


class Conflict(RuntimeError):
    """Re-open the history. Do not replay a possibly sent request on a fresh key."""


def _restore(record_type, payload):
    try:
        return record_type.model_validate_json(payload)
    except ValidationError:
        raise Rejected("invalid history record") from None


def _digest(batch: Batch) -> str:
    return fingerprint(batch.model_dump(mode="json"))


class Journal:
    def __init__(self, sessions: async_sessionmaker[AsyncSession], *, single_connection=False):
        self._sessions = sessions
        self._lock = asyncio.Lock() if single_connection else nullcontext()

    @asynccontextmanager
    async def _transaction(self):
        # SQLite :memory: uses one connection. MySQL has independent database transactions.
        async with self._lock, self._sessions.begin() as session:
            yield session

    async def _check_new(self, review: Review, previous: int) -> None:
        async with self._transaction() as tx:
            head = await tx.scalar(
                sa.select(sa.func.max(db.batches.c.revision)).where(
                    db.batches.c.research == review.research
                )
            )
            if (head or 0) != previous:
                raise Conflict("stale evidence history")
            if (
                await tx.scalar(
                    sa.select(db.calls.c.call_id)
                    .where(db.calls.c.research == review.research, db.calls.c.run == review.run)
                    .limit(1)
                )
            ) is not None:
                raise Conflict("prior request without confirmed batch, reconcile first")

    @staticmethod
    async def _reserve(tx: AsyncSession, review: Review) -> None:
        # Claim the same key on both paths. A fact-only writer must not slip between
        # a concurrent reader's idempotency check and its first paid call.
        await tx.execute(
            db.calls.insert().values(
                research=review.research,
                run=review.run,
                call_id=0,
                stage="reserve",
                payload=fingerprint(review.model_dump(mode="json")),
            )
        )

    async def _record(self, review: Review, attempt: Attempt) -> None:
        attempt = Attempt.model_validate(attempt)
        try:
            async with self._transaction() as tx:
                if attempt.call_id == 1 and attempt.outcome == "pending":
                    await self._reserve(tx, review)
                await tx.execute(
                    db.calls.insert().values(
                        research=review.research,
                        run=review.run,
                        call_id=attempt.call_id,
                        stage="intent" if attempt.outcome == "pending" else "receipt",
                        payload=attempt.model_dump_json(),
                    )
                )
        except sa.exc.IntegrityError:
            raise Conflict("call already recorded, reconcile by original key") from None

    async def _save(self, batch: Batch, authorize) -> None:
        batch = Batch.model_validate(batch)
        receipt = batch.receipt
        key = dict(research=receipt.request.research, run=receipt.request.run)
        try:
            async with self._transaction() as tx:
                if not batch.attempts:
                    await self._reserve(tx, receipt.request)
                await tx.execute(
                    db.batches.insert().values(
                        **key,
                        revision=receipt.revision,
                        digest=_digest(batch),
                        payload=receipt.model_dump_json(),
                    )
                )
                if batch.entries:
                    await tx.execute(
                        db.entries.insert(),
                        [
                            {**key, "evidence": e.source.ref, "payload": e.model_dump_json()}
                            for e in batch.entries
                        ],
                    )
                if batch.assessments:
                    await tx.execute(
                        db.assessments.insert(),
                        [
                            {
                                **key,
                                "evidence": a.judgment.evidence,
                                "hypothesis": a.judgment.hypothesis,
                                "version": a.version,
                                "payload": a.model_dump_json(),
                            }
                            for a in batch.assessments
                        ],
                    )
                authorize()  # synchronous checks against an authorized local projection
        except sa.exc.IntegrityError:
            raise Conflict("concurrent revision or duplicate key") from None

    async def history(
        self, scope: Scope, *, by_revision: tuple[tuple[Review, Scope], ...] | None = None
    ) -> History:
        """Fail closed on a missing dependency, including a previously authorized excerpt."""
        result = []
        async with self._transaction() as tx:
            query = db.batches.select().where(db.batches.c.research == scope.research)
            if by_revision is not None:
                # Reopen a bounded prefix under each batch's own original permission.
                query = query.where(db.batches.c.revision <= len(by_revision))
            rows = (await tx.execute(query.order_by(db.batches.c.revision))).all()
            visible = {}
            for revision, row in enumerate(rows, 1):
                receipt = _restore(Receipt, row.payload)
                req = receipt.request
                if (
                    revision != row.revision
                    or row.revision != receipt.revision
                    or req.run != row.run
                    or req.research != scope.research
                    or req.purpose != scope.purpose
                ):
                    raise Rejected("inconsistent receipt")
                if req.as_of <= scope.as_of:
                    grant = scope
                    if by_revision is not None:
                        approved, grant = by_revision[revision - 1]
                        if (
                            approved != req
                            or grant.research != req.research
                            or grant.purpose != req.purpose
                            or grant.as_of != req.as_of
                        ):
                            raise Rejected("wrong batch scope")
                    visible[row.run] = (receipt, row.digest, grant)
            # Never deserialize out-of-scope model payloads, including future attempts.
            if not visible:
                return History(())
            parts = defaultdict(list)
            for table, cls in (
                (db.entries, Evidence),
                (db.assessments, Assessment),
                (db.calls, Attempt),
            ):
                query = table.select().where(
                    table.c.research == scope.research, table.c.run.in_(tuple(visible))
                )
                if table is db.calls:
                    query = query.where(table.c.stage == "receipt")
                for row in (await tx.execute(query)).all():
                    parts[row.run, cls].append(_restore(cls, row.payload))
        # Reads are deliberately for a short case history, not an unbounded retrieval service.
        for run, (receipt, digest, grant) in visible.items():
            batch = Batch(
                receipt=receipt,
                entries=tuple(sorted(parts[run, Evidence], key=lambda e: e.source.ref)),
                assessments=tuple(
                    sorted(
                        parts[run, Assessment],
                        key=lambda a: (a.judgment.evidence, a.judgment.hypothesis),
                    )
                ),
                attempts=tuple(sorted(parts[run, Attempt], key=lambda a: a.call_id)),
            )
            if _digest(batch) != digest:
                raise Rejected("incomplete history")
            for pin in receipt.pins:
                grant.verify(pin)
            result.append(batch)
        return History(tuple(result))

    async def expand(self, scope: Scope, ref: str) -> Source:
        history = await self.history(scope)
        if entry := history.entries.get(ref):
            return scope.verify(entry.source.pin())
        # A reprint is still a citable location. Never substitute the original document.
        if pin := history.citable_aliases.get(ref):
            return scope.verify(pin)
        raise Rejected("unknown evidence")


@asynccontextmanager
async def memory_journal():
    """Only the disposable demo/test database creates its own tables. No environment lookup."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", hide_parameters=True)
    try:
        async with engine.begin() as connection:
            await connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            await connection.run_sync(db.metadata.create_all)
        yield Journal(async_sessionmaker(engine), single_connection=True)
    finally:
        await engine.dispose()
