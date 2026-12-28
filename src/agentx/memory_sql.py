"""Short transactions for Memory. SQL stays outside the domain package."""

import asyncio
from contextlib import asynccontextmanager, nullcontext
from weakref import WeakKeyDictionary

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agentx.llm import fingerprint
from agentx.memory.model import Call, Conflict, Event, Guard, Scope, Slot
from agentx.memory_schema_v1 import calls, events

# A SQLite in-memory engine shares a single physical connection. MySQL uses DB locks.
_sqlite_locks = WeakKeyDictionary()


def _restore(cls, row, scope):
    try:
        value = cls.model_validate_json(row.payload)
        if (
            value.scope == scope
            and row.scope == scope.digest
            and value.digest == row.digest
            and value.slot.digest == row.slot
            and fingerprint(value.key) == row.operation
        ):
            return value
    except ValueError:
        pass
    raise Conflict("inconsistent stored record")


def _marker(scope, slot):
    return (calls.c.scope == scope) & (calls.c.operation == slot) & (calls.c.stage == "slot")


async def _open(tx, scope, slot):
    # A persistent, content-free sentinel serializes an explicit purge against late writes.
    query = sa.select(calls.c.payload).where(_marker(scope, slot))
    if await tx.scalar(query) is None:
        await tx.execute(
            calls.insert().values(
                scope=scope,
                slot=slot,
                operation=slot,
                stage="slot",
                digest=slot,
                payload="open",
            )
        )
    elif await tx.scalar(query.with_for_update(read=True)) != "open":
        raise PermissionError("entry erased")


async def _head(tx, scope, slot, *, lock=False):
    query = (
        sa.select(events.c.digest)
        .where(events.c.scope == scope, events.c.slot == slot)
        .order_by(events.c.version.desc())
        .limit(1)
    )
    return await tx.scalar(query.with_for_update(read=True) if lock else query)


class SQLStore:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self._sessions = sessions
        engine = sessions.kw["bind"]
        self._lock = (
            _sqlite_locks.setdefault(engine, asyncio.Lock())
            if engine.dialect.name == "sqlite"
            else nullcontext()
        )

    @asynccontextmanager
    async def _transaction(self):
        try:
            async with self._lock, self._sessions.begin() as tx:
                yield tx
        except sa.exc.IntegrityError:
            raise Conflict("concurrent operation, reconcile original key") from None
        except sa.exc.OperationalError as error:
            if error.orig.args and error.orig.args[0] in (1205, 1213):
                raise Conflict("transaction contended, reconcile original key") from None
            raise

    async def events(self, scope: Scope, slot: Slot | None = None) -> tuple[Event, ...]:
        query = events.select().where(events.c.scope == scope.digest)
        if slot:
            query = query.where(events.c.slot == slot.digest)
        result, heads = [], {}
        async with self._transaction() as tx:
            for row in await tx.execute(query.order_by(events.c.slot, events.c.version)):
                event = _restore(Event, row, scope)
                prior = heads.get(row.slot)
                if (
                    event.version != row.version
                    or event.version != (prior.version + 1 if prior else 1)
                    or event.previous != (prior.digest if prior else None)
                    or (prior and prior.at > event.at)
                ):
                    raise Conflict("discontinuous memory history")
                heads[row.slot] = event
                result.append(event)
        return tuple(result)

    async def calls(self, scope: Scope, key: str) -> tuple[Call, ...]:
        async with self._transaction() as tx:
            query = (
                calls.select()
                .where(
                    calls.c.scope == scope.digest,
                    calls.c.operation == fingerprint(key),
                    calls.c.stage.in_(("intent", "receipt")),
                    calls.c.payload != "",
                )
                .order_by(calls.c.stage)
            )
            records = tuple(_restore(Call, row, scope) for row in await tx.execute(query))
        if records and (
            records[0].attempt.outcome != "pending"
            or records[0].advice
            or (
                len(records) == 2
                and (
                    records[-1].request != records[0].request
                    or records[-1].previous != records[0].previous
                    or records[-1].attempt.input_digest != records[0].attempt.input_digest
                    or records[-1].attempt.outcome == "pending"
                    or records[-1].refs != records[0].refs
                    or records[-1].slot != records[0].slot
                )
            )
        ):
            raise Conflict("inconsistent call history")
        return records

    async def record(self, call: Call, guard: Guard | None) -> None:
        intent = call.attempt.outcome == "pending"
        scope, slot = call.scope.digest, call.slot.digest
        async with self._transaction() as tx:
            await _open(tx, scope, slot)
            if guard:
                await guard.fence(tx)
            if guard and await _head(tx, scope, slot, lock=not intent) != call.previous:
                raise Conflict("memory changed during model operation")
            await tx.execute(
                calls.insert().values(
                    scope=scope,
                    slot=slot,
                    operation=fingerprint(call.key),
                    stage="intent" if intent else "receipt",
                    payload=call.model_dump_json(),
                    digest=call.digest,
                )
            )
            if guard:
                guard.check()

    async def preflight(self, intent: Call, guard: Guard):
        """Fresh short transaction after the intent commits, before provider dispatch."""
        scope, slot = intent.scope.digest, intent.slot.digest
        async with self._transaction() as tx:
            marker = sa.select(calls.c.payload).where(_marker(scope, slot))
            if await tx.scalar(marker.with_for_update(read=True)) != "open":
                raise PermissionError("entry erased")
            rows = (
                await tx.execute(
                    calls.select()
                    .where(
                        calls.c.scope == scope,
                        calls.c.operation == fingerprint(intent.key),
                        calls.c.stage.in_(("intent", "receipt")),
                    )
                    .with_for_update(read=True)
                )
            ).all()
            if (
                len(rows) != 1
                or rows[0].stage != "intent"
                or _restore(Call, rows[0], intent.scope) != intent
            ):
                raise Conflict("unconfirmed model intent")
            await guard.fence(tx)
            if await _head(tx, scope, slot, lock=True) != intent.previous:
                raise Conflict("memory changed before model dispatch")
            guard.check()

    async def append(self, event: Event, guard: Guard):
        scope, slot, operation = event.scope.digest, event.slot.digest, fingerprint(event.key)
        async with self._transaction() as tx:
            await _open(tx, scope, slot)
            await guard.fence(tx)
            if await _head(tx, scope, slot) != event.previous:
                raise Conflict("stale head")
            if event.advice is None:
                # Program writes and model sends must compete for the same operation.
                await tx.execute(
                    calls.insert().values(
                        scope=scope,
                        slot=slot,
                        operation=operation,
                        stage="intent",
                        payload="",
                        digest=event.request,
                    )
                )
            await tx.execute(
                events.insert().values(
                    scope=scope,
                    slot=slot,
                    operation=operation,
                    version=event.version,
                    digest=event.digest,
                    payload=event.model_dump_json(),
                )
            )
            guard.check()

    async def verify(
        self, scope: Scope, heads: tuple[Event, ...], guard: Guard, *, complete: bool = False
    ):
        async with self._transaction() as tx:
            await guard.fence(tx)
            if complete:
                # A new, more specific slot can change which of the old slots is applicable.
                query = (
                    sa.select(events.c.slot, events.c.digest)
                    .where(events.c.scope == scope.digest)
                    .order_by(events.c.slot, events.c.version)
                )
                current = {row.slot: row.digest for row in await tx.execute(query)}
                if current != {head.slot.digest: head.digest for head in heads}:
                    raise Conflict("scope changed while reading")
            else:
                for head in heads:
                    if await _head(tx, scope.digest, head.slot.digest) != head.digest:
                        raise Conflict("memory changed while reading")
            guard.check()

    async def erase(self, scope: Scope, slot: Slot, guard: Guard):
        # Dedicated credentials only. A tombstone has no body, reason, actor or source pin.
        partition, stream = scope.digest, slot.digest
        async with self._transaction() as tx:
            guard.check()
            query = sa.select(calls.c.payload).where(_marker(partition, stream))
            if await tx.scalar(query.with_for_update()) == "erased":
                return
            for table in (events, calls):
                await tx.execute(
                    table.delete().where(table.c.scope == partition, table.c.slot == stream)
                )
            await tx.execute(
                calls.insert().values(
                    scope=partition,
                    slot=stream,
                    operation=stream,
                    stage="slot",
                    digest=stream,
                    payload="erased",
                )
            )
            guard.check()
