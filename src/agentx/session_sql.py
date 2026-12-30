"""Short transactions for the application queue and its handoff to the runtime.

The trusted caller binds the authenticated scope and checks the queue head inside
edit(). The runtime still owns all checkpoint contents and subsequent mutations.
"""

from collections.abc import Callable

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agentx.llm import decode
from agentx.runtime.store import InvalidCheckpoint
from agentx.runtime_sql import (
    _CLOCK,
    SQLRunStore,
    _check_key,
    _insert_once,
    _Missing,
    _payload,
    _Transactions,
)
from agentx.session_schema_v1 import sessions

MAX_SESSION_BYTES = 2 * 1024 * 1024


def _key(scope: str, sid: int):
    return (sessions.c.scope == scope) & (sessions.c.session_id == sid)


def _values(scope: str, sid: int, state: dict) -> dict:
    if (
        type(state) is not dict
        or type(state.get("scope")) is not str
        or state["scope"] != scope
        or type(state.get("session_id")) is not int
        or state["session_id"] != sid
        or type(state.get("active")) is not bool
    ):
        raise InvalidCheckpoint("inconsistent session envelope")
    return {"active": state["active"], **_payload(state, MAX_SESSION_BYTES)}


def _load(scope: str, sid: int, row) -> dict:
    try:
        payload = row["payload"]
        if type(payload) is str and len(payload.encode("utf-8")) <= MAX_SESSION_BYTES:
            state = decode(payload)
            if dict(row) == dict(scope=scope, session_id=sid, **_values(scope, sid, state)):
                return state
    except (TypeError, ValueError, RecursionError):
        pass
    raise InvalidCheckpoint("inconsistent stored session")


async def _current(tx: AsyncSession, scope: str, sid: int, *, shared: bool):
    query = sessions.select().where(_key(scope, sid)).with_for_update(read=shared)
    row = (await tx.execute(query)).mappings().one_or_none()
    if row is None:
        raise _Missing("session not found")
    state = _load(scope, sid, row)
    return state, row.digest, await tx.scalar(_CLOCK)


async def _save(tx, scope, sid, original, values):
    update = (
        sessions.update()
        .where(_key(scope, sid), sessions.c.digest == original)
        .values(**values)
    )
    if (await tx.execute(update)).rowcount != 1:
        raise InvalidCheckpoint("session changed during transaction")


class _Start(SQLRunStore):
    """A run store with a single customized transition: queued to started."""

    def __init__(self, factory, scope, sid, edit):
        super().__init__(factory)
        self._parent = scope, sid
        self._edit = edit

    async def create(self, scope: str, run_id: int, build: Callable[[int], dict]) -> None:
        _check_key(scope, run_id)
        partition, sid = self._parent

        async def insert(tx, apply):
            # The only cross-table operation. Lock the session first, and sample
            # the DB clock once after the wait for both admission and the run.
            state, original, now = await _current(tx, partition, sid, shared=False)
            apply(self._edit, state, now)
            values = _values(partition, sid, state)
            if not values["active"] or values["digest"] == original:
                raise InvalidCheckpoint("start requires a queue transition")
            run = apply(build, now)
            await _save(tx, partition, sid, original, values)
            await self._insert(tx, scope, run_id, run)

        await self._transaction(insert)


class SQLSessionStore(_Transactions):
    def __init__(self, factory: async_sessionmaker[AsyncSession]):
        super().__init__(factory)
        self.runs = SQLRunStore(factory)

    async def create(self, scope: str, sid: int, build: Callable[[int], dict]) -> None:
        _check_key(scope, sid)

        async def insert(tx, apply):
            state = apply(build, await tx.scalar(_CLOCK))
            values = _values(scope, sid, state)
            statement = sessions.insert().values(scope=scope, session_id=sid, **values)
            await _insert_once(tx, statement)

        await self._transaction(insert)

    async def read(self, scope: str, sid: int) -> tuple[dict, int]:
        _check_key(scope, sid)

        async def select(tx, _):
            state, _, now = await _current(tx, scope, sid, shared=True)
            return state, now

        return await self._transaction(select)

    async def change[T](self, scope: str, sid: int, edit: Callable[[dict, int], T]) -> T:
        _check_key(scope, sid)

        async def modify(tx, apply):
            state, original, now = await _current(tx, scope, sid, shared=False)
            result = apply(edit, state, now)
            values = _values(scope, sid, state)
            if values["digest"] != original:
                await _save(tx, scope, sid, original, values)
            return result

        return await self._transaction(modify)

    def for_start(
        self, scope: str, sid: int, edit: Callable[[dict, int], object]
    ) -> SQLRunStore:
        _check_key(scope, sid)
        return _Start(self._sessions, scope, sid, edit)

    async def discover(
        self, scope: str, *, after: int = 0, limit: int = 100, active_only: bool = True
    ) -> tuple[int, ...]:
        _check_key(scope, after, cursor=True)
        if type(active_only) is not bool or type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("invalid session page")
        query = (
            sa.select(sessions.c.session_id)
            .where(
                sessions.c.scope == scope,
                sessions.c.active == sa.true() if active_only else sa.true(),
                sessions.c.session_id > after,
            )
            .order_by(sessions.c.session_id)
            .limit(limit)
        )

        async def page(tx, _):
            return tuple(await tx.scalars(query))

        return await self._transaction(page)
