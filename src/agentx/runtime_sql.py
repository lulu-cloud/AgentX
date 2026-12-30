"""Current reads and short InnoDB transactions for the reliable runtime."""

import inspect
import re
from collections.abc import Callable
from hashlib import sha256

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agentx.llm import decode, encode
from agentx.runtime.store import MAX_BYTES, InvalidCheckpoint, RunExists, StoreError
from agentx.runtime_schema_v1 import runs

# MySQL samples UTC_TIMESTAMP at the beginning of the statement. Always issue
# this SELECT *after* the locking read, so the lock wait consumes the lease.
_CLOCK = sa.text("SELECT TIMESTAMPDIFF(MICROSECOND, '1970-01-01', UTC_TIMESTAMP(6))")


def _check_key(scope: str, identity: int, *, cursor: bool = False) -> None:
    if (
        type(scope) is not str
        or not re.fullmatch("[a-f0-9]{64}", scope)
        or type(identity) is not int
        or not (0 if cursor else 1) <= identity < 1 << 63
    ):
        raise ValueError("invalid storage identity")


def _id(scope: str, run_id: int):
    return (runs.c.scope == scope) & (runs.c.run_id == run_id)


def _plain(value) -> bool:
    # Reject lossy coercions such as tuple -> list or integer dict keys -> text.
    if type(value) is dict:
        return all(type(k) is str and _plain(v) for k, v in value.items())
    if type(value) is list:
        return all(_plain(item) for item in value)
    return value is None or type(value) in (str, int, float, bool)


def _payload(state: dict, maximum: int) -> dict:
    try:
        if not _plain(state):
            raise InvalidCheckpoint("non-JSON payload")
        payload = encode(state)
        raw = payload.encode("utf-8")
        if len(raw) <= maximum:
            return {"payload": payload, "digest": sha256(raw).hexdigest()}
    except (TypeError, ValueError, RecursionError):
        pass
    raise InvalidCheckpoint("invalid or oversized payload")


def _values(scope: str, run_id: int, state: dict) -> dict:
    if (
        type(state) is not dict
        or type(state.get("scope")) is not str
        or state["scope"] != scope
        or type(state.get("run_id")) is not int
        or state["run_id"] != run_id
        or type(state.get("active")) is not bool
        or type(state.get("unsettled")) is not bool
    ):
        raise InvalidCheckpoint("inconsistent run envelope")
    return {
        "active": state["active"],
        "unsettled": state["unsettled"],
        **_payload(state, MAX_BYTES),
    }


def _load(scope: str, run_id: int, row) -> dict:
    try:
        payload = row["payload"]
        if type(payload) is str and len(payload.encode("utf-8")) <= MAX_BYTES:
            state = decode(payload)
            if dict(row) == dict(scope=scope, run_id=run_id, **_values(scope, run_id, state)):
                return state
    except (TypeError, ValueError, RecursionError):
        pass
    raise InvalidCheckpoint("inconsistent stored run")


class _Missing(KeyError):
    """Only an authoritative missing row is a lookup miss."""


async def _insert_once(tx: AsyncSession, statement) -> None:
    try:
        await tx.execute(statement)
    except sa.exc.IntegrityError as error:
        if error.orig.args[:1] != (1062,):
            raise
    else:
        return
    raise RunExists("identity in use")


class _Transactions:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self._sessions = sessions

    async def _transaction(self, operation):
        # Application decisions may raise to roll back. Distinguish them from
        # driver exceptions even during begin/commit or rollback after a callback.
        rejected = None

        def apply(callback, *args):
            nonlocal rejected
            try:
                result = callback(*args)
                if inspect.isawaitable(result):
                    if inspect.iscoroutine(result):
                        result.close()
                    raise TypeError("synchronous checkpoint operation required")
                return result
            except Exception as error:
                rejected = error
                raise

        try:
            async with self._sessions.begin() as tx:
                return await operation(tx, apply)
        except (_Missing, InvalidCheckpoint, RunExists):
            raise
        except Exception as error:
            if error is rejected:
                raise
        # Keep this boundary outside both __aexit__ and the exception handler.
        # An asynchronous context manager would reattach driver details via __context__.
        raise StoreError("check authoritative state before continuing")


class SQLRunStore(_Transactions):
    @staticmethod
    async def _insert(tx: AsyncSession, scope: str, run_id: int, state: dict):
        values = _values(scope, run_id, state)
        statement = runs.insert().values(scope=scope, run_id=run_id, **values)
        await _insert_once(tx, statement)

    async def create(self, scope: str, run_id: int, build: Callable[[int], dict]) -> None:
        _check_key(scope, run_id)

        async def insert(tx, apply):
            state = apply(build, await tx.scalar(_CLOCK))
            await self._insert(tx, scope, run_id, state)

        await self._transaction(insert)

    @staticmethod
    async def _current(tx: AsyncSession, scope: str, run_id: int, *, shared: bool):
        query = runs.select().where(_id(scope, run_id)).with_for_update(read=shared)
        row = (await tx.execute(query)).mappings().one_or_none()
        if row is None:
            raise _Missing("run not found")
        state = _load(scope, run_id, row)
        return state, row.digest, await tx.scalar(_CLOCK)

    async def read(self, scope: str, run_id: int) -> tuple[dict, int]:
        _check_key(scope, run_id)

        async def select(tx, _):
            state, _, now = await self._current(tx, scope, run_id, shared=True)
            return state, now

        return await self._transaction(select)

    async def change[T](self, scope: str, run_id: int, edit: Callable[[dict, int], T]) -> T:
        _check_key(scope, run_id)

        async def modify(tx, apply):
            state, original, now = await self._current(tx, scope, run_id, shared=False)
            result = apply(edit, state, now)
            values = _values(scope, run_id, state)
            if values["digest"] != original:
                update = (
                    runs.update()
                    .where(_id(scope, run_id), runs.c.digest == original)
                    .values(**values)
                )
                if (await tx.execute(update)).rowcount != 1:
                    raise InvalidCheckpoint("run changed during transaction")
            return result

        return await self._transaction(modify)

    async def discover(
        self, scope: str, *, after: int = 0, limit: int = 100, unsettled: bool = False
    ) -> tuple[int, ...]:
        _check_key(scope, after, cursor=True)
        if type(limit) is not int or not 1 <= limit <= 1000 or type(unsettled) is not bool:
            raise ValueError("invalid run page")
        flag = runs.c.unsettled if unsettled else runs.c.active
        query = (
            sa.select(runs.c.run_id)
            .where(runs.c.scope == scope, flag == sa.true(), runs.c.run_id > after)
            .order_by(runs.c.run_id)
            .limit(limit)
        )

        async def page(tx, _):
            return tuple(await tx.scalars(query))

        return await self._transaction(page)
