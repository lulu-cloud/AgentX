"""Offline envelope and transaction safeguards. InnoDB contention is tested separately."""

from contextlib import asynccontextmanager
from hashlib import sha256
from io import StringIO
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from agentx import session_sql as sql
from agentx.runtime.store import InvalidCheckpoint, StoreError

SCOPE = "b" * 64
STATE = dict(scope=SCOPE, session_id=1, active=True, title="合成会话")
CONFIG = Path(__file__).resolve().parents[1] / "alembic.ini"


def test_session_migration_is_one_ddl_and_requires_online_empty_check():
    output = StringIO()
    config = Config(str(CONFIG), output_buffer=output)
    command.upgrade(config, "0005:0006", sql=True)
    ddl = output.getvalue()
    assert ddl.count("CREATE TABLE") == 1 and "CREATE TABLE interaction_sessions" in ddl
    assert "PRIMARY KEY (scope, session_id)" in ddl
    assert "UNIQUE (scope, active, session_id)" in ddl
    assert "InnoDB" in ddl and "CREATE INDEX" not in ddl
    with pytest.raises(RuntimeError, match="offline downgrade"):
        command.downgrade(config, "0006:0005", sql=True)


@pytest.mark.parametrize(
    "bad",
    [
        dict(scope=None),
        dict(scope=SCOPE.upper()),
        dict(session_id=True),
        dict(session_id=2),
        dict(active=1),
        dict(detail=[(1, 2)]),
        dict(detail={"a": {1: "value"}}),
        dict(detail=float("inf")),
        dict(detail="\ud800"),
    ],
)
def test_session_identity_and_lossless_json_required(bad):
    with pytest.raises(InvalidCheckpoint) as failure:
        sql._values(SCOPE, 1, {**STATE, **bad})
    assert failure.value.__context__ is None


def test_session_row_limit_includes_utf8_and_projections_must_agree():
    values = sql._values(SCOPE, 1, STATE)
    body = values["payload"].encode("utf-8")
    assert values["digest"] == sha256(body).hexdigest()
    row = dict(scope=SCOPE, session_id=1, **values)
    assert sql._load(SCOPE, 1, row) == STATE
    maximum = dict(STATE, title=STATE["title"] + "z" * (sql.MAX_SESSION_BYTES - len(body)))
    sql._values(SCOPE, 1, maximum)
    with pytest.raises(InvalidCheckpoint):
        sql._values(SCOPE, 1, dict(maximum, title=maximum["title"] + "z"))
    for changed in (
        dict(active=False),
        dict(scope="a" * 64),
        dict(session_id=2),
        dict(digest="0" * 64),
    ):
        with pytest.raises(InvalidCheckpoint):
            sql._load(SCOPE, 1, {**row, **changed})
    for p in (" " + row["payload"], '{"active":true,' + row["payload"][1:], "invalid"):
        with pytest.raises(InvalidCheckpoint) as failure:
            sql._load(SCOPE, 1, dict(row, payload=p, digest=sha256(p.encode()).hexdigest()))
        assert failure.value.__context__ is None


@pytest.mark.asyncio
async def test_invalid_keys_and_pagination_rejected_before_opening_any_transaction():
    store = sql.SQLSessionStore(None)
    for key in ((SCOPE, True), (SCOPE, 0), (SCOPE, 1 << 63), (SCOPE.upper(), 1)):
        with pytest.raises(ValueError):
            await store.read(*key)
        with pytest.raises(ValueError):
            store.for_start(*key, None)
    for page in (dict(after=False), dict(after=-1), dict(limit=True), dict(limit=1001)):
        with pytest.raises(ValueError):
            await store.discover(SCOPE, **page)


class _LostConfirmation:
    writes = 0

    @asynccontextmanager
    async def begin(self):
        yield self
        raise TimeoutError("private driver details")

    async def scalar(self, query):
        return 10

    async def execute(self, query):
        self.writes += 1


@pytest.mark.asyncio
async def test_session_create_rejects_io_in_callback_and_does_not_retry_unconfirmed_commit():
    async def async_build(now):
        pytest.fail("I/O in a transaction")

    db = _LostConfirmation()
    store = sql.SQLSessionStore(db)
    with pytest.raises(TypeError, match="synchronous"):
        await store.create(SCOPE, 1, async_build)
    assert db.writes == 0
    with pytest.raises(StoreError) as failure:
        await store.create(SCOPE, 1, lambda _: STATE)
    assert db.writes == 1
    assert failure.value.__cause__ is None and failure.value.__context__ is None
    assert "private" not in str(failure.value)
