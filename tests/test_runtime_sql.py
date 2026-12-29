"""Offline checks for the storage boundary. Locking tests require MySQL."""

from contextlib import asynccontextmanager
from hashlib import sha256
from io import StringIO
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from agentx import runtime_sql as sql
from agentx.runtime.store import InvalidCheckpoint, StoreError

SCOPE = "a" * 64
STATE = dict(scope=SCOPE, run_id=1, active=True, unsettled=False, note="🧭")
CONFIG = Path(__file__).resolve().parents[1] / "alembic.ini"


def test_migration_is_one_ddl_and_refuses_unchecked_downgrade():
    output = StringIO()
    config = Config(str(CONFIG), output_buffer=output)
    command.upgrade(config, "0004:0005", sql=True)
    ddl = output.getvalue()
    assert "CREATE TABLE runtime_runs" in ddl and "InnoDB" in ddl
    assert "UNIQUE (scope, active, run_id)" in ddl
    assert "UNIQUE (scope, unsettled, run_id)" in ddl
    assert "CREATE INDEX" not in ddl
    with pytest.raises(RuntimeError, match="offline downgrade"):
        command.downgrade(config, "0005:0004", sql=True)


@pytest.mark.parametrize(
    "bad",
    [
        dict(run_id=2),
        dict(run_id=True),
        dict(scope=SCOPE.upper()),
        dict(active=1),
        dict(unsettled=None),
        dict(extra={1: "integer key"}),
        dict(extra=[("not", "a", "list")]),
        dict(extra=[float("nan")]),
        dict(extra="\ud800"),
    ],
)
def test_invalid_checkpoint_cannot_be_written(bad):
    with pytest.raises(InvalidCheckpoint) as failure:
        sql._values(SCOPE, 1, {**STATE, **bad})
    assert failure.value.__context__ is None


def test_exact_limit_in_utf8_bytes_and_consistent_hash():
    row = dict(scope=SCOPE, run_id=1, **sql._values(SCOPE, 1, STATE))
    raw = row["payload"].encode()
    assert len(raw) > len(row["payload"])
    assert row["digest"] == sha256(raw).hexdigest()
    assert sql._load(SCOPE, 1, row) == STATE
    over = dict(STATE, note="a" * (sql.MAX_BYTES - len(raw)) + "🧭")
    sql._values(SCOPE, 1, over)
    with pytest.raises(InvalidCheckpoint):
        sql._values(SCOPE, 1, dict(over, note=over["note"] + "b"))


def test_corrupt_replay_and_noncanonical_json_fail_closed():
    row = dict(scope=SCOPE, run_id=1, **sql._values(SCOPE, 1, STATE))
    for changed in (
        dict(digest="0" * 64),
        dict(scope="b" * 64),
        dict(run_id=2),
        dict(active=False),
        dict(unsettled=True),
    ):
        with pytest.raises(InvalidCheckpoint):
            sql._load(SCOPE, 1, {**row, **changed})
    for text in (" " + row["payload"], '{"active":false,' + row["payload"][1:], "broken"):
        with pytest.raises(InvalidCheckpoint) as failure:
            sql._load(
                SCOPE, 1, dict(row, payload=text, digest=sha256(text.encode()).hexdigest())
            )
        assert failure.value.__context__ is None


@pytest.mark.asyncio
async def test_invalid_keys_and_page_limits_fail_before_database_access():
    store = sql.SQLRunStore(None)
    for key in ((SCOPE, True), (SCOPE, 0), (SCOPE, 2**63), ("f" * 63, 1), (SCOPE.upper(), 1)):
        with pytest.raises(ValueError):
            await store.read(*key)
    for page in (dict(after=-1), dict(limit=0), dict(limit=1001), dict(unsettled=1)):
        with pytest.raises(ValueError):
            await store.discover(SCOPE, **page)


class _CommitTimeout:
    inserted = 0

    @asynccontextmanager
    async def begin(self):
        yield self
        raise TimeoutError("synthetic database details")

    async def scalar(self, query):
        return 10

    async def execute(self, query):
        self.inserted += 1


@pytest.mark.asyncio
async def test_failed_commit_is_redacted_and_not_retried():
    sessions = _CommitTimeout()
    with pytest.raises(StoreError) as failure:
        await sql.SQLRunStore(sessions).create(SCOPE, 1, lambda now: STATE)
    assert sessions.inserted == 1
    assert failure.value.__context__ is None and failure.value.__cause__ is None
    assert "synthetic" not in str(failure.value)


@pytest.mark.asyncio
async def test_async_change_callback_is_never_awaited_inside_the_transaction():
    async def build(now):
        pytest.fail("unexpected async callback")

    sessions = _CommitTimeout()
    with pytest.raises(TypeError, match="synchronous"):
        await sql.SQLRunStore(sessions).create(SCOPE, 1, build)
    assert sessions.inserted == 0
