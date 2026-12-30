"""Explicitly collected by scripts/test_mysql.py, never uses application env targets."""

import asyncio
import os
import subprocess
import sys

import pytest
from pydantic import SecretStr
from sqlalchemy import event, exc, text

from agentx._evidence_example import SECOND, example_reader, fake, first_review, scripted
from agentx.evidence.materials import Scope
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Conflict, Journal
from agentx.evidence_demo import run_demo
from agentx.llm import Attempt, FakeModel, ModelError, Reply, encode
from agentx.observability import Observability
from agentx.persistence import DatabaseSettings, open_database
from agentx.runtime.store import InvalidCheckpoint, RunExists, StoreError
from agentx.runtime_sql import SQLRunStore
from agentx.session_sql import SQLSessionStore

EVIDENCE = ["evidence_assessments", "evidence_batches", "evidence_calls", "evidence_entries"]
RESEARCH = ["research_calls", "research_versions"]
APPEND_ONLY = EVIDENCE + ["memory_calls", "memory_events"] + RESEARCH
RUN_TABLES = APPEND_ONLY + ["runtime_runs"]
BUSINESS = sorted(RUN_TABLES + ["interaction_sessions"])


@pytest.fixture(scope="module")
def app():
    return DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ["AGENTX_TEST_PORT"]),
        database="agentx",
        username="ax_app",
        password=os.environ["AGENTX_TEST_APP_KEY"],
    )


async def schema(app):
    async with open_database(app) as sessions, sessions.begin() as session:
        version = await session.scalar(text("SELECT VERSION()"))
        assert version.startswith("8.4."), version
        tables = (await session.scalars(text("SHOW TABLES"))).all()
        if not tables:
            return None
        versions = (
            await session.scalars(text("SELECT version_num FROM alembic_version"))
        ).all()
        expected = {
            "0002": EVIDENCE,
            "0003": EVIDENCE + RESEARCH,
            "0004": APPEND_ONLY,
            "0005": RUN_TABLES,
            "0006": BUSINESS,
        }.get(versions[0] if versions else None, [])
        assert tables == ["alembic_version"] + expected
        return versions


def migration_trial(app):
    # Run destructive downgrade checks on a second empty, disposable schema only.
    app = app.model_copy(
        update={
            "database": "migration_trial",
            "username": "ax_migration",
            "password": SecretStr(os.environ["AGENTX_TEST_MIGRATION_KEY"]),
        }
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("AGENTX_")}
    env.update(
        AGENTX_DB_HOST=app.host,
        AGENTX_DB_PORT=str(app.port),
        AGENTX_DB_NAME=app.database,
        AGENTX_MIGRATION_USER="ax_migration",
        AGENTX_MIGRATION_PASSWORD=os.environ["AGENTX_TEST_MIGRATION_KEY"],
    )
    return app, env


@pytest.fixture(scope="module")
def migration_history(app):
    app, env = migration_trial(app)
    history = [asyncio.run(schema(app))]
    assert history == [None], "Migration test requires an empty database"
    for command, revision in [
        ("upgrade", "0001"),
        ("upgrade", "0002"),
        ("upgrade", "0003"),
        ("upgrade", "0004"),
        ("upgrade", "0005"),
        ("upgrade", "head"),
        ("downgrade", "0005"),
        ("downgrade", "0004"),
        ("downgrade", "0003"),
        ("downgrade", "0002"),
        ("downgrade", "0001"),
        ("downgrade", "base"),
        ("upgrade", "head"),
    ]:
        subprocess.run(
            [sys.executable, "-m", "alembic", command, revision],
            env=env,
            check=True,
            timeout=30,
        )
        history.append(asyncio.run(schema(app)))
    return history


def test_migrations_from_empty_schema(migration_history):
    assert migration_history == [
        None,
        ["0001"],
        ["0002"],
        ["0003"],
        ["0004"],
        ["0005"],
        ["0006"],
        ["0005"],
        ["0004"],
        ["0003"],
        ["0002"],
        ["0001"],
        [],
        ["0006"],
    ]


def test_migration_refuses_drop_even_if_only_a_call_intent_exists(app, migration_history):
    assert migration_history[-1] == ["0006"]
    isolated, env = migration_trial(app)

    async def seed():
        async with open_database(isolated) as sessions, sessions.begin() as session:
            await session.execute(
                text(
                    "INSERT INTO evidence_calls (research,run,call_id,stage,payload) "
                    "VALUES (1,1,1,'intent','synthetic')"
                )
            )

    asyncio.run(seed())
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0001"],
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode and b"refusing to drop nonempty evidence tables" in result.stderr
    assert asyncio.run(schema(isolated)) == ["0002"]
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        check=True,
        timeout=30,
    )

    async def preserve_evidence_and_seed_research():
        async with open_database(isolated) as sessions, sessions.begin() as session:
            assert await session.scalar(text("SELECT COUNT(*) FROM evidence_calls")) == 1
            await session.execute(
                text(
                    "INSERT INTO research_calls (research,run,stage,payload) "
                    "VALUES (1,1,'reserve','synthetic')"
                )
            )

    asyncio.run(preserve_evidence_and_seed_research())
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0002"],
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode and b"refusing to drop nonempty research tables" in result.stderr
    assert asyncio.run(schema(isolated)) == ["0003"]
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        check=True,
        timeout=30,
    )

    async def seed_memory():
        async with open_database(isolated) as sessions, sessions.begin() as tx:
            assert await tx.scalar(text("SELECT COUNT(*) FROM research_calls")) == 1
            await tx.execute(
                text(
                    "INSERT INTO memory_calls (scope,slot,operation,stage,digest,payload) "
                    "VALUES ('s','k','op','intent','d','synthetic')"
                )
            )

    asyncio.run(seed_memory())
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0003"],
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode and b"refusing to drop nonempty memory tables" in result.stderr
    assert asyncio.run(schema(isolated)) == ["0004"]

    # Upgrade a previous head that already contains rows from all three owners.
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        check=True,
        timeout=30,
    )

    async def preserve_and_checkpoint():
        async with open_database(isolated) as sessions:
            async with sessions.begin() as tx:
                for table in ("evidence_calls", "research_calls", "memory_calls"):
                    assert list(await tx.scalars(text(f"SELECT payload FROM {table}"))) == [
                        "synthetic"
                    ]
            await SQLRunStore(sessions).create(
                "a" * 64,
                1,
                lambda now: dict(scope="a" * 64, run_id=1, active=False, unsettled=True),
            )

    asyncio.run(preserve_and_checkpoint())
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0004"],
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode and b"refusing to drop nonempty runtime table" in result.stderr
    assert asyncio.run(schema(isolated)) == ["0005"]

    async def verify_retained():
        async with open_database(isolated) as sessions:
            assert await SQLRunStore(sessions).discover("a" * 64, unsettled=True) == (1,)

    asyncio.run(verify_retained())
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        check=True,
        timeout=30,
    )
    # Upgrade from a populated 0005 with an outstanding liability. Even a
    # closed session is retained information and must prevent rollback.
    assert asyncio.run(schema(isolated)) == ["0006"]
    asyncio.run(verify_retained())

    async def preserve_and_close():
        async with open_database(isolated) as sessions:
            async with sessions.begin() as tx:
                for table in ("evidence_calls", "research_calls", "memory_calls"):
                    assert list(await tx.scalars(text(f"SELECT payload FROM {table}"))) == [
                        "synthetic"
                    ]
            await SQLSessionStore(sessions).create(
                "a" * 64,
                1,
                lambda now: dict(scope="a" * 64, session_id=1, active=False, closed=True),
            )

    asyncio.run(preserve_and_close())
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0005"],
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode and b"refusing to drop nonempty session table" in result.stderr
    assert asyncio.run(schema(isolated)) == ["0006"]

    async def verify_closed():
        async with open_database(isolated) as sessions:
            state, _ = await SQLSessionStore(sessions).read("a" * 64, 1)
            assert state["closed"] and not state["active"]

    asyncio.run(verify_closed())


@pytest.mark.asyncio
async def test_invalid_login_is_rejected(app):
    bad_login = app.model_copy(update={"password": SecretStr("invalid")})
    with pytest.raises(exc.DBAPIError) as error:
        async with open_database(bad_login) as sessions, sessions.begin() as session:
            await session.connection()
    assert error.value.orig.args[0] == 1045


@pytest.mark.asyncio
async def test_app_cannot_migrate(app, migration_history):
    assert migration_history[-1] == ["0006"]
    async with open_database(app) as sessions:
        async with sessions.begin() as session:
            assert (await session.scalars(text("SHOW TABLES"))).all() == BUSINESS
        for sql in (
            "CREATE TABLE forbidden (id INT)",
            "INSERT INTO alembic_version (version_num) VALUES ('0003')",
            "UPDATE alembic_version SET version_num='0003'",
            "DELETE FROM alembic_version",
            "ALTER TABLE alembic_version ADD COLUMN forbidden INT",
            "DROP TABLE alembic_version",
            *(f"DELETE FROM {name}" for name in BUSINESS),
            *(f"UPDATE {name} SET payload='forbidden'" for name in APPEND_ONLY),
            *(f"ALTER TABLE {name} ADD COLUMN forbidden INT" for name in BUSINESS),
        ):
            with pytest.raises(exc.DBAPIError) as error:
                async with sessions.begin() as session:
                    await session.execute(text(sql))
            assert error.value.orig.args[0] == 1142
        for name, key in (
            ("runtime_runs", "scope"),
            ("runtime_runs", "run_id"),
            ("interaction_sessions", "scope"),
            ("interaction_sessions", "session_id"),
        ):
            with pytest.raises(exc.DBAPIError) as error:
                async with sessions.begin() as session:
                    await session.execute(text(f"UPDATE {name} SET {key}={key}"))
            assert error.value.orig.args[0] == 1143


@pytest.mark.asyncio
async def test_commit_and_rollback(app):
    async with open_database(app, pool_size=1) as sessions:
        async with sessions.begin() as session:
            await session.execute(text("INSERT INTO scratch.probe VALUES (1)"))
        with pytest.raises(exc.IntegrityError) as error:
            async with sessions.begin() as session:
                await session.execute(text("INSERT INTO scratch.probe VALUES (2)"))
                await session.execute(text("INSERT INTO scratch.probe VALUES (1)"))
        assert error.value.orig.args[0] == 1062
        async with sessions.begin() as session:
            assert await session.scalar(text("SELECT 1")) == 1

    # Independent connection sees the commit and no partial writes from the failed unit.
    async with open_database(app) as fresh, fresh.begin() as reader:
        assert (
            await reader.scalars(text("SELECT id FROM scratch.probe WHERE id IN (1, 2)"))
        ).all() == [1]


@pytest.mark.asyncio
async def test_concurrent_sessions_and_pool_timeout(app):
    async with open_database(app, pool_size=2, pool_timeout=0.2) as sessions:
        barrier = asyncio.Barrier(2)

        async def worker():
            async with sessions.begin() as session:
                connection = await session.scalar(text("SELECT CONNECTION_ID()"))
                await barrier.wait()
                return connection

        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            first = group.create_task(worker())
            second = group.create_task(worker())
        assert first.result() != second.result()

        async with sessions.begin() as one, sessions.begin() as two:
            await one.connection()
            await two.connection()
            with pytest.raises(exc.TimeoutError):
                async with sessions.begin() as third:
                    await third.connection()
        async with sessions.begin() as recovered:
            assert await recovered.scalar(text("SELECT 1")) == 1


@pytest.mark.asyncio
async def test_cancel_active_query_releases_only_slot(app):
    async with open_database(app, pool_size=1, pool_timeout=1) as sessions:
        # Let the timeout reach begin() so the transaction cannot commit.
        with pytest.raises(TimeoutError):
            async with sessions.begin() as session:
                await session.connection()
                async with asyncio.timeout(0.2):
                    await session.execute(text("SELECT SLEEP(3)"))
        async with sessions.begin() as recovered:
            assert await recovered.scalar(text("SELECT 1")) == 1


@pytest.mark.asyncio
async def test_task_cancellation_rolls_back_and_returns_connection(app):
    async with open_database(app, pool_size=1, pool_timeout=1) as sessions:
        inserted = asyncio.Event()

        async def interrupted():
            async with sessions.begin() as session:
                await session.execute(text("INSERT INTO scratch.probe VALUES (3)"))
                inserted.set()
                await asyncio.Event().wait()

        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            task = group.create_task(interrupted())
            await inserted.wait()
            task.cancel()
        assert task.cancelled()
        async with sessions.begin() as reader:
            assert (
                await reader.scalar(text("SELECT COUNT(*) FROM scratch.probe WHERE id=3")) == 0
            )


@pytest.mark.asyncio
async def test_dispose_releases_server_connection_on_exception(app):
    # A MySQL named lock survives COMMIT and is released when the connection closes.
    acquire = text("SELECT GET_LOCK('ax_dispose', 2)")
    with pytest.raises(RuntimeError, match="shutdown"):
        async with open_database(app) as sessions:
            async with sessions.begin() as session:
                assert await session.scalar(acquire) == 1
            raise RuntimeError("shutdown")
    async with open_database(app) as fresh, fresh.begin() as session:
        assert await session.scalar(acquire) == 1


@pytest.mark.asyncio
async def test_evidence_demo_reload_and_retry_on_separate_connections(app):
    async with open_database(app) as sessions, Observability() as obs:
        original = await run_demo(Journal(sessions), fake(), obs)
        assert len(original.entries) == 8
        assert sum(len(b.assessments) for b in original.batches) == 20
    async with open_database(app) as sessions, Observability() as obs:
        book, reader = Journal(sessions), example_reader()
        scope = Scope(reader, 7, "research", original.batches[-1].receipt.request.as_of)
        assert (await book.history(scope)).batches == original.batches
        retry = await EvidenceService(reader, book, fake(), obs).register(first_review())
        assert retry == original.batches[0]
        async with sessions.begin() as tx:
            assert (
                await tx.scalar(
                    text("SELECT COUNT(*) FROM evidence_calls WHERE research=7 AND call_id>0")
                )
            ) == 8


def local_fact_case(study):
    source = example_reader()
    source.research = study
    req = first_review().model_copy(
        update={
            "research": study,
            "incoming": ("inventory",),
            "hypotheses": (),
        }
    )
    return source, req, Scope(source, study, "research", req.as_of)


@pytest.mark.asyncio
async def test_mysql_concurrent_same_key_no_duplicates(app):
    reader, req, scope = local_fact_case(12)
    async with open_database(app) as sessions, Observability() as obs:
        service = EvidenceService(reader, Journal(sessions), fake(), obs)
        async with asyncio.timeout(10):
            results = await asyncio.gather(
                *[service.register(req) for _ in range(4)], return_exceptions=True
            )
        good = [r for r in results if not isinstance(r, Exception)]
        assert good and all(r == good[0] or isinstance(r, Conflict) for r in results)
        assert (await service.journal.history(scope)).batches == (good[0],)
        assert await service.register(req) == good[0]
        with pytest.raises(Conflict):
            await service.register(req.model_copy(update={"topic": "different"}))


@pytest.mark.asyncio
async def test_business_transaction_rollback_and_unknown_commit_reconciliation(app):
    reader, req, scope = local_fact_case(13)

    class Fault(Journal):
        fail = True

        async def _save(self, batch, authorize):
            def before_commit():
                authorize()
                if self.fail:
                    raise RuntimeError("rollback")

            await super()._save(batch, before_commit)
            raise TimeoutError("lost commit reply")

    async with open_database(app) as sessions, Observability() as obs:
        book = Fault(sessions)
        service = EvidenceService(reader, book, fake(), obs)
        with pytest.raises(RuntimeError, match="rollback"):
            await service.register(req)
        assert not (await book.history(scope)).batches
        async with sessions.begin() as tx:
            for table in EVIDENCE + RESEARCH:
                assert (
                    await tx.scalar(text(f"SELECT COUNT(*) FROM {table} WHERE research=13"))
                ) == 0
        book.fail = False
        with pytest.raises(TimeoutError):
            await service.register(req)
    async with open_database(app) as fresh, Observability() as obs:
        recovered = await EvidenceService(reader, Journal(fresh), fake(), obs).register(req)
        assert recovered.receipt.revision == 1
        assert (await Journal(fresh).history(scope)).batches == (recovered,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("study", "order"),
    [(21, "model_first"), (22, "fact_first"), (23, "both_model"), (24, "same_request")],
)
async def test_mysql_unique_claim_survives_reopen(app, compete, study, order):
    async with open_database(app) as sessions:
        scope, batch = await compete(Journal(sessions), study, order)
    async with open_database(app) as sessions:
        assert (await Journal(sessions).history(scope)).batches == (batch,)


@pytest.mark.asyncio
async def test_invalid_model_identity_keeps_only_verified_usage_and_previous_history(app):
    class BadIdentity(FakeModel):
        async def generate(self, request):
            return Reply(encode(scripted(request)), 101, 37, 12)

    reader, initial, then = local_fact_case(31)
    invalid = initial.model_copy(update={"incoming": ("orders",), "run": 2, "as_of": SECOND})
    async with open_database(app) as sessions, Observability() as obs:
        service = EvidenceService(reader, Journal(sessions), BadIdentity(scripted), obs)
        first = await service.register(initial)
        with pytest.raises(ModelError, match="response"):
            await service.register(invalid)
    async with open_database(app) as fresh, Observability() as obs:
        book = Journal(fresh)
        for scope in (then, Scope(reader, 31, "research", SECOND)):
            assert (await book.history(scope)).batches == (first,)
        service = EvidenceService(reader, book, BadIdentity(scripted), obs)
        with pytest.raises(Conflict):
            await service.register(invalid)
        async with fresh.begin() as tx:
            (payload,) = (
                await tx.scalars(
                    text(
                        "SELECT payload FROM evidence_calls "
                        "WHERE research=31 AND run=2 AND stage='receipt'"
                    )
                )
            ).all()
        cost = Attempt.model_validate_json(payload)
        assert cost.outcome == "response" and cost.response_model is None
        assert (cost.input_tokens, cost.output_tokens) == (37, 12)


@pytest.mark.asyncio
async def test_research_mysql_concurrent_reservations_and_reopen(app, research_race):
    from agentx.research.demo import example_proposal
    from agentx.research.service import Research

    async with open_database(app) as sessions, Observability() as obs:
        inputs = await research_race(sessions, obs)
    async with open_database(app) as sessions, Observability() as obs:
        state, duplicate = await Research(sessions, obs).update(
            inputs, FakeModel(example_proposal)
        )
        assert duplicate and state.version == 1


@pytest.mark.asyncio
async def test_research_mysql_rollback_absence_and_lost_reply(app, research_failure):
    await research_failure(lambda: open_database(app, pool_size=1, pool_timeout=1))


@pytest.mark.asyncio
async def test_research_mysql_second_period_single_connection_pool(app):
    from agentx.research.demo import example_inputs, example_proposal
    from agentx.research.service import Research

    reader = example_reader()
    reader.research = 63
    first, both = example_inputs(reader), example_inputs(reader, second=True)
    sent = []

    class Inspect(FakeModel):
        async def generate(self, request):
            # If the caller held a transaction, the sole pool slot would time out here.
            async with sessions.begin() as tx:
                assert await tx.scalar(text("SELECT 1")) == 1
            sent.append(request)
            return await super().generate(request)

    provider = Inspect(example_proposal)
    async with Observability() as obs:
        async with open_database(app, pool_size=1, pool_timeout=1) as sessions:
            await EvidenceService(reader, Journal(sessions), fake(), obs).register(
                first.reviews[0]
            )
            v1, _ = await Research(sessions, obs).update(first, provider)
        async with open_database(app, pool_size=1, pool_timeout=1) as sessions:
            await EvidenceService(reader, Journal(sessions), fake(), obs).register(
                both.reviews[1]
            )
            v2, _ = await Research(sessions, obs).update(both, provider)
            assert v2.previous_digest == v1.digest
        async with open_database(app) as sessions:
            service = Research(sessions, obs)
            assert await service.update(both, provider) == (v2, True)
            assert len(sent) == 2
            assert (await service.read(first))[1] == (v1,)
            assert (await service.read(both))[1] == (v1, v2)
            async with sessions.begin() as tx:
                for table, expected in [
                    ("research_versions", 2),
                    ("research_calls", 8),
                    ("evidence_entries", 8),
                    ("evidence_assessments", 20),
                ]:
                    assert (
                        await tx.scalar(text(f"SELECT COUNT(*) FROM {table} WHERE research=63"))
                        == expected
                    )


@pytest.mark.asyncio
async def test_memory_unique_intent_and_competing_review(app):
    from memory_checks import race

    async with open_database(app) as sessions:
        await race(sessions)


@pytest.mark.asyncio
async def test_memory_rollback_reconcile_and_lost_commit(app):
    from memory_checks import recover

    await recover(lambda: open_database(app, pool_size=1, pool_timeout=1))


@pytest.mark.asyncio
async def test_memory_versioned_references_single_pool_slot(app):
    from memory_checks import authority

    async with open_database(app, pool_size=1, pool_timeout=1) as sessions:
        await authority(sessions)


@pytest.mark.asyncio
async def test_memory_separate_retention_account_erases_one_slot(app):
    from memory_checks import purge

    retention = app.model_copy(
        update={
            "username": "ax_retention",
            "password": SecretStr(os.environ["AGENTX_TEST_RETENTION_KEY"]),
        }
    )
    async with open_database(app) as sessions, open_database(retention) as privileged:
        async with privileged.begin() as tx:
            assert list(await tx.scalars(text("SHOW TABLES"))) == [
                "memory_calls",
                "memory_events",
            ]
        await purge(sessions, privileged)


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["pending", "accepted"])
async def test_memory_uses_current_evidence_before_dispatch_and_receipt(app, when):
    from memory_checks import withdrawal_window

    async with open_database(app, pool_size=1, pool_timeout=1) as sessions:
        await withdrawal_window(sessions, when=when)


def _initial(scope, run_id):
    return lambda now: dict(
        scope=scope,
        run_id=run_id,
        active=True,
        unsettled=False,
        created=now,
        balance=1,
        finding="仅为合成数据 🧭",
    )


@pytest.mark.asyncio
async def test_runtime_scoped_keys_and_reconciliation_pages_survive_reopen(app):
    a, b = "a" * 64, "b" * 64
    async with open_database(app, pool_size=1) as sessions:
        store = SQLRunStore(sessions)
        for run_id in (3, 1, 2):
            await store.create(a, run_id, _initial(a, run_id))
        with pytest.raises(RunExists) as duplicate:
            await store.create(a, 2, _initial(a, 2))
        assert duplicate.value.__context__ is None
        with pytest.raises(KeyError):
            await store.read(b, 2)
        with pytest.raises(KeyError):
            await store.change(b, 2, lambda *_: pytest.fail("cross-scope edit"))
        await store.create(b, 2, _initial(b, 2))
        # Exercise utf8mb4 above the byte limit of an ordinary TEXT column.
        await store.change(
            a, 2, lambda doc, now: doc.update(active=False, unsettled=True, detail="🧭" * 18000)
        )

    async with open_database(app) as sessions:
        store = SQLRunStore(sessions)
        assert await store.discover(a, limit=1) == (1,)
        assert await store.discover(a, after=1) == (3,)
        assert await store.discover(a, after=3) == ()
        assert await store.discover(a, unsettled=True) == (2,)
        assert await store.discover(b) == (2,)
        assert await store.discover(b, unsettled=True) == ()
        row, now = await store.read(a, 2)
        assert type(now) is int and now >= row["created"] > 1_600_000_000_000_000
        assert row["finding"] == "仅为合成数据 🧭" and row["detail"] == "🧭" * 18000
        assert not row["active"] and row["unsettled"]


@pytest.mark.asyncio
async def test_runtime_atomic_change_across_connections(app):
    key = ("c" * 64, 1)
    async with open_database(app, pool_size=4) as sessions:
        store = SQLRunStore(sessions)
        await store.create(*key, _initial(*key))
        barrier = asyncio.Barrier(4)

        def reserve(row, now):
            if row["balance"]:
                row.update(balance=0, unsettled=True)
                return True
            return False

        async def worker():
            await barrier.wait()
            return await SQLRunStore(sessions).change(*key, reserve)

        async with asyncio.timeout(10):
            results = await asyncio.gather(*(worker() for _ in range(4)))
        assert sorted(results) == [False, False, False, True]
        doc, _ = await store.read(*key)
        assert doc["balance"] == 0 and doc["unsettled"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_runtime_clock_and_cancellation_during_lock_wait(app, cancel):
    key = ("d" * 64, 2 if cancel else 1)
    async with open_database(app, pool_size=2) as sessions, asyncio.timeout(10):
        store = SQLRunStore(sessions)
        await store.create(*key, _initial(*key))
        issued = asyncio.Event()

        def before_execute(conn, cursor, statement, params, context, executemany):
            if "FOR UPDATE" in statement:
                issued.set()

        def edit(doc, now):
            doc.update(balance=0)
            return now

        async with asyncio.TaskGroup() as group:
            async with sessions.begin() as tx:
                await tx.execute(
                    text("SELECT 1 FROM runtime_runs WHERE scope=:s AND run_id=:i FOR UPDATE"),
                    {"s": key[0], "i": key[1]},
                )
                engine = sessions.kw["bind"].sync_engine
                event.listen(engine, "before_cursor_execute", before_execute)
                try:
                    contender = group.create_task(store.change(*key, edit))
                    await issued.wait()
                    held_at = await tx.scalar(
                        text("SELECT TIMESTAMPDIFF(MICROSECOND,'1970-01-01',UTC_TIMESTAMP(6))")
                    )
                    assert not contender.done()
                    if cancel:
                        contender.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await contender
                finally:
                    event.remove(engine, "before_cursor_execute", before_execute)
        if not cancel:
            assert contender.result() >= held_at
        current, _ = await store.read(*key)
        assert current["balance"] == (1 if cancel else 0)


@pytest.mark.asyncio
async def test_runtime_rollback_and_inconsistent_projection(app):
    key = ("e" * 64, 1)
    async with open_database(app, pool_size=1) as sessions:
        store = SQLRunStore(sessions)
        await store.create(*key, _initial(*key))
        stop = PermissionError("revoked")

        def rejected(row, now):
            row.update(balance=0, active=False)
            raise stop

        with pytest.raises(PermissionError) as failure:
            await store.change(*key, rejected)
        assert failure.value is stop
        with pytest.raises(InvalidCheckpoint):
            await store.change(*key, lambda doc, now: doc.update(run_id=2))
        original, _ = await store.read(*key)
        assert original["balance"] == 1 and original["active"]
        async with sessions.begin() as tx:
            await tx.execute(
                text("UPDATE runtime_runs SET active=0 WHERE scope=:s AND run_id=1"),
                {"s": key[0]},
            )
        with pytest.raises(InvalidCheckpoint):
            await store.read(*key)
        with pytest.raises(InvalidCheckpoint):
            await store.change(*key, lambda *_: pytest.fail("edit must not repair corruption"))
        with pytest.raises(RunExists):
            await store.create(*key, _initial(*key))


@pytest.mark.asyncio
async def test_runtime_driver_failure_is_not_a_missing_run(app):
    retention = app.model_copy(
        update={
            "username": "ax_retention",
            "password": SecretStr(os.environ["AGENTX_TEST_RETENTION_KEY"]),
        }
    )
    async with open_database(retention) as sessions:
        with pytest.raises(StoreError) as failure:
            await SQLRunStore(sessions).read("a" * 64, 1)
        assert failure.value.__context__ is None
        assert failure.value.__cause__ is None


def _queue(scope, sid):
    return lambda now: dict(
        scope=scope,
        session_id=sid,
        active=True,
        created=now,
        phase="queued",
        messages=["合成问题 🧭"],
    )


def _start(row, now):
    if row["phase"] != "queued":
        raise RunExists("head changed")
    row.update(phase="running", started=now)


@pytest.mark.asyncio
async def test_session_partitions_indexes_and_corruption(app):
    a, b = "a1" * 32, "b1" * 32
    async with open_database(app, pool_size=1) as sessions:
        store = SQLSessionStore(sessions)
        for sid in (3, 1, 2):
            await store.create(a, sid, _queue(a, sid))
        with pytest.raises(RunExists) as duplicate:
            await store.create(a, 1, _queue(a, 1))
        assert duplicate.value.__context__ is None
        with pytest.raises(KeyError):
            await store.read(b, 1)
        with pytest.raises(KeyError):
            await store.change(b, 1, lambda *_: pytest.fail("unrelated edit"))
        with pytest.raises(KeyError):
            await store.for_start(b, 1, _start).create(b, 1, _initial(b, 1))
        with pytest.raises(KeyError):
            await store.runs.read(b, 1)
        await store.create(b, 1, _queue(b, 1))
        await store.change(a, 1, lambda s, n: s.update(active=False, title="🧭" * 18000))
        with pytest.raises(InvalidCheckpoint):
            await store.change(b, 1, lambda s, n: s.update(session_id=2))

    async with open_database(app, pool_size=1) as sessions:
        store = SQLSessionStore(sessions)
        assert await store.discover(a, limit=1) == (2,)
        assert await store.discover(a, after=2) == (3,)
        assert await store.discover(a, after=3) == ()
        assert await store.discover(b) == (1,)
        doc, now = await store.read(a, 1)
        assert not doc["active"] and doc["title"] == "🧭" * 18000
        assert type(now) is int and now >= doc["created"] > 1_600_000_000_000_000
        other, _ = await store.read(b, 1)
        assert other["active"] and "title" not in other
        async with sessions.begin() as tx:
            await tx.execute(
                text("UPDATE interaction_sessions SET active=0 WHERE scope=:s"),
                {"s": b},
            )
        with pytest.raises(InvalidCheckpoint):
            await store.read(b, 1)
        with pytest.raises(InvalidCheckpoint):
            await store.for_start(b, 1, _start).create(b, 1, _initial(b, 1))


@pytest.mark.asyncio
async def test_session_start_rolls_back_both_rows_on_rejection_or_run_collision(app):
    key, run = ("c1" * 32, 1), ("d1" * 32, 1)
    async with open_database(app, pool_size=1) as sessions:
        store = SQLSessionStore(sessions)
        await store.create(*key, _queue(*key))
        before, _ = await store.read(*key)

        def revoked(now):
            raise PermissionError("generation changed")

        with pytest.raises(PermissionError):
            await store.for_start(*key, _start).create(*run, revoked)
        with pytest.raises(InvalidCheckpoint):
            await store.for_start(*key, _start).create(*run, _initial(run[0], 2))
        with pytest.raises(KeyError):
            await store.runs.read(*run)
        assert (await store.read(*key))[0] == before
        await store.runs.create(*run, _initial(*run))
        checkpoint, _ = await store.runs.read(*run)
        with pytest.raises(RunExists) as duplicate:
            await store.for_start(*key, _start).create(*run, _initial(*run))
        assert duplicate.value.__context__ is None
        assert (await store.read(*key))[0] == before
        assert (await store.runs.read(*run))[0] == checkpoint


@pytest.mark.asyncio
@pytest.mark.parametrize("with_cancel", [False, True])
async def test_one_queue_head_only_one_start_or_cancel(app, with_cancel):
    sid = 2 if with_cancel else 1
    key, run = ("e1" * 32, sid), ("f1" * 32, sid)
    async with open_database(app, pool_size=3) as sessions, asyncio.timeout(10):
        store = SQLSessionStore(sessions)
        await store.create(*key, _queue(*key))
        barrier = asyncio.Barrier(3 if with_cancel else 2)

        async def start():
            await barrier.wait()
            try:
                await (
                    SQLSessionStore(sessions)
                    .for_start(*key, _start)
                    .create(*run, _initial(*run))
                )
            except RunExists:
                return False
            return True

        def cancel(row, now):
            if row["phase"] == "queued":
                row.update(phase="cancelled", active=False)
                return True
            return False

        async def contender():
            await barrier.wait()
            return await SQLSessionStore(sessions).change(*key, cancel)

        racers = [start(), start()]
        if with_cancel:
            racers.append(contender())
        results = await asyncio.gather(*racers)
        assert sum(results) == 1
        current, _ = await store.read(*key)
        if any(results[:2]):
            first, _ = await store.runs.read(*run)
            assert current["phase"] == "running" and current["started"] == first["created"]
        else:
            assert with_cancel and current["phase"] == "cancelled"
            with pytest.raises(KeyError):
                await store.runs.read(*run)


@pytest.mark.asyncio
@pytest.mark.parametrize("rollback", [False, True])
async def test_session_lost_start_ack_checks_same_session_and_run(app, rollback):
    sid = 2 if rollback else 1
    key, run = ("a2" * 32, sid), ("b2" * 32, sid)
    async with open_database(app, pool_size=1) as sessions:
        store = SQLSessionStore(sessions)
        await store.create(*key, _queue(*key))
        dialect = sessions.kw["bind"].sync_engine.dialect
        commit = dialect.do_commit
        attempts = []

        def hide_receipt(connection):
            attempts.append(1)
            (dialect.do_rollback if rollback else commit)(connection)
            raise ConnectionResetError("synthetic loss of confirmation")

        dialect.do_commit = hide_receipt
        try:
            with pytest.raises(StoreError) as failure:
                await store.for_start(*key, _start).create(*run, _initial(*run))
            assert failure.value.__context__ is None and attempts == [1]
        finally:
            dialect.do_commit = commit

    async with open_database(app, pool_size=1) as fresh:
        store = SQLSessionStore(fresh)
        current, _ = await store.read(*key)
        if rollback:
            assert current["phase"] == "queued"
            with pytest.raises(KeyError):
                await store.runs.read(*run)
        else:
            assert current["phase"] == "running"
            assert (await store.runs.read(*run))[0]["created"] == current["started"]


@pytest.mark.asyncio
@pytest.mark.parametrize("abandon", ["cancel", "revoke", "allow"])
async def test_session_start_checks_after_lock_wait_and_returns_connection(app, abandon):
    sid = {"cancel": 1, "revoke": 2, "allow": 3}[abandon]
    key, run = ("c2" * 32, sid), ("d2" * 32, sid)
    async with open_database(app, pool_size=2, pool_timeout=1) as sessions, asyncio.timeout(10):
        store = SQLSessionStore(sessions)
        await store.create(*key, _queue(*key))
        issued = asyncio.Event()
        allowed = True

        def capture(conn, cursor, statement, params, context, executemany):
            if "FOR UPDATE" in statement and "interaction_sessions" in statement:
                issued.set()

        def authorize(row, now):
            if not allowed:
                raise PermissionError("withdrawn during wait")
            _start(row, now)

        async def contender():
            try:
                await store.for_start(*key, authorize).create(*run, _initial(*run))
            except PermissionError:
                return "revoke"
            return "allow"

        engine = sessions.kw["bind"].sync_engine
        async with asyncio.TaskGroup() as group:
            async with sessions.begin() as tx:
                await tx.execute(
                    text(
                        "SELECT 1 FROM interaction_sessions WHERE scope=:s AND "
                        "session_id=:i FOR UPDATE"
                    ),
                    {"s": key[0], "i": sid},
                )
                event.listen(engine, "before_cursor_execute", capture)
                try:
                    task = group.create_task(contender())
                    await issued.wait()
                    held_at = await tx.scalar(
                        text("SELECT TIMESTAMPDIFF(MICROSECOND,'1970-01-01',UTC_TIMESTAMP(6))")
                    )
                    assert not task.done()
                    if abandon == "cancel":
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await task
                    elif abandon == "revoke":
                        allowed = False
                finally:
                    event.remove(engine, "before_cursor_execute", capture)
        if abandon != "cancel":
            assert task.result() == abandon
        doc, _ = await store.read(*key)
        if abandon == "allow":
            run_data, _ = await store.runs.read(*run)
            assert run_data["created"] == doc["started"] >= held_at
        else:
            assert doc["phase"] == "queued"
            with pytest.raises(KeyError):
                await store.runs.read(*run)
        assert engine.pool.checkedout() == 0
