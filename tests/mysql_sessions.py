"""Run only from the isolated scripts/test_mysql.py harness."""

import json
import os
import runpy
from pathlib import Path

import pytest

from agentx.llm import decode, encode
from agentx.persistence import DatabaseSettings, open_database


@pytest.mark.asyncio
async def test_multi_user_controls_concurrent_cancellation_and_history():
    demo = runpy.run_path(str(Path(__file__).parents[1] / "scripts/session_lab/checks.py"))
    app = DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ["AGENTX_TEST_PORT"]),
        database="agentx",
        username="ax_app",
        password=os.environ["AGENTX_TEST_APP_KEY"],
    )
    async with open_database(app, pool_size=2) as sessions:
        report = json.loads(json.dumps(await demo["experiment"](sessions), allow_nan=False))
    d, e, f, h = (report[k] for k in "DEFH")
    assert len(d["denied"]) == 7
    assert "AZURE" not in encode(d["inputs"][str(d["own"])])
    assert "ORCHID" not in encode(d["inputs"][str(d["stranger"])])
    assert e["resumed"]["humans"][0]["status"] == "consumed"
    assert e["resumed"]["run_id"] == e["parked"]["run_id"] == e["hits"][0]
    assert e["resources"]["runs"]["active"] == 0
    assert f["interim"]["budget"]["held_tokens"] > 0
    assert [v["budget"]["cost_micros"] for v in f["done"]] == [280, 280]
    assert h["history"][1]["run_id"] == h["retried_id"]
    rid = str(h["history"][-1]["run_id"])
    ctx = decode(d["inputs"][rid][0]["goal"].splitlines()[-1])
    assert ctx["subject"] == "蓝鲸"
    assert [row["question"] for row in ctx["prior_questions"]] == [
        h["question"] for h in h["history"][:2]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["cancel", "drive"])
async def test_waiting_for_runtime_lock_cannot_outlive_authorization(control):
    import asyncio

    from sqlalchemy import event, text
    from test_sessions import ASK, Script, host

    from agentx.session_sql import SQLSessionStore

    app = DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ["AGENTX_TEST_PORT"]),
        database="agentx",
        username="ax_app",
        password=os.environ["AGENTX_TEST_APP_KEY"],
    )
    async with open_database(app, pool_size=2) as sql, asyncio.timeout(12):
        db, script = SQLSessionStore(sql), Script(ASK)
        api = host(db, script, user=control)
        sid = (await api.create()).id
        rid = (await api.submit(sid, "request", key="1", sequence=1)).id
        await api.drive(sid)
        gate = asyncio.Event()
        engine = sql.kw["bind"].sync_engine

        def capture(conn, cursor, statement, *_):
            if "FOR UPDATE" in statement and "runtime_runs" in statement:
                gate.set()

        stmt = text("SELECT payload FROM runtime_runs WHERE run_id=:r FOR UPDATE")
        async with sql.begin() as lock:
            before = await lock.scalar(stmt, {"r": rid})
            assert json.loads(before)["status"] == "waiting_human"
            event.listen(engine, "before_cursor_execute", capture)
            try:
                task = asyncio.create_task(
                    api.cancel(sid, rid) if control == "cancel" else api.drive(sid)
                )
                await gate.wait()
                assert not task.done()
                script.access = "different"
            finally:
                event.remove(engine, "before_cursor_execute", capture)
        with pytest.raises(PermissionError):
            await task
        async with sql.begin() as check:
            assert await check.scalar(stmt, {"r": rid}) == before
        assert not await api.list_sessions()
        script.access = "v1"
        assert await api.cancel(sid, rid)
        await api.close(sid)
        assert await api.list_sessions() == (sid,)
        assert not await api.list_active()
        assert engine.pool.checkedout() == 0
