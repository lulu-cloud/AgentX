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
