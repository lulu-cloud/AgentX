"""Only for the provisioned synthetic schema of scripts/test_mysql.py."""

import json
import os
import runpy
from pathlib import Path

import pytest

from agentx.persistence import DatabaseSettings, open_database


@pytest.mark.asyncio
async def test_shared_v4_conflict_and_new_version(capsys):
    demo = runpy.run_path(str(Path(__file__).parents[1] / "scripts/session_lab/conflict.py"))
    app = DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ["AGENTX_TEST_PORT"]),
        database="agentx",
        username="ax_app",
        password=os.environ["AGENTX_TEST_APP_KEY"],
    )
    async with open_database(app, pool_size=2) as sessions:
        raw = await demo["experiment"](sessions)
        with pytest.raises(ValueError, match="new synthetic study"):
            await demo["experiment"](sessions)

    # Check the exact JSON a reader will see, including the actual application receipts.
    report = json.loads(json.dumps(raw, allow_nan=False))
    events = report["timeline"]
    assert {report["winner"], report["loser"]} == {"A", "B"}
    enters = [i for i, e in enumerate(events) if e["stage"] == "insert"]
    ready = [i for i, e in enumerate(events) if e["stage"] == "ready"]
    assert len(ready) == len(enters) == 2 and max(ready) < min(enters)
    assert {events[i]["base"] for i in ready} == {report["v4_before"]}
    assert {events[i]["job"] for i in enters} == {"A", "B"}
    assert all(events[i]["connection_id"] > 0 for i in enters)
    assert len({events[i]["connection_id"] for i in enters}) == 2
    stages = [e["stage"] for e in events]
    assert [e["us"] for e in events] == sorted(e["us"] for e in events)
    assert {e["job"] for e in events if e["stage"] == "ready"} == {"A", "B"}
    for label in (
        "cancelled",
        "committed",
        "key_conflict",
        "version_conflict",
        "stale_version",
        "rejected_overwrite",
        "invalid_rebase",
        "duplicate",
        "revalidated",
        "commit_unknown",
        "commit_confirmed",
    ):
        assert stages.count(label) == 1
    assert stages.index("key_conflict") < stages.index("version_conflict")
    assert stages.index("committed") < stages.index("version_conflict")
    assert stages.index("commit_unknown") < stages.index("commit_confirmed")
    first_reads = {e["job"]: e["key"] for e in events if e["stage"] == "read"}
    assert first_reads[report["loser"]] == report["stale_request"]
    for label, who in (("committed", "winner"), ("version_conflict", "loser")):
        entry = events[stages.index(label)]
        assert entry["job"] == report[who] and entry["digest"] == report["v5_committed"]

    rows = report["research_versions"]
    assert [row["version"] for row in rows] == list(range(1, 7))
    assert rows[3]["digest"] == report["v4_before"]
    assert rows[4]["digest"] == report["v5_committed"]
    assert rows[5]["digest"] == report["v6_reconciled"]
    assert rows[4]["run"] == report["shared_review"] != rows[5]["run"]
    calls = {(r["run"], r["stage"]): r["payload"] for r in report["research_calls"]}
    assert len(calls) == 12 and report["stale_request"] not in calls.values()
    assert calls[rows[4]["run"], "reserve"] == first_reads[report["winner"]]
    assert calls[rows[5]["run"], "reserve"] == events[stages.index("revalidated")]["key"]
    for i, row in enumerate(rows):
        item = json.loads(row["payload"])
        assert item["previous_digest"] == (rows[i - 1]["digest"] if i else None)
        assert calls[row["run"], "reserve"] == item["request_digest"]
        assert json.loads(calls[row["run"], "ready"])["reason"] == item["reason"]
    demo["print_report"](report)
    text = capsys.readouterr().out
    assert "重读后确认版本冲突" in text and "v6" in text and "research_calls" in text
