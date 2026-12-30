"""Integration test for real process death and application-level restart."""

import json
import os
import signal
import subprocess
import sys
from collections import Counter
from pathlib import Path


def test_five_sessions_after_sigkill(tmp_path):
    script = Path(__file__).parents[1] / "scripts/session_lab/restart.py"
    destination = tmp_path / "restart.json"
    command = [sys.executable, "-IB", str(script), "--output", str(destination)]
    env = {k: os.environ[k] for k in ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")}
    subprocess.run(command, env=env, check=True, timeout=100)
    archive = destination.read_bytes()
    report = json.loads(archive)
    assert report["verified"] and report["simulated"]
    assert [h["exit"] for h in report["hosts"]] == [-signal.SIGKILL, 0]
    assert report["resources_before"]["runs"]["active"] == 3
    for gate in ("runs", "tasks", "models", "tools"):
        assert report["resources_after"][gate]["active"] == 0

    before = {name: row["status"] for name, row in report["before"].items()}
    assert {name: s["checkpoint"] for name, s in before.items()} == {
        "running": "task.started",
        "approval": "run.parked",
        "received": "tool.received",
        "unknown": "model.sent",
        "completed": "run.completed",
    }
    assert before["approval"]["status"] == "waiting_human"
    assert before["unknown"]["unsettled"] and not before["unknown"]["calls"][0]["metered"]
    assert before["received"]["calls"][-1]["stage"] == "received"
    assert report["discovered"] == [1101, 1102, 1103, 1104]
    assert len({s["run_id"] for s in before.values()}) == 5
    assert (
        report["approval"]["wrong_session_rejected"]
        and report["approval"]["duplicate_rejected"]
    )
    assert report["approval"]["run_id"] == before["approval"]["run_id"]
    assert report["approval"]["wrong_run_rejected"]
    assert report["approval"]["request_id"] == before["approval"]["humans"][0]["request_id"]

    # The parent saw the actual HTTP calls, including the one whose response was held.
    events = report["service"]

    def executions(rows):
        return Counter(
            (report["subjects"][str(e["ticket"]["run_id"])], e["ticket"]["kind"])
            for e in rows
            if e["event"] == "execute"
        )

    cut = report["service_before"]
    assert executions(events[:cut]) == {
        ("approval", "model"): 1,
        ("received", "model"): 1,
        ("received", "tool"): 1,
        ("unknown", "model"): 1,
        ("completed", "model"): 1,
    }
    assert executions(events[cut:]) == {
        ("running", "model"): 1,
        ("received", "model"): 1,
        ("approval", "tool"): 1,
        ("approval", "model"): 1,
    }
    unknown = report["parked"]["unknown"]["status"]
    assert unknown["status"] == "waiting_receipt"
    assert unknown["budget"]["held_micros"] == 22000 and unknown["budget"]["cost_micros"] == 0
    assert [e["found"] for e in events if e["event"] == "lookup"] == [False, True]
    assert sum(report["simulated_micros"].values()) == 7 * 280
    for name, row in report["final"].items():
        final = row["status"]
        assert final["status"] == "completed" and final["run_id"] == before[name]["run_id"]
        assert not final["unsettled"] and not final["budget"]["held_micros"]
        assert final["budget"]["cost_micros"] == report["simulated_micros"][name]
    assert (
        report["final"]["completed"]["run_digest"]
        == report["before"]["completed"]["run_digest"]
    )

    # Archives are append-only. A collision must fail before starting another worker.
    retry = subprocess.run(command, env=env, capture_output=True, timeout=20)
    assert retry.returncode != 0 and destination.read_bytes() == archive
