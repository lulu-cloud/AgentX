"""Collected only by the isolated integration suite."""

import json
import os
import subprocess
import sys


def test_process_death_matrix(tmp_path):
    report = tmp_path / "experiments.json"
    subprocess.run(
        [sys.executable, "-IB", "scripts/runtime_lab", "--all", "--output", report],
        env={k: os.environ[k] for k in ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")},
        check=True,
        timeout=240,
    )
    experiments = json.loads(report.read_bytes())["experiments"]
    assert all(x["verified"] for x in experiments)
    assert {x["case"] for x in experiments} == {f"F{i:02}" for i in range(1, 16)}
    assert {(x["case"], x["variant"]) for x in experiments if x["variant"] != "main"} == {
        ("F03", "intent"),
        ("F07", "decline"),
        ("F07", "expired"),
        ("F08", "issued"),
        ("F09", "rollback"),
        ("F10", "race"),
        ("F10", "takeover"),
        ("F11", "race"),
    }
