"""Run two independent shipments across two actual process deaths."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path


def test_critic_and_supplement_receipts_survive_sigkill(tmp_path):
    script = Path(__file__).parents[1] / "scripts/critic_lab/recovery.py"
    path = tmp_path / "result.json"
    subprocess.run(
        [sys.executable, "-IB", str(script), "--output", str(path)],
        env={k: os.environ[k] for k in ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")},
        check=True,
        timeout=120,
    )
    report = json.loads(path.read_bytes())
    assert report["hosts"] == [-signal.SIGKILL, -signal.SIGKILL, 0]
    events = report["events"]
    assert [e["active"] for e in events if "active" in e] == [
        dict(runs=2, models=2, tools=0),
        dict(runs=2, models=0, tools=2),
    ]
    for gate in ("runs", "tasks", "models", "tools"):
        assert events[-1]["resources"][gate]["active"] == 0

    final = [e for e in events if "budget" in e]
    assert {e["sid"]: e["lot"] for e in final} == {1201: "parcel-east", 1202: "parcel-west"}
    assert len({r["target"] for row in final for r in row["reviews"]}) == 4
    for row in final:
        run = [e for e in events if e.get("rid") == row["rid"]]
        assert [e["action"] for e in run if "action" in e] == [
            "runtime_candidate",
            "dispatch",
            "runtime_candidate",
            "runtime_review",
            "runtime_candidate",
            "signed",
            "runtime_candidate",
            "runtime_review",
        ]
        assert [(e["restored"], e["cost"]) for e in run if "restored" in e] == [
            ("model.received", 189),
            ("tool.received", 242),
        ]
        ids = row["calls"]
        assert len(set(ids)) == 8
        first, second = row["reviews"]
        assert first["target"] != second["target"]
        for i, review in enumerate((first, second)):
            assert review["version"] == i + 1
            assert [review["candidate_call"], review["critic_call"]] == ids[
                2 + 4 * i : 4 + 4 * i
            ]
        budget = row["budget"]
        assert (budget["calls"], budget["tools"]) == (6, 2)
        assert (budget["input_tokens"], budget["output_tokens"]) == (98, 42)
        assert not budget["held_tokens"] and not budget["held_micros"]
