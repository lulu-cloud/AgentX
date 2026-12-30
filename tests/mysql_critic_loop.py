"""Requires the isolated integration harness. Never supplies credentials to the provider."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path


def test_reviewed_dossier_after_process_death_and_contention(tmp_path):
    script = Path(__file__).parents[1] / "scripts/critic_lab/loop.py"
    dest = tmp_path / "research.json"
    cmd = [sys.executable, "-IB", str(script), "--output", str(dest)]
    env = {k: os.environ[k] for k in ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")}
    subprocess.run(cmd, env=env, timeout=145, check=True)
    archive = dest.read_bytes()
    report = json.loads(archive)
    assert report["simulated"] and report["exits"] == [-signal.SIGKILL, 0]

    def rows(event):
        return [r for r in report["events"] if r["event"] == event]

    investigations = {r["sid"]: r for r in rows("investigation")}
    assert set(investigations) == set(range(1201, 1207))
    for sid, r in investigations.items():
        reviews = r["reviews"]
        assert sorted(i["disposition"] for i in reviews if i["level"] == "step") == [
            "NEED_MORE_EVIDENCE",
            "PASS",
            "PASS",
        ]
        [overall] = [i for i in reviews if i["level"] == "global"]
        assert overall["disposition"] == ("REJECT" if sid == 1202 else "PASS")
        assert not any(i["hard"] for i in reviews)
        [first] = [i for i in reviews if i["disposition"] == "NEED_MORE_EVIDENCE"]
        [fixed] = [i for i in reviews if i["task_id"] == first["task_id"] and i["version"] == 2]
        tools = {c["name"]: c for c in r["status"]["calls"] if c["kind"] == "tool"}
        assert set(tools) == {"market", "get_evidence", "search_memory", "read_financials"}
        assert all(c["stage"] == "applied" and not c["error"] for c in tools.values())
        read = tools["read_financials"]["call_id"]
        assert first["critic_call"] < read < fixed["candidate_call"] < overall["candidate_call"]
        assert fixed["draft"] != first["draft"]
        assert not any(k.startswith("A") for k in first["versions"])
        for record in reviews:
            for claim in record["draft"]["claims"]:
                for key in claim["refs"]:
                    assert record["versions"][key] == r["sources"][key]["version"]
        if sid == 1201:
            direct = fixed["draft"]["claims"][1]["refs"][0]
            source = json.loads(r["sources"][direct]["summary"])
            assert source["source"]["quote"] == "毛利率从32%提升至38%。"
            assert source["locator"] == "QL-2025Q2.pdf#page=9&paragraph=1"
    assert [e["sid"] for e in rows("wrong_kind_rejected")] == [1203]
    approvals = {e["sid"]: e for e in rows("approval")}
    assert set(approvals) == set(investigations) - {1202}
    assert not approvals[1203]["approved"]
    executed = rows("execute")
    assert sorted(e["sid"] for e in executed) == [1201, 1204, 1205, 1206]
    for e in executed:
        approved = approvals[e["sid"]]
        assert approved["approved"] and approved["rid"] == e["ticket"]["run_id"]
        assert approved["arguments"]["request"] == e["request"]
        assert approved["arguments"]["investigation"] == investigations[e["sid"]]["rid"]
        assert all(e["ticket"][k] == approved[k] for k in ("operation", "fingerprint"))
    [post] = rows("post_kill")
    [lookup] = rows("lookup")
    assert post["status"]["calls"][-1]["stage"] == "sent"
    assert post["status"]["humans"][0]["status"] == "consumed"
    assert post["digest"] == lookup["digest"] == rows("committed")[0]["digest"]
    assert executed[0]["ticket"] == lookup["ticket"]
    after = {e["sid"]: e["status"] for e in rows("write_result")}
    assert after[1201]["status"] == "completed" and not after[1201]["unsettled"]
    assert len([c for c in after[1201]["calls"] if c["kind"] == "tool"]) == 1

    [read] = rows("readback")
    states = read["states"]
    assert [s["version"] for s in states] == [1, 2, 3, 4]
    assert states[0] == rows("original")[0]["state"]
    assert read["digests"][0] == read["prior_digest"] == rows("original")[0]["digest"]
    assert [s["previous_digest"] for s in states] == [None] + read["digests"][:-1]
    assert [s["hypotheses"][0]["status"] for s in states] == [
        "challenged",
        "supported",
        "challenged",
        "challenged",
    ]
    [old] = [b for b in states[0]["basis"] if b["evidence"] == "orders"]
    assert old["version"] == 1 and old["direction"] == "oppose"
    assert "折价" in read["old_orders"] and read["active_orders_version"] == 3
    assert states[1]["resolved"][0]["question"] == states[0]["questions"][0]
    assert states[3]["questions"] == states[2]["questions"] == states[0]["questions"][1:]
    assert states[3]["decision"] == "insufficient" and states[3]["view"] == states[2]["view"]
    assert not states[3]["added"] and states[3]["reassessed"] == ["inventory"]

    stages = {(r["run"], r["stage"]): r["payload"] for r in read["receipts"]}
    assert len(stages) == 8
    assert all(s["request_digest"] == stages[s["run"], "reserve"] for s in states)
    assert not any(r["duplicate"] for r in rows("committed"))
    for r in rows("committed"):
        s = states[r["version"] - 1]
        assert s["request_digest"] == r["request"]
        assert json.loads(stages[s["run"], "ready"]) == approvals[r["sid"]]["proposal"]
    [lost] = rows("conflict")
    attempts = rows("at_insert")
    assert len(attempts) == 2 and {e["base"] for e in attempts} == {read["digests"][1]}
    assert {e["request"] for e in attempts} == {states[2]["request_digest"], lost["request"]}
    assert lost["request"] not in stages.values()
    resources = rows("released")[0]["resources"]
    assert all(not resources[k]["active"] for k in ("runs", "tasks", "models", "tools"))
    again = subprocess.run(cmd, env=env, timeout=15, capture_output=True)
    assert again.returncode and dest.read_bytes() == archive
