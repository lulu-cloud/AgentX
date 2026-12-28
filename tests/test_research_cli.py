"""A mock Codex executable; no external service or application database."""

import sys

import pytest
from test_study import fixed_clock as fixed_clock
from test_study import load, mock_cli, report, write_plan

from agentx.codex_cli import CodexCLI
from agentx.evidence.materials import Rejected
from agentx.evidence.store import Journal
from agentx.llm import ModelError, encode
from agentx.research.__main__ import arguments, execute, run
from agentx.research.demo import disposable
from agentx.research.report import chinese
from agentx.study.experiment import execute as seed
from agentx.study.materials import PackageReader

pytestmark = pytest.mark.usefixtures("fixed_clock")

SCRIPT = r"""
import json, sys, os
assert "AGENTX_APP_PASSWORD" not in os.environ
wire = sys.stdin.read()
assert "UNSELECTED" not in wire
data = json.loads(wire.split("\nDATA\n")[1])
assert data["retrospective_only"]
assert "as_of" not in wire and "published_at" not in wire
previous = data["previous"]
positions = []
for h in data["active"]:
    ids = [r["id"] for r in data["assessments"]
           if r["hypothesis"] == h["hypothesis"] and r["fresh"]]
    positions.append(dict(hypothesis=h["hypothesis"], status="pending",
        reason="尚需确认口径。", cites=ids, replacement=None))
answer = dict(decision="maintain" if previous else "initial",
    view=None if previous else "持续性待核对。", reason="仍缺同口径比较。",
    new_information="新增收入与行情材料。", cites=positions[0]["cites"],
    positions=positions, ideas=[], resolved=[],
    questions=[] if previous else ["动销是否改善？"], conditions=["核对下次披露。"])
for event in [
    dict(type="thread.started", thread_id="example"), dict(type="turn.started"),
    dict(type="item.completed",item=dict(type="agent_message",
         text=json.dumps(answer, ensure_ascii=False))),
    dict(type="turn.completed",usage=dict(input_tokens=31000,
         cached_input_tokens=13700,output_tokens=1300,reasoning_output_tokens=100))]:
    print(json.dumps(event))
"""


@pytest.mark.asyncio
async def test_mock_study_to_state_reopen_history_and_diff(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTX_APP_PASSWORD", "synthetic")
    original = report()
    plan = write_plan(tmp_path, original)
    reader = PackageReader(plan, allow_model=True)
    path = tmp_path / "state-cli"
    path.write_text(f"#!{sys.executable}\n" + SCRIPT)
    path.chmod(0o700)
    root = tmp_path / "private"
    url = f"sqlite+aiosqlite:///{tmp_path / 'local.db'}"
    args = ["--plan", str(plan), "--confirm-local-mysql"]
    options = [
        "--model",
        "gpt-test",
        "--codex",
        str(path),
        "--root",
        str(root),
        "--confirm-codex",
    ]
    seed_options = dict(executable=mock_cli(tmp_path), model="gpt-test")

    async with disposable(url) as sessions:
        await seed(reader, Journal(sessions), tmp_path / "study", **seed_options)
        preview = await execute(arguments(["preview", *args]), sessions)
        assert preview["added"] == 3 and preview["fresh_assessments"] == 6
        assert not root.exists()
        first = await execute(arguments(["create", *args, *options]), sessions)
        assert first["state"]["version"] == 1
        assert load(root / "calls/001/request.json")["data"]["previous"] is None
        assert load(root / "runs/001/status.json")["slot_limit"] == 8
        for item in ("trace.json", "log.jsonl", "status.json"):
            text = (root / "runs/001" / item).read_text()
            assert "合成公司" not in text and "持续性待核对" not in text
        names = {s["name"] for s in load(root / "runs/001/trace.json")["spans"]}
        assert {"research.update", "research.commit", "llm.generate"} <= names

    async with disposable(url) as sessions:
        next_plan = write_plan(tmp_path, report("22", True), original)
        plan_data = load(next_plan)
        plan_data["topic"] = "新增报告对上期判断有何影响？"
        next_plan.write_text(encode(plan_data))
        later = PackageReader(next_plan, allow_model=True)
        await seed(later, Journal(sessions), tmp_path / "study", **seed_options)
        args += ["--plan", str(next_plan)]
        command = arguments(["update", *args, *options])
        preview = await execute(arguments(["preview", *args]), sessions)
        assert preview["fresh_assessments"] == 8 and preview["available_assessments"] == 12
        second = await execute(command, sessions)
        assert second["state"]["view"] == first["state"]["view"]
        assert second["state"]["decision"] == "maintain"
        data = load(root / "calls/002/request.json")["data"]
        assert data["topic"] != data["current_question"]
        assert data["previous"]["questions"] == first["state"]["questions"]
        assert "11.PRE_CLOSE" in encode(data)
        assert "22.PRE_CLOSE" not in encode(load(root / "calls/001/request.json"))
        assert len(data["assessments"]) == 12
        assert preview["input_digest"] == load_digest(data)
        assert (await execute(command, sessions))["duplicate"]
        assert len(list((root / "calls").iterdir())) == 2

    async with disposable(url) as sessions:
        old = arguments(["show", *args, "--version", "1"])
        assert (await execute(old, sessions))["digest"] == first["digest"]
        diff = await execute(arguments(["diff", *args]), sessions)
        assert diff["previous"] == first["state"]
        assert diff["previous_reconstruction"] == first["reconstruction"]
        assert diff["reconstruction"] == second["reconstruction"]
        history = await execute(arguments(["history", *args]), sessions)
        assert history["history"] == [first["state"], second["state"]]
        assert history["reconstructions"] == [first["reconstruction"], second["reconstruction"]]
        for row in (first, second):
            assert row["reconstruction"]["retrospective_only"] is True
            for text in (chinese(history), chinese(diff)):
                assert text.count("事后重建") == 2
                assert row["state"]["as_of"] in text
                assert row["reconstruction"]["cutoff"] in text
        plan_data["topic"] = "未获准替换的问题"
        next_plan.write_text(encode(plan_data))
        with pytest.raises(Rejected):
            await execute(command, sessions)
        assert (await execute(old, sessions))["digest"] == first["digest"]
        assert len(list((root / "calls").iterdir())) == 2


def load_digest(payload):
    from agentx.llm import fingerprint
    from agentx.research.model import UPDATE
    from agentx.research.service import LIMITS

    wire = encode([UPDATE.instructions, encode(payload), UPDATE.result.model_json_schema()])
    return fingerprint([UPDATE.identity, wire, LIMITS.output_tokens])


@pytest.mark.asyncio
async def test_budget_slot_limit_fails_closed(tmp_path):
    root = tmp_path / "private"
    provider = CodexCLI(
        mock_cli(tmp_path), "gpt-test", root, research=19, run=2, invocation=1, slot_limit=8
    )
    for i in range(8):
        (root / "calls" / f"{i + 1:03}").mkdir()
    with pytest.raises(ModelError, match="budget"):
        await provider.generate(None)


@pytest.mark.asyncio
async def test_refuse_wrong_database_before_any_read(monkeypatch):
    for field, value in {
        "DB_HOST": "127.0.0.1",
        "DB_PORT": "3306",
        "DB_NAME": "agentx_round05",
        "APP_USER": "app",
        "APP_PASSWORD": "synthetic",
    }.items():
        monkeypatch.setenv("AGENTX_" + field, value)
    with pytest.raises(PermissionError):
        await run(arguments(["show", "--plan", "absent", "--confirm-local-mysql"]))
    with pytest.raises(SystemExit):
        arguments(["create", "--plan", "absent", "--confirm-local-mysql"])
