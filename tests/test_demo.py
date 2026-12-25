"""Exercise the same packaged module and configuration as the README."""

import json
import os
import subprocess
import sys

import pytest


def launch(*args, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("AGENTX_", "OTEL_"))}
    process = subprocess.run(
        [sys.executable, *args],
        env={**clean, **env},
        capture_output=True,
        check=True,
        text=True,
        timeout=10,
    )
    assert not process.stderr
    return process.stdout


def test_real_demo_trace_edges_attempts_and_failure():
    stdout = launch("-m", "agentx.demo")
    records = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    assert len(records) == 12 and len({r["span_id"] for r in records}) == 12
    root, probe = records[-2:]
    assert root["operation"] == "research.run" and probe["operation"] == "export_probe"
    assert root["trace_id"] != probe["trace_id"]
    assert all(r["trace_id"] == root["trace_id"] for r in records[:-1])
    assert probe["result"] == root["result"] == "ok"
    assert "8 + 12 = 20" in stdout
    assert "exported=11, dropped=0, export_errors=1" in stdout
    tree = [line for line in stdout.splitlines() if " parent=" in line]
    assert len(tree) == 11
    query = next(r for r in records if r["operation"] == "query_data")
    branches = {r["attempt_id"]: r for r in records if r["operation"] == "fake_tool"}
    assert set(branches) == {111, 112, 121, 131, 141}
    assert branches[111]["result"] == "error"
    assert branches[112]["retry_of"] == 111 and branches[112]["result"] == "ok"
    assert branches[121]["task_id"] == 12 and "retry_of" not in branches[121]
    assert branches[131]["result"] == "timeout" and branches[141]["result"] == "cancelled"
    for r in records[:-2]:
        parent = query if r["operation"] == "fake_tool" else root
        assert any(f"span={r['span_id']} parent={parent['span_id']}" in line for line in tree)


def test_demo_controls():
    healthy = launch(
        "-m",
        "agentx.demo",
        "--left",
        "15",
        "--right",
        "9",
        "--timeout-ms",
        "20",
        "--healthy-export",
        AGENTX_LOG_LEVEL="ERROR",
    )
    assert "15 + 9 = 24" in healthy and "exported=12, dropped=0, export_errors=0" in healthy
    assert sum(line.startswith("{") for line in healthy.splitlines()) == 2
    disabled = launch("-m", "agentx.demo", AGENTX_OBSERVABILITY_ENABLED="false")
    assert "8 + 12 = 20" in disabled and "exported=0" in disabled
    assert "trace_id" not in disabled and "Trace " not in disabled


@pytest.mark.parametrize(
    "name",
    [
        "OTEL_PYTHON_CONTEXT",
        "OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED",
        "OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT",
    ],
)
def test_import_and_diagnostics_have_no_ambient_side_effects(name):
    code = """
import asyncio, logging, sys
root = logging.getLogger()
previous = root.level, list(root.handlers)
import agentx.demo, agentx.observability
assert "opentelemetry.sdk.trace" not in sys.modules
assert previous == (root.level, root.handlers)
asyncio.run(agentx.demo.run_demo(1, 2, 1, True))
assert previous == (root.level, root.handlers)
"""
    output = launch("-c", code, **{name: "synthetic-private-canary"})
    assert "synthetic-private-canary" not in output
    assert "1 + 2 = 3" in output and "trace_errors=1" in output
