"""Metadata and command stubs only. No Docker CLI or daemon is needed."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test_mysql.py"
MODULE = runpy.run_path(str(SCRIPT))
HOST = "unix:///var/run/docker.sock"
OVERRIDES = [
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_TLS_VERIFY",
    "DOCKER_CERT_PATH",
]


def metadata(name="default", host=HOST):
    return json.dumps([{"Name": name, "Endpoints": {"docker": {"Host": host}}}])


@pytest.fixture(autouse=True)
def no_external_commands(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected command")

    monkeypatch.setattr(subprocess, "check_output", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "call", forbidden)
    for name in OVERRIDES:
        monkeypatch.delenv(name, raising=False)


def test_attestation_required_before_any_command(monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    with pytest.raises(SystemExit) as error:
        MODULE["main"]()
    assert error.value.code == 2


@pytest.mark.parametrize("name", OVERRIDES)
def test_environment_overrides_rejected_before_inspection(name):
    with pytest.raises(RuntimeError, match="overrides"):
        MODULE["local_docker"]({name: "unverified"})


@pytest.mark.parametrize(
    "raw,symlink,socket",
    [
        ("?", False, True),
        ("[]", False, True),
        ("[{}]", False, True),
        (metadata("other"), False, True),
        (metadata(host="ssh://remote.invalid"), False, True),
        (metadata(host="tcp://127.0.0.1:2375"), False, True),
        (metadata(host="unix:///tmp/proxy.sock"), False, True),
        (metadata(), True, True),
        (metadata(), False, False),
    ],
)
def test_unconfirmed_daemon_is_never_contacted(monkeypatch, raw, symlink, socket):
    def inspect(command, **kwargs):
        assert command == ["docker", "context", "inspect"]
        return raw

    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--confirm-local-docker"])
    monkeypatch.setattr(subprocess, "check_output", inspect)
    monkeypatch.setattr(Path, "is_socket", lambda p: socket)
    monkeypatch.setattr(Path, "is_symlink", lambda p: symlink)
    with pytest.raises(RuntimeError):
        MODULE["main"]()


def test_ci_flow_pins_all_daemon_commands_including_cleanup(monkeypatch):
    commands = []

    def output(command, **kwargs):
        if command == ["docker", "context", "inspect"]:
            return metadata()
        commands.append(command)
        return "test-container" if command[2] == "run" else "127.0.0.1:1234"

    def run(command, **kwargs):
        if command[0] == sys.executable:
            assert command[1:] == ["-m", "alembic", "upgrade", "head"]
            assert kwargs["env"]["AGENTX_DB_HOST"] == "127.0.0.1"
            assert kwargs["env"]["AGENTX_DB_PORT"] == "1234"
            assert "AGENTX_APP_PASSWORD" not in kwargs["env"]
            return subprocess.CompletedProcess(command, 0)
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--confirm-local-docker"])
    monkeypatch.setattr(Path, "is_socket", lambda p: True)
    monkeypatch.setattr(Path, "is_symlink", lambda p: False)
    monkeypatch.setattr(subprocess, "check_output", output)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "call", lambda *args, **kwargs: 1)
    assert MODULE["main"]() == 1
    assert [cmd[2] for cmd in commands] == ["run", "exec", "port", "exec", "exec", "rm"]
    assert all(cmd[:2] == ["docker", f"--host={HOST}"] for cmd in commands)
