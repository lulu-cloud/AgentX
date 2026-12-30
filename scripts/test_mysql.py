"""Run the integration suite against one disposable Docker container."""

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

LOCAL_HOST = "unix:///var/run/docker.sock"


def local_docker(env: dict[str, str]) -> list[str]:
    """Inspect local CLI metadata only, before generating secrets or contacting a daemon."""
    if {
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        "DOCKER_CONFIG",
        "DOCKER_TLS_VERIFY",
        "DOCKER_CERT_PATH",
    } & env.keys():
        raise RuntimeError("Refusing Docker environment overrides")
    raw = subprocess.check_output(
        ["docker", "context", "inspect"], text=True, env=env, stderr=subprocess.PIPE, timeout=5
    )
    try:
        (context,) = json.loads(raw)
        endpoint = context["Endpoints"]["docker"]["Host"]
        default = context["Name"] == "default"
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("Cannot verify the active Docker context") from exc
    socket = Path("/var/run/docker.sock")
    if not default or endpoint != LOCAL_HOST or socket.is_symlink() or not socket.is_socket():
        raise RuntimeError("Expected the default local Docker socket")
    # A later context change must not redirect run, exec, port or cleanup.
    return ["docker", f"--host={LOCAL_HOST}"]


def run_tests(
    port: int, execute_sql: Callable[[str], None], *, case: str | None = None, interactive=False
) -> int:
    app = secrets.token_hex(24)
    migration = secrets.token_hex(24)
    retention = secrets.token_hex(24)
    execute_sql(f"""
        SELECT VERSION();
        CREATE DATABASE agentx;
        CREATE DATABASE migration_trial;
        CREATE DATABASE scratch;
        CREATE TABLE scratch.probe (id INT PRIMARY KEY) ENGINE=InnoDB;
        CREATE USER 'ax_retention'@'%' IDENTIFIED BY '{retention}';
        CREATE USER 'ax_app'@'%' IDENTIFIED BY '{app}';
        CREATE USER 'ax_migration'@'%' IDENTIFIED BY '{migration}';
        GRANT SELECT, INSERT ON scratch.probe TO 'ax_app'@'%';
        GRANT SELECT, CREATE, INSERT, UPDATE, DELETE, DROP, REFERENCES
            ON agentx.* TO 'ax_migration'@'%';
        GRANT SELECT, CREATE, INSERT, UPDATE, DELETE, DROP, REFERENCES
            ON migration_trial.* TO 'ax_migration'@'%';
    """)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AGENTX_", "MYSQL_"))}
    # Provision the actual schema first. The application never acquires migration rights.
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env={
            **env,
            "AGENTX_DB_HOST": "127.0.0.1",
            "AGENTX_DB_PORT": str(port),
            "AGENTX_DB_NAME": "agentx",
            "AGENTX_MIGRATION_USER": "ax_migration",
            "AGENTX_MIGRATION_PASSWORD": migration,
        },
        check=True,
        timeout=30,
    )
    execute_sql("""
        GRANT SELECT, INSERT ON agentx.evidence_batches TO 'ax_app'@'%';
        GRANT SELECT, INSERT ON agentx.evidence_entries TO 'ax_app'@'%';
        GRANT SELECT, INSERT ON agentx.evidence_assessments TO 'ax_app'@'%';
        GRANT SELECT, INSERT ON agentx.evidence_calls TO 'ax_app'@'%';
        GRANT SELECT, INSERT ON agentx.research_versions TO 'ax_app'@'%';
        GRANT SELECT, INSERT ON agentx.research_calls TO 'ax_app'@'%';
        GRANT SELECT, INSERT ON agentx.memory_events TO 'ax_app'@'%';
        GRANT SELECT, INSERT ON agentx.memory_calls TO 'ax_app'@'%';
        GRANT SELECT, INSERT, UPDATE (active, unsettled, digest, payload)
            ON agentx.runtime_runs TO 'ax_app'@'%';
        GRANT SELECT, INSERT, UPDATE (active, digest, payload)
            ON agentx.interaction_sessions TO 'ax_app'@'%';
        GRANT SELECT, INSERT, DELETE ON agentx.memory_calls TO 'ax_retention'@'%';
        GRANT SELECT, DELETE ON agentx.memory_events TO 'ax_retention'@'%';
    """)
    if case:
        command = [sys.executable, "-IB", "scripts/runtime_lab", "--case", case]
        if interactive:
            command.append("--interactive")
        return subprocess.call(
            command, env={"AGENTX_TEST_PORT": str(port), "AGENTX_TEST_APP_KEY": app}
        )
    env.update(
        AGENTX_TEST_PORT=str(port),
        AGENTX_TEST_APP_KEY=app,
        AGENTX_TEST_MIGRATION_KEY=migration,
        AGENTX_TEST_RETENTION_KEY=retention,
    )
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "--durations=0",
            "tests/mysql_integration.py",
            "tests/mysql_faults.py",
            "tests/mysql_sessions.py",
            "tests/mysql_session_conflict.py",
            "tests/mysql_session_restart.py",
            "tests/mysql_critic_loop.py",
            "tests/mysql_critic_recovery.py",
            "tests/mysql_planning.py",
        ],
        env=env,
    )


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--confirm-local-docker",
        action="store_true",
        required=True,
        help="I verified the default socket belongs to an isolated local test daemon.",
    )
    parser.add_argument("--case", choices=[f"F{n:02}" for n in range(1, 16)])
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    if args.interactive and args.case not in {"F03", "F06", "F07"}:
        parser.error("choose F03, F06 or F07 for interaction")
    env = os.environ.copy()
    docker = local_docker(env)
    root = secrets.token_hex(24)
    container = subprocess.check_output(
        [
            *docker,
            "run",
            "--rm",
            "-d",
            "-p",
            "127.0.0.1::3306",
            "-e",
            "MYSQL_ROOT_PASSWORD",
            "-e",
            "MYSQL_ROOT_HOST=127.0.0.1",
            "mysql:8.4",
        ],
        env={**env, "MYSQL_ROOT_PASSWORD": root},
        text=True,
    ).strip()
    try:
        client = [
            *docker,
            "exec",
            "-i",
            "-e",
            "MYSQL_PWD",
            container,
            "mysql",
            "--protocol=TCP",
            "-h127.0.0.1",
            "-uroot",
            "--connect-timeout=2",
        ]
        client_env = {**env, "MYSQL_PWD": root}

        def execute_sql(sql: str) -> None:
            subprocess.run(client, input=sql, text=True, env=client_env, check=True)

        # The image's initialization server has networking disabled.
        for _ in range(90):
            check = subprocess.run(
                [*client, "-e", "SELECT 1"], env=client_env, capture_output=True, timeout=5
            )
            if check.returncode == 0:
                break
            time.sleep(1)
        else:
            raise TimeoutError("Disposable MySQL did not become ready")
        address = subprocess.check_output(
            [*docker, "port", container, "3306/tcp"], text=True, env=env
        )
        host, port = address.strip().rsplit(":", 1)
        if host != "127.0.0.1":
            raise RuntimeError("Expected a loopback-only port")
        return run_tests(int(port), execute_sql, case=args.case, interactive=args.interactive)
    finally:
        subprocess.run([*docker, "rm", "-f", "-v", container], env=env, check=True)


if __name__ == "__main__":
    sys.exit(main())
