"""Local child processes only. Neither the Codex binary nor any auth files are touched."""

import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from agentx._archive import claim, private_dir
from agentx.codex_cli import CodexCLI, _parse
from agentx.llm import ModelError, Request, encode

REQUEST = Request("operation", "Use only the data", '{"a":123}', {"type": "object"}, 5000)


def provider(tmp_path, body):
    program = tmp_path / "standin"
    program.write_text(f"#!{sys.executable}\nimport os,sys,time\n{body}\n")
    program.chmod(0o700)
    return CodexCLI(
        program, "gpt-example", tmp_path / "private", research=7, run=1, invocation=2
    )


def event_stream(usage, *, model=None):
    return [
        dict(type="thread.started", model=model),
        dict(type="turn.started"),
        dict(type="item.completed", item=dict(type="reasoning", text="unused")),
        dict(type="item.completed", item=dict(type="agent_message", text='{"notes":"x"}')),
        dict(type="turn.completed", usage=usage),
    ]


def lines(events):
    return "\n".join(map(encode, events)).encode()


@pytest.mark.parametrize(
    "usage", [None, {}, {"input_tokens": True, "output_tokens": 1}, {"input_tokens": 5}]
)
def test_unavailable_never_means_zero(usage):
    diagnostic = {}
    reply = _parse(lines(event_stream(usage)), diagnostic)
    assert reply.model is None and reply.input_tokens is None and reply.output_tokens is None
    assert diagnostic["usage"] is None and "unused" not in encode(diagnostic)


@pytest.mark.parametrize(
    "kind",
    [
        "command_execution",
        "mcp_tool_call",
        "web_search",
        "file_change",
        "unknown",
        "collab_tool_call",
    ],
)
def test_reject_tool_activity_even_when_followed_by_valid_text(kind):
    events = event_stream(None)
    events.insert(2, dict(type="item.started", item=dict(type=kind, text="never print")))
    diagnostic = {}
    with pytest.raises(ModelError, match="denied"):
        _parse(lines(events), diagnostic)
    assert diagnostic["failure"] == "unexpected_action"
    assert "never print" not in encode(diagnostic)


@pytest.mark.parametrize("problem", ["missing", "extra", "unknown", "failed", "order"])
def test_exactly_one_complete_turn(problem):
    events = event_stream(None, model="gpt-resolved")
    if problem == "missing":
        events.pop()
    elif problem == "extra":
        events.insert(3, events[3])
    elif problem == "unknown":
        events.append({"type": "application_unknown"})
    elif problem == "failed":
        events[-1] = {"type": "turn.failed"}
    else:
        events.reverse()
    with pytest.raises(ModelError):
        _parse(lines(events), {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("print('private error',file=sys.stderr);sys.exit(3)", "transport"),
        ("print('junk',file=sys.stderr);print('not json')", "response"),
        ("print('x'*1200000)", "response"),
        ("print('x'*200000,file=sys.stderr)", "response"),
    ],
)
async def test_pipe_limits_and_exit_codes(tmp_path, body, expected):
    cli = provider(tmp_path, body)
    with pytest.raises(ModelError, match=expected):
        await asyncio.wait_for(cli.generate(REQUEST), 8)
    slot = cli.directory / "001"
    assert (slot / "request.json").exists() and not (slot / "response.json").exists()
    status = (slot / "status.json").read_text()
    assert "private error" not in status and "not json" not in status
    assert json.loads(status)["outcome"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_timeout_or_cancel_reaps_process_and_pipes(tmp_path, cancel):
    marker = tmp_path / "pid"
    cli = provider(
        tmp_path,
        f"with open({str(marker)!r}, 'w') as f: print(os.getpid(), file=f)\ntime.sleep(45)",
    )
    task = asyncio.create_task(cli.generate(REQUEST))

    def child_started():
        return os.path.exists(marker) and os.stat(marker).st_size

    async with asyncio.timeout(5):
        while not await asyncio.to_thread(child_started):  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(task, 0.01)
    pid = int(marker.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert json.loads((cli.directory / "001/status.json").read_text())["outcome"] == "cancelled"


def test_atomic_global_thirty_even_across_workers(tmp_path):
    directory = private_dir(tmp_path / "claims")

    def request(_):
        try:
            return int(claim(directory, 30).name)
        except ModelError as exc:
            assert exc.args == ("budget",)
            return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        slots = list(pool.map(request, range(42)))
    assert sorted(slot for slot in slots if slot) == list(range(1, 31))
    assert slots.count(None) == 12


def test_insecure_or_redirected_directory_rejected(tmp_path):
    target = private_dir(tmp_path / "private")
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(PermissionError):
        private_dir(link)
    target.chmod(0o755)
    with pytest.raises(PermissionError):
        private_dir(target)


@pytest.mark.asyncio
async def test_reported_model_and_usage_are_not_inferred(tmp_path):
    events = event_stream({"input_tokens": 49000, "output_tokens": 150}, model="gpt-resolved")
    program = "sys.stdout.buffer.write(" + repr(lines(events)) + ")"
    cli = provider(tmp_path, program)
    reply = await cli.generate(REQUEST)
    assert reply.model == "gpt-resolved" and reply.input_tokens == 49000
    slot = cli.directory / "001"
    for path in slot.iterdir():
        assert path.stat().st_mode & 0o077 == 0
    assert "unused" not in (slot / "response.json").read_text()


@pytest.mark.asyncio
async def test_nonzero_jsonl_errors_classified_without_saving_either_pipe(tmp_path):
    cli = provider(
        tmp_path,
        'print(\'{"type":"error","message":"invalid schema DO_NOT_RETAIN"}\')\n'
        "print('configuration warning DO_NOT_RETAIN',file=sys.stderr)\n"
        "sys.exit(1)",
    )
    with pytest.raises(ModelError, match="transport"):
        await cli.generate(REQUEST)
    diagnostic = (cli.directory / "001/status.json").read_text()
    assert json.loads(diagnostic)["failure"] == "schema"
    assert "DO_NOT_RETAIN" not in diagnostic


def test_diagnostic_only_warning_and_commentary_never_become_an_answer():
    events = event_stream({"input_tokens": 985, "output_tokens": 77})
    events.insert(
        0, {"type": "warning", "message": "multi_agent is deprecated. unused free text"}
    )
    events.insert(
        4,
        {
            "type": "item.completed",
            "item": {
                "type": "agent_message",
                "phase": "commentary",
                "text": "unused notes",
            },
        },
    )
    events[5]["item"]["phase"] = "final_answer"
    diagnostic = {}
    reply = _parse(lines(events), diagnostic)
    assert diagnostic["events"] == [
        "warning",
        "thread.started",
        "turn.started",
        "item.completed/reasoning",
        "item.completed/agent_message/commentary",
        "item.completed/agent_message/final_answer",
        "turn.completed",
    ]
    assert diagnostic["terminal"] == ["turn.completed"]
    assert "unused" not in encode(diagnostic) + reply.text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["unknown.type", "unexpected arbitrary event text"])
async def test_unknown_event_rejected_even_with_usage_and_diagnostic_record(tmp_path, kind):
    events = event_stream({"input_tokens": 4500, "output_tokens": 42})
    events.insert(1, dict(type=kind, message="unused message"))
    cli = provider(tmp_path, "sys.stdout.buffer.write(" + repr(lines(events)) + ")")
    result = await cli.generate(REQUEST)
    assert result.status == "response" and result.text == ""
    assert (result.input_tokens, result.output_tokens) == (4500, 42)
    diagnostic = json.loads((cli.directory / "001/status.json").read_text())
    assert diagnostic["events"][1] in ("unknown.type", "unknown")
    assert diagnostic["terminal"] == ["turn.completed"]
    assert diagnostic["failure"] == "unexpected_event"
    assert not (cli.directory / "001/response.json").exists()
    assert "unused" not in encode(diagnostic) and "arbitrary" not in encode(diagnostic)


def _notice_event(message):
    return dict(type="item.completed", item=dict(type="error", id="item_a", message=message))


def test_known_pre_turn_diagnostics_do_not_replace_valid_final_message():
    diagnostic = {}
    events = event_stream({"input_tokens": 89, "output_tokens": 20})
    events[1:1] = [
        _notice_event("features.multi_agent is deprecated. Use --subagents instead."),
        _notice_event(
            "Under-development features enabled: skip_host_skill_discovery. "
            "See /private/example/config.toml"
        ),
    ]
    result = _parse(lines(events), diagnostic)
    assert result.output_tokens == 20 and result.status == "completed"
    assert [n["category"] for n in diagnostic["notices"]] == [
        "deprecated",
        "under_development",
    ]
    assert "private" not in encode(diagnostic)


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (0, "multi_agent is deprecated"),
        (2, "multi_agent is deprecated"),
        (1, "multi_agent is deprecated and permission denied"),
        (1, "multi_agent is deprecated and cannot authenticate"),
        (1, "authentication failed"),
        (1, "new_unknown_feature is deprecated"),
        (1, "Under-development features enabled: shell_tool"),
        (1, "action failed in config processing"),
    ],
)
def test_diagnostics_fail_closed_outside_narrow_startup_conditions(index, message):
    diagnostic = {}
    events = event_stream({"input_tokens": 89, "output_tokens": 20})
    events.insert(index, _notice_event(message))
    with pytest.raises(ModelError):
        _parse(lines(events), diagnostic)
    assert diagnostic["usage"]["input_tokens"] == 89
    assert message not in encode(diagnostic)


def test_classify_both_startup_messages_even_when_first_is_rejected():
    diagnostic = {}
    events = event_stream(None)
    first = _notice_event("unrecognized secret text")
    first.update(time=123)
    second = _notice_event("multi_agent is deprecated")
    second["item"].update(status="example")
    events[1:1] = [first, second]
    with pytest.raises(ModelError):
        _parse(lines(events), diagnostic)
    a, b = diagnostic["notices"]
    assert a["extra_top"] == ["time"] and b["extra_item"] == ["status"]
    assert (a["category"], b["category"]) == ("unknown", "deprecated")
    assert not a["recognized"] and not b["recognized"]
    assert "secret" not in encode(diagnostic)


@pytest.mark.parametrize("level", ["warning", "error", "unknown", None])
def test_explicit_severity_must_be_warning_for_startup_message(level):
    events = event_stream(None)
    item = _notice_event("Under-development features enabled: skip_host_skill_discovery.")
    item["item"]["severity"] = level
    events.insert(1, item)
    diagnostic = {}
    if level == "warning":
        assert _parse(lines(events), diagnostic).status == "completed"
    else:
        with pytest.raises(ModelError):
            _parse(lines(events), diagnostic)
    assert diagnostic["notices"][0]["recognized"] == (level == "warning")
