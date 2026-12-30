"""No credentials, network or CLI. Only local synthetic requests reach a MockTransport."""

import asyncio
import json
import os
import secrets
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

from agentx import codex_cli, runtime_adapters
from agentx.llm import ModelError, Request, decode, encode
from agentx.runtime import Item, Limits, Policy, Runtime, Status, Task, Tool
from agentx.runtime.contracts import action_schema, parse_action
from agentx.runtime_adapters import DeepSeek, RuntimeCodex, flash_reservation

FLASH = "deepseek-flash"
KEY = "DEEPSEEK_API_KEY"
CAP = "AGENTX_DEEPSEEK_MAX_CNY"
MODEL = "AGENTX_DEEPSEEK_MODEL"
ENABLED = "AGENTX_DEEPSEEK_ENABLED"
TOOL = {
    "name": "lookup",
    "description": "Read an entry.",
    "parameters": {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "additionalProperties": False,
        "required": ["id"],
    },
    "policy": "require_approval",
}
TURN = Request(
    "decide",
    "Propose one action.",
    encode({"goal": "核对", "tools": [TOOL]}),
    action_schema(),
    1000,
)
RESERVE = 2_105_152


def invoke(name="lookup", args=None, identifier="one"):
    return dict(
        id=identifier,
        type="function",
        function={
            "name": name,
            "arguments": encode({"id": "a"} if args is None else args),
        },
    )


def envelope(*calls):
    return {
        "object": "chat.completion",
        "model": FLASH,
        "choices": [
            {
                "index": 0,
                "message": dict(role="assistant", tool_calls=list(calls), content=None),
                "finish_reason": "tool_calls",
            }
        ],
        "usage": dict(
            prompt_tokens=100,
            completion_tokens=30,
            total_tokens=130,
            prompt_cache_hit_tokens=22,
            prompt_cache_miss_tokens=78,
        ),
    }


def read(slot, path):
    return json.loads((slot / (path + ".json")).read_text())


@pytest.fixture
def env(monkeypatch):
    settings = {KEY: secrets.token_urlsafe(24), CAP: "10", ENABLED: "1", MODEL: FLASH}
    # Never read or alter the operator's actual environment.
    fake_os = SimpleNamespace(getenv=settings.get, open=os.open, O_NOFOLLOW=os.O_NOFOLLOW)
    monkeypatch.setattr(runtime_adapters, "os", fake_os)
    return settings


def client(root, handler, run=77):
    return DeepSeek(root, run=run, transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    "field,value",
    [
        (KEY, None),
        (KEY, "\r\n"),
        (ENABLED, None),
        (ENABLED, "true"),
        (MODEL, None),
        (MODEL, "deepseek-v4-pro"),
        (CAP, None),
        (CAP, "0"),
        (CAP, "1e0"),
        (CAP, "-1"),
        (CAP, "NaN"),
        (CAP, "10.000001"),
        (CAP, "9.9999999"),
    ],
)
def test_paid_provider_needs_exact_explicit_authorization(env, tmp_path, field, value):
    if value is None:
        del env[field]
    else:
        env[field] = value
    with pytest.raises(ModelError, match="configuration"):
        client(tmp_path, None)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_revocation_and_reflected_key_are_not_archived(env, tmp_path, caplog):
    requests = []

    def send(req):
        requests.append(req)
        return httpx.Response(
            200, json=envelope(invoke("finish", dict(answer=env[KEY], refs=[])))
        )

    provider = client(tmp_path, send)
    env[ENABLED] = "0"
    with pytest.raises(ModelError, match="configuration"):
        await provider.generate(TURN)
    env[ENABLED] = "1"
    with pytest.raises(ModelError, match="denied"):
        await provider.generate(replace(TURN, instructions=env[KEY]))
    assert not requests and not provider.slots
    with pytest.raises(ModelError, match="denied"):
        await provider.generate(TURN)
    assert len(requests) == 1
    assert env[KEY] not in caplog.text + repr(vars(provider))
    for f in tmp_path.rglob("*.json"):
        assert env[KEY] not in f.read_text()


@pytest.mark.asyncio
async def test_native_tool_snapshot_and_settlement(env, tmp_path):
    requests = []
    payload = envelope(invoke(), invoke("lookup", {"id": "b"}, "two"))
    payload["choices"][0]["message"].update(
        content="private-prose", reasoning_content="private-thought"
    )

    def send(req):
        requests.append(req)
        return httpx.Response(200, json=payload)

    provider = client(tmp_path, send)
    raw = await provider.generate(TURN)
    parsed = parse_action(raw.text)
    assert (raw.model, raw.input_tokens, raw.output_tokens) == (FLASH, 100, 30)
    assert [x.name for x in parsed.calls] == ["lookup"] * 2
    assert [decode(x.arguments)["id"] for x in parsed.calls] == ["a", "b"]
    (request,) = requests
    assert (
        request.method == "POST"
        and str(request.url) == "https://api.deepseek.com/chat/completions"
    )
    assert request.headers["Authorization"] == "Bearer " + env[KEY]
    data = json.loads(request.content)
    assert data["model"] == FLASH and data["tool_choice"] == "required"
    assert data["thinking"] == {"type": "disabled"} and data["max_tokens"] == 1000
    assert [m["role"] for m in data["messages"]] == ["system", "user"]
    assert decode(data["messages"][1]["content"])["tools"] == [
        dict(name="lookup", policy="require_approval")
    ]
    assert all(t["type"] == "function" for t in data["tools"])
    names = {t["function"]["name"] for t in data["tools"]}
    assert names == {"lookup", "finish", "ask_human", "insufficient"}
    assert data["tools"][-1]["function"]["parameters"] == TOOL["parameters"]
    assert provider.slots == [1] and provider.max_micro_cny == 10_000_000
    slot = provider.directory / "001"
    assert read(slot, "request")["body"] == data
    assert read(slot, "request")["wire_bytes"] == len(request.content)
    assert len(request.content) == provider.input_size(TURN)
    assert read(slot, "response")["text"] == raw.text
    assert read(slot, "response")["tool_calls"][1]["id"] == "two"
    assert read(slot, "reservation")["reserved_micro_cny"] == RESERVE == flash_reservation(1000)
    status = read(slot, "status")
    assert status["charge_micro_cny"] == 440
    assert status["usage"]["cached_input_tokens"] == 22
    assert "text" not in status and "goal" not in status
    for f in tmp_path.rglob("*"):
        assert not f.stat().st_mode & 0o077
        if f.is_file():
            assert env[KEY] not in f.read_text() and "private-" not in f.read_text()


@pytest.mark.parametrize(
    "name,fields",
    [
        ("finish", dict(answer="结果", refs=["v1"])),
        ("insufficient", dict(answer="缺信息", refs=[])),
        ("ask_human", dict(question="哪一版？", options=["旧", "新"], reason="版本不同")),
    ],
)
@pytest.mark.asyncio
async def test_control_proposal_round_trip(env, tmp_path, name, fields):
    provider = client(
        tmp_path, lambda _: httpx.Response(200, json=envelope(invoke(name, fields)))
    )
    action = parse_action((await provider.generate(TURN)).text)
    assert action.action == name and not action.calls
    assert {k: getattr(action, k) for k in fields} == fields


@pytest.mark.parametrize(
    "name",
    [
        "tools",
        "finish",
        "insufficient",
        "ask_human",
        "deepseek_web_search",
        "DeepSeek_read_url",
    ],
)
@pytest.mark.asyncio
async def test_reserved_functions_rejected_before_dispatch(env, tmp_path, name):
    provider = client(tmp_path, None)
    request = replace(TURN, data=encode({"tools": [dict(TOOL, name=name)]}))
    with pytest.raises(ModelError, match="configuration"):
        await provider.generate(request)
    assert not provider.slots


@pytest.mark.parametrize(
    "problem",
    [
        "bad_control",
        "mixed_control",
        "duplicate_id",
        "no_calls",
        "wrong_role",
        "truncated",
        "refused",
        "multiple_choices",
        "server_tool",
        "invalid_json",
        "error",
    ],
)
@pytest.mark.asyncio
async def test_invalid_action_never_becomes_a_free_retry(env, tmp_path, problem):
    payload = envelope(invoke())
    choice = payload["choices"][0]
    message = choice["message"]
    calls = message["tool_calls"]
    status = "response"
    match problem:
        case "bad_control":
            calls[0] = invoke("finish", dict(answer="done", refs=[], approved=True))
        case "mixed_control":
            calls.append(invoke("finish", dict(answer="done", refs=[]), "two"))
        case "duplicate_id":
            calls.append(invoke())
        case "no_calls":
            calls.clear()
        case "wrong_role":
            message["role"] = "user"
        case "truncated":
            choice["finish_reason"] = "length"
            status = "incomplete"
        case "refused":
            choice["finish_reason"] = "content_filter"
            status = "refusal"
        case "multiple_choices":
            payload["choices"].append(dict(choice))
        case "server_tool":
            message["server_tool_calls"] = [{}]
        case "invalid_json":
            calls[0] = invoke("finish")
            calls[0]["function"]["arguments"] = '{"refs": [], "refs": [], "answer": "bad"}'
        case "error":
            payload["error"] = {"message": "unsafe"}
    provider = client(tmp_path, lambda _: httpx.Response(200, json=payload))
    reply = await provider.generate(TURN)
    assert reply.status == status and reply.text == ""
    assert (reply.input_tokens, reply.output_tokens) == (100, 30)
    slot = provider.directory / "001"
    assert read(slot, "status")["charge_micro_cny"] == 440
    assert read(slot, "status")["failure_stage"] == "action"
    assert not (slot / "response.json").exists()


@pytest.mark.parametrize(
    "problem",
    [
        "rate",
        "redirect",
        "huge",
        "timeout",
        "bad_json",
        "transport",
        "model",
        "usage",
        "cache",
        "zero",
        "total",
        "negative",
        "bool",
        "nonfinite",
    ],
)
@pytest.mark.asyncio
async def test_no_unmetered_refund_redirect_retry_or_credentials_in_diagnostics(
    env, tmp_path, caplog, problem
):
    env[CAP] = "2.5"
    requests = []

    def send(req):
        requests.append(req)
        payload = envelope(invoke())
        usage = payload["usage"]
        match problem:
            case "rate":
                return httpx.Response(429, text=env[KEY])
            case "redirect":
                return httpx.Response(307, headers={"Location": "https://example.org/"})
            case "huge":
                return httpx.Response(200, content=b"y" * (1_048_576 + 1))
            case "timeout":
                raise httpx.ReadTimeout(env[KEY])
            case "bad_json":
                return httpx.Response(200, content=env[KEY].encode())
            case "transport":
                raise httpx.ConnectError(env[KEY])
            case "model":
                payload["model"] = "unrecognized"
            case "usage":
                payload.pop("usage")
            case "cache":
                usage["prompt_cache_miss_tokens"] = 100
            case "zero":
                usage.update(
                    prompt_tokens=0,
                    total_tokens=30,
                    prompt_cache_miss_tokens=0,
                    prompt_cache_hit_tokens=0,
                )
            case "total":
                usage["total_tokens"] = 0
            case "negative":
                usage["completion_tokens"] = -30
            case "bool":
                usage["completion_tokens"] = True
            case "nonfinite":
                return httpx.Response(200, content=b'{"usage":NaN}')
        return httpx.Response(200, json=payload)

    provider = client(tmp_path, send)
    with pytest.raises(ModelError) as error:
        await provider.generate(TURN)
    assert env[KEY] not in str(error.value) + caplog.text
    assert error.value.__context__ is None
    slot = provider.directory / "001"
    assert read(slot, "status")["charge_micro_cny"] == RESERVE
    assert read(slot, "status")["usage"] is None
    if problem == "model":
        assert read(slot, "status")["failure_stage"] == "model"
        assert read(slot, "status")["unverified_usage"]["output_tokens"] == 30
    assert all(env[KEY] not in f.read_text() for f in slot.iterdir())
    with pytest.raises(ModelError, match="budget"):
        await client(tmp_path, send, run=78).generate(TURN)
    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_concurrent_last_reservation_and_reopening(env, tmp_path, cancel):
    env[CAP] = "2.105592"  # Exactly one reservation + one actual 440-micro-CNY usage.
    ready, release = asyncio.Event(), asyncio.Event()

    async def send(req):
        ready.set()
        await release.wait()
        return httpx.Response(200, json=envelope(invoke()))

    one, two = client(tmp_path, send), client(tmp_path, send, run=78)
    job = asyncio.create_task(one.generate(TURN))
    await asyncio.wait_for(ready.wait(), 2)
    with pytest.raises(ModelError, match="budget"):
        await two.generate(TURN)
    assert two.slots == []
    slot = one.directory / "001"
    assert (slot / "reservation.json").exists() and not (slot / "status.json").exists()
    if cancel:
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert read(slot, "status")["outcome"] == "cancelled"
        assert read(slot, "status")["charge_micro_cny"] == RESERVE
        release.set()
        with pytest.raises(ModelError, match="budget"):
            await client(tmp_path, send, run=80).generate(TURN)
    else:
        release.set()
        await job
        await two.generate(TURN)
        assert two.slots == [2]
        assert read(one.directory / "002", "reservation")["prior_micro_cny"] == 440
        with pytest.raises(ModelError, match="budget"):
            await client(tmp_path, send, run=80).generate(TURN)


@pytest.mark.asyncio
async def test_overrun_freezes_new_calls_and_changed_cap_cannot_reopen(env, tmp_path):
    payload = envelope(invoke())
    payload["usage"].update(completion_tokens=1001, total_tokens=1101)

    def send(_):
        return httpx.Response(200, json=payload)

    provider = client(tmp_path, send)
    with pytest.raises(ModelError, match="overspend"):
        await provider.generate(TURN)
    with pytest.raises(ModelError, match="budget"):
        await provider.generate(TURN)
    env[CAP] = "9"
    with pytest.raises(ModelError, match="budget"):
        await client(tmp_path, send).generate(TURN)


@pytest.mark.asyncio
async def test_deepseek_request_limit_includes_failures(env, tmp_path):
    count = 0

    def send(req):
        nonlocal count
        count += 1
        return httpx.Response(200, json=envelope())  # Malformed, metered.

    for run in range(1, 31):
        provider = client(tmp_path, send, run=run)
        assert (await provider.generate(TURN)).status == "response"
        assert provider.slots == [run]
    with pytest.raises(ModelError, match="budget"):
        await client(tmp_path, send, run=31).generate(TURN)
    assert count == 30


@pytest.mark.asyncio
async def test_cli_slots_shared_across_runs_and_external_actions_rejected(
    tmp_path, monkeypatch
):
    turns = []
    text = encode(
        dict(
            action="finish", calls=[], answer="ok", refs=[], question="", options=[], reason=""
        )
    )

    async def invoke_cli(argv, directory, payload, diagnostic):
        turns.append((argv, list(directory.iterdir()), payload))
        diagnostic.update(exit_code=0)
        item = (
            {"type": "mcp_tool_call", "text": "external"}
            if len(turns) == 1
            else {"type": "agent_message", "text": text}
        )
        events = [
            {"type": "thread.started"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": item},
            {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 2}},
        ]
        return "\n".join(map(encode, events)).encode(), b""

    monkeypatch.setattr(codex_cli, "_invoke", invoke_cli)
    for run in range(1, 21):
        provider = RuntimeCodex(Path(sys.executable), tmp_path, run=run)
        result = await provider.generate(TURN)
        if run == 1:
            assert result.text == "" and result.status == "response"
            assert read(provider.directory / "001", "status")["failure"] == "unexpected_action"
        else:
            assert parse_action(result.text).answer == "ok"
            assert result.model is None and result.output_tokens == 2
        assert provider.slots == [run]
    with pytest.raises(ModelError, match="budget"):
        await RuntimeCodex(Path(sys.executable), tmp_path, run=21).generate(TURN)
    assert len(turns) == 20
    for argv, cwd, prompt in turns:
        assert RuntimeCodex.input_size(TURN) == (
            len(prompt)
            + len(encode(TURN.schema).encode())
            + 1
            + len(codex_cli._POLICY.encode())
        )
        assert cwd == [] and json.loads(prompt.split(b"\nDATA\n")[1]) == decode(TURN.data)
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert argv[argv.index("--model") + 1] == "gpt-6.2-sol"
        assert argv[argv.index("--web-search") + 1] == "disabled"
        assert {
            "--ignore-user-config",
            "--ephemeral",
            "--no-read-memories",
            "--no-subagents",
            "mcp_servers={}",
        } <= set(argv)
        disabled = {argv[i + 1] for i, x in enumerate(argv) if x == "--disable"}
        assert {
            "shell_tool",
            "apps",
            "plugins",
            "code_mode",
            "browser_use",
            "view_image",
        } <= disabled


@pytest.mark.parametrize(
    "alias",
    [
        "deepseek-v4-flash",
        "deepseek-v4-flash-vision-exp",
        "DeepSeek-V4.1-Flash-1214",
    ],
)
@pytest.mark.asyncio
async def test_only_documented_flash_names_are_normalized(env, tmp_path, alias):
    payload = dict(envelope(invoke()), model=alias)
    provider = client(tmp_path, lambda _: httpx.Response(200, json=payload))
    assert (await provider.generate(TURN)).model == FLASH
    slot = provider.directory / "001"
    assert read(slot, "request")["body"]["model"] == FLASH
    assert read(slot, "status")["reported_model"] == alias


@pytest.mark.asyncio
async def test_native_clarification_approval_tool_and_citation_share_one_loop(env, tmp_path):
    seen, opened = [], []
    actions = iter(
        [
            invoke(
                "ask_human",
                dict(question="哪一版？", reason="需要确定依据", options=["甲", "乙"]),
            ),
            invoke("lookup", {"id": "乙"}),
            invoke("finish", dict(answer="乙版仍然有效", refs=["book-2"])),
        ]
    )

    def send(request):
        snapshot = decode(json.loads(request.content)["messages"][1]["content"])
        seen.append((len(request.content), snapshot))
        return httpx.Response(200, json=envelope(next(actions)))

    class Query(BaseModel):
        id: str

    async def lookup(query):
        opened.append(query.id)
        return (Item("book-2", "乙版有效，仅限本季", "x" * 9000),)

    provider = client(tmp_path, send)
    tool = Tool("lookup", "Read one edition", Query, lookup, policy=Policy.REQUIRE_APPROVAL)
    runtime = Runtime(provider, (tool,))
    task = Task("check", "确认手册适用期", ("lookup",), require_refs=True)
    limits = Limits(
        max_calls=3,
        input_bytes=6000,
        output_tokens=1000,
        call_tokens=1_048_576 + 1000,
        tokens=2_000_000,
        input_micros=2,
        output_micros=8,
        max_cost_micros=3_000_000,
    )
    run = runtime.submit((task,), limits=limits)
    waits = []
    async with asyncio.timeout(5):
        async for event in runtime.watch(run):
            if event.kind != "human.requested":
                continue
            (question,) = runtime.pending(run)
            waits.append(question.kind)
            assert not opened
            if question.kind == "clarification":
                runtime.respond(run, question.request_id, answer="乙")
            else:
                assert decode(question.arguments) == {"id": "乙"}
                runtime.respond(run, question.request_id, approved=True)
        result = await runtime.wait(run)
    assert waits == ["clarification", "approval"] and opened == ["乙"]
    assert result.status == Status.COMPLETED and result.tasks[0].refs == ("book-2",)
    assert result.budget.cost_micros == 3 * 440
    assert result.budget.questions == 2 and result.budget.tools == 1
    assert seen[1][1]["human"][0]["answer"] == "乙"
    assert seen[2][1]["feedback"][0]["refs"] == ["book-2"]
    assert seen[2][1]["selection"]["trimmed"] == {"book-2": "budget"}
    assert "仅限本季" in seen[2][1]["items"][0]["summary"]
    assert all(wire <= s["selection"]["input_bytes"] <= limits.input_bytes for wire, s in seen)
    for n, (wire, _) in enumerate(seen, 1):
        slot = provider.directory / f"{n:03}"
        assert read(slot, "request")["wire_bytes"] == wire
        assert read(slot, "reservation")["prior_micro_cny"] == (n - 1) * 440


@pytest.mark.asyncio
async def test_payment_and_protocol_limits_precede_the_first_slot(env, tmp_path):
    provider = client(tmp_path, None)
    task = (Task("test", "核对", ()),)
    gateway = Runtime(provider, ())
    limits = Limits(
        call_tokens=1_048_576 + 1000,
        tokens=1_500_000,
        output_tokens=1000,
        input_micros=2,
        output_micros=8,
        max_cost_micros=9_000_000,
    )
    for invalid in (
        Limits(),
        replace(limits, output_micros=7),
        replace(limits, input_micros=1),
        replace(limits, max_cost_micros=10_000_001),
        replace(limits, call_tokens=1_048_576),
    ):
        with pytest.raises(ModelError, match="configuration"):
            gateway.submit(task, limits=invalid)
    for adjusted, reason in [
        (replace(limits, max_cost_micros=RESERVE - 1), "cost"),
        (replace(limits, input_bytes=600), "context"),
    ]:
        result = await gateway.wait(gateway.submit(task, limits=adjusted))
        assert result.status == Status.EXHAUSTED and result.reason == reason
    assert not provider.slots
    cli = RuntimeCodex(Path(sys.executable), tmp_path, run=8)
    cli.validate_limits(Limits())
    for invalid in (limits, Limits(max_cost_micros=0)):
        with pytest.raises(ModelError, match="configuration"):
            Runtime(cli, ()).submit(task, limits=invalid)
    assert not cli.slots


@pytest.mark.asyncio
@pytest.mark.parametrize("guided", [False, True])
async def test_separate_native_review_and_budget_pinned_at_first_call(tmp_path, env, guided):
    from test_reliable_runtime import Local

    from agentx.runtime import ReliableRuntime, ReviewPolicy

    seen = []

    def send(req):
        body = json.loads(req.content)
        names = [row["function"]["name"] for row in body["tools"]]
        snapshot = decode(body["messages"][-1]["content"])
        assert snapshot["selection"]["input_bytes"] == len(req.content)
        seen.append(names)
        reviewing = names == ["review"]
        assert snapshot["review"].get("guided", False) is guided
        for native in body["tools"]:
            func = native["function"]
            if func["name"] == "ask_human":
                continue
            schema = func["parameters"]["properties"]
            row = schema["issues" if reviewing else "claims"]["items"]["properties"]
            assert row["refs"]["items"].get("enum") == (["p1"] if guided else None)
            if reviewing:
                assert row["claim"].get("maximum") == (1 if guided else 32)
                assert row["criterion"]["maximum"] == (1 if guided else 24)
            else:
                assert row["covers"]["items"]["maximum"] == (1 if guided else 24)
        control = (
            invoke("review", dict(verdict="PASS", basis="Signed row", issues=[]))
            if (names == ["review"])
            else invoke(
                "finish",
                dict(claims=[dict(kind="fact", text="Signed", refs=["p1"], covers=[1])]),
            )
        )
        return httpx.Response(200, json=envelope(control))

    def provider(count):
        return DeepSeek(
            tmp_path, run=1, max_requests=count, transport=httpx.MockTransport(send)
        )

    p = provider(100)
    rt = ReliableRuntime(
        p, (), store=Local(), scope="host", operator="one", revision="1", authorize=lambda: "v1"
    )
    task = Task(
        "inspect",
        "check",
        (),
        initial=(Item("p1", "Signed"),),
        review=ReviewPolicy(objective="check", criteria=("Read the row",), guided=guided),
    )
    limits = Limits(
        input_micros=2,
        output_micros=8,
        call_tokens=1_051_000,
        max_cost_micros=3_000_000,
        tokens=3_000_000,
    )
    rid = await rt.submit((task,), limits=limits)
    status = await rt.recover(rid)
    assert status["status"] == "completed" and p.slots == [1, 2]
    assert status["budget"]["cost_micros"] == 880
    assert seen == [["finish", "insufficient", "ask_human"], ["review"]]
    with pytest.raises(ModelError, match="budget"):
        await provider(30).generate(TURN)
    assert len(seen) == 2
    for invalid in (0, 101, True):
        with pytest.raises(ModelError, match="configuration"):
            provider(invalid)


@pytest.mark.parametrize("role", ["runtime_candidate", "runtime_review"])
@pytest.mark.parametrize("refs", [[], ["receipt.group", "invoice"]])
def test_guidance_bounds_are_local_and_do_not_mint_nested_references(role, refs):
    snapshot = dict(
        tools=[],
        items=[dict(ref=k, summary="see line #43") for k in refs],
        review=dict(guided=True, criteria=["one", "two"], candidate=None),
    )
    request = replace(TURN, name=role, data=encode(snapshot))
    body = runtime_adapters._body(request)
    assert len(encode(body).encode()) == DeepSeek.input_size(request)
    assert "#43" not in encode(body["tools"])
    review = role == "runtime_review"
    for native in body["tools"]:
        schema = native["function"]["parameters"]["properties"]
        if native["function"]["name"] == "ask_human":
            continue
        row = schema["issues" if review else "claims"]["items"]["properties"]
        assert row["refs"]["items"]["enum"] == refs if refs else row["refs"]["maxItems"] == 0
        if review:
            assert row["claim"]["maximum"] == 0
            assert row["criterion"]["maximum"] == 2
        else:
            assert row["covers"]["items"]["maximum"] == 2
    assert "receipt.group" not in encode(runtime_adapters._body(TURN))
