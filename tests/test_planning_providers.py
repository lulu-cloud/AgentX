"""Synthetic receipts only. Both the HTTP and subprocess boundaries are replaced."""

import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

from agentx import codex_cli, runtime_adapters
from agentx.llm import ModelError, decode, encode
from agentx.runtime.budget import Ledger
from agentx.runtime.contracts import Limits, Tool
from agentx.runtime.planning.context import PlanningContext, build_request
from agentx.runtime.planning.validation import InvalidPlan, Validator
from agentx.runtime_adapters import DeepSeek, _body
from agentx.structured_codex import CodexTrial, StructuredCodex, wire_request

RAW = '  {"route": "PLANNED_TASK", "reason":"多处待查","task":null,"question":"","answer":""} '


class Parameters(BaseModel):
    row: int


async def unavailable(_):
    pytest.fail("the model transport cannot call the investigation tool")


def request_for(role):
    ctx = PlanningContext(
        objective="复核表中差额",
        data_cutoff="2024-01-03",
        tools=(Tool("lookup", "Read one row", Parameters, unavailable),),
    )
    limits = Limits()
    budget = Ledger(limits).snapshot()
    return build_request(role, ctx, limits, budget), Validator(ctx, limits, budget)


def strict(schema):
    assert not schema.keys() & {"default", "$defs", "$ref"}
    if schema.get("type") == "object":
        assert schema["additionalProperties"] is False
        assert set(schema["properties"]) == set(schema["required"])
        for field in schema["properties"].values():
            strict(field)
    if schema.get("type") == "array":
        strict(schema["items"])
    for branch in schema.get("anyOf", []):
        strict(branch)


@pytest.mark.parametrize("role", ["router", "planner"])
def test_only_one_proposal_schema_and_no_business_tool(role):
    req, _ = request_for(role)
    wire = wire_request(req)
    native = _body(req)
    assert wire.data == req.data == native["messages"][1]["content"]
    snapshot = decode(req.data)
    assert snapshot["tools"] == []
    assert [row["name"] for row in snapshot["catalog"]] == ["lookup"]
    (proposal,) = native["tools"]
    assert proposal["function"]["name"] == req.name
    assert native["tool_choice"] == "required"
    assert native["thinking"] == {"type": "disabled"}
    assert wire.schema == proposal["function"]["parameters"]
    strict(wire.schema)
    assert "action" not in wire.schema["properties"]
    assert DeepSeek.input_size(req) == len(encode(native).encode())
    assert StructuredCodex.input_size(req) > len(req.data.encode())
    for wrong in (
        replace(req, data=encode(dict(snapshot, tools=snapshot["catalog"]))),
        replace(req, schema={"type": "object"}),
    ):
        for convert in (_body, wire_request):
            with pytest.raises(ModelError, match="configuration"):
                convert(wrong)


def native_call(name, arguments):
    return dict(id="one", type="function", function=dict(name=name, arguments=arguments))


def provider(monkeypatch, root, calls):
    # Never consult the operator's process settings.
    fake = {
        "AGENTX_DEEPSEEK_MAX_CNY": "10",
        "AGENTX_DEEPSEEK_ENABLED": "1",
        "AGENTX_DEEPSEEK_MODEL": "deepseek-flash",
        "DEEPSEEK_API_KEY": "synthetic-only",
    }
    mock = SimpleNamespace(getenv=fake.get, open=os.open, O_NOFOLLOW=os.O_NOFOLLOW)
    monkeypatch.setattr(runtime_adapters, "os", mock)

    def send(_):
        message = dict(
            role="assistant", tool_calls=calls, content=None, reasoning_content="discard-this"
        )
        return httpx.Response(
            200,
            json=dict(
                object="chat.completion",
                model="deepseek-flash",
                choices=[dict(index=0, finish_reason="tool_calls", message=message)],
                usage=dict(prompt_tokens=27, completion_tokens=12, total_tokens=39),
            ),
        )

    return DeepSeek(root, run=11, transport=httpx.MockTransport(send), max_requests=1)


def read(path):
    return decode(path.read_text())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,text", [("router", RAW), ("planner", '{"tasks":'), ("router", "")]
)
async def test_exact_native_parameters_and_metered_invalid_json(
    monkeypatch, tmp_path, role, text
):
    req, v = request_for(role)
    client = provider(monkeypatch, tmp_path, [native_call(req.name, text)])
    reply = await client.generate(req)
    assert reply.text == text and reply.status == "completed"
    assert (reply.input_tokens, reply.output_tokens) == (27, 12)
    archived = read(client.directory / "001" / "response.json")
    assert archived["text"] == text == archived["tool_calls"][0]["arguments"]
    assert "discard-this" not in encode(archived)
    if text == RAW:
        assert v.route(reply.text).route == "PLANNED_TASK"
    else:
        with pytest.raises(InvalidPlan, match="invalid_json"):
            (v.route if role == "router" else v.plan)(reply.text)
    with pytest.raises(ModelError, match="budget"):
        await client.generate(req)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "names",
    [[], ["lookup"], ["runtime_route"], ["runtime_plan", "runtime_plan"], ["finish"]],
)
async def test_invalid_native_envelope_remains_a_metered_failure(monkeypatch, tmp_path, names):
    req, _ = request_for("planner")
    client = provider(monkeypatch, tmp_path, [native_call(name, RAW) for name in names])
    reply = await client.generate(req)
    assert reply.status == "response" and reply.text == ""
    assert (reply.input_tokens, reply.output_tokens) == (27, 12)
    assert client.slots == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,text,item",
    [
        ("router", RAW, "agent_message"),
        ("planner", '{"tasks":', "agent_message"),
        ("planner", "{}", "command_execution"),
    ],
)
async def test_cli_no_tools_exact_json_or_metered_rejection(
    tmp_path, monkeypatch, role, text, item
):
    req, v = request_for(role)
    trial = CodexTrial(tmp_path.resolve() / "trial", "gpt-synthetic", 1)
    trial.enable()

    async def invoke(argv, cwd, payload, diagnostic):
        assert not list(cwd.iterdir())
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert argv[argv.index("--web-search") + 1] == "disabled"
        assert {"--no-subagents", "--no-read-memories", "mcp_servers={}"} <= set(argv)
        disabled = {argv[i + 1] for i, key in enumerate(argv) if key == "--disable"}
        assert {"shell_tool", "code_mode", "apps", "plugins", "tool_search"} <= disabled
        assert payload.decode().endswith("\nDATA\n" + req.data + "\n")
        diagnostic.update(exit_code=0)
        events = [
            {"type": "thread.started"},
            {"type": "turn.started", "model": trial.model},
            {"type": "item.completed", "item": {"type": item, "text": text}},
            {"type": "turn.completed", "usage": {"input_tokens": 23, "output_tokens": 7}},
        ]
        return "\n".join(map(encode, events)).encode(), b""

    monkeypatch.setattr(codex_cli, "_invoke", invoke)
    client = StructuredCodex(Path(sys.executable), trial, run=22)
    reply = await client.generate(req)
    assert (reply.input_tokens, reply.output_tokens) == (23, 7)
    if item == "agent_message":
        assert reply.status == "completed" and reply.text == text
        if role == "router":
            assert v.route(reply.text).route == "PLANNED_TASK"
        else:
            with pytest.raises(InvalidPlan, match="invalid_json"):
                v.plan(reply.text)
    else:
        assert reply.status != "completed" and reply.text == ""
    with pytest.raises(ModelError, match="budget"):
        await client.generate(req)
