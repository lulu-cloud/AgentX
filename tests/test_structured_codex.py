"""Only synthetic protocol examples. The subprocess boundary is replaced in these tests."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from agentx import codex_cli
from agentx.llm import ModelError, Request, decode, encode
from agentx.runtime.contracts import parse_action
from agentx.runtime.critic import Draft, Verdict
from agentx.runtime_adapters import RuntimeCodex, _body
from agentx.structured_codex import CodexTrial, StructuredCodex, translate, wire_request

EXE = Path(sys.executable)
MODEL = "gpt-sample"
CLAIM = dict(kind="fact", text="Two cartons arrived", refs=["doc"], covers=[1], reads=[])
PASS = dict(verdict="PASS", basis="The signed waybill agrees", issues=[])
DRAFT = dict(action="finish", claims=[CLAIM], calls=[], question="", options=[], reason="")


def turn(review=True, guided=True, tools=None):
    return Request(
        "runtime_review" if review else "runtime_candidate",
        "Use just the supplied waybill.",
        encode(
            dict(
                items=[dict(ref="doc", summary="waybill: two cartons")],
                tools=tools or [],
                review=dict(
                    guided=guided, criteria=["count", "location"], candidate={"claims": [CLAIM]}
                ),
            )
        ),
        {},
        512,
    )


def strict(schema):
    assert "default" not in schema
    if schema.get("type") == "object":
        assert schema["additionalProperties"] is False
        assert set(schema["properties"]) == set(schema["required"])
        for s in schema["properties"].values():
            strict(s)
    if schema.get("type") == "array":
        strict(schema["items"])


@pytest.mark.parametrize("guided", [True, False])
@pytest.mark.parametrize("review", [True, False])
def test_protocol_reuses_semantics_and_local_guidance_only(guided, review):
    r = turn(review, guided)
    original = encode(r.schema)
    w = wire_request(r)
    strict(w.schema)
    assert encode(r.schema) == original
    assert StructuredCodex.input_size(r) == RuntimeCodex.input_size(w)
    assert w.instructions.startswith(r.instructions) and w.output_tokens == r.output_tokens
    body = _body(r)
    assert body["messages"][1]["content"] == r.data == w.data
    target = "review" if review else "finish"
    native = next(
        t["function"]["parameters"] for t in body["tools"] if t["function"]["name"] == target
    )
    name = "issues" if review else "claims"
    inner = w.schema["properties"][name]["items"]["properties"]
    baseline = native["properties"][name]["items"]["properties"]
    for key in inner:
        assert inner[key] == {k: v for k, v in baseline[key].items() if k != "default"}
    assert inner["refs"]["items"].get("enum") == (["doc"] if guided else None)
    if review:
        assert inner["claim"]["maximum"] == (1 if guided else 32)
        assert inner["criterion"]["maximum"] == (2 if guided else 24)
    else:
        assert inner["covers"]["items"]["maximum"] == (2 if guided else 24)
        assert "tools" not in w.schema["properties"]["action"]["enum"]


@pytest.mark.parametrize("name", ["finish", "insufficient"])
def test_refs_come_from_validated_claims(name):
    action = translate(turn(False), encode(dict(DRAFT, action=name)))
    assert action["action"] == name and action["refs"] == ["doc"]
    assert Draft.model_validate(decode(action["answer"])).refs() == ["doc"]


def test_only_propose_reads_or_ask():
    r = turn(
        False,
        tools=[dict(name="lookup", description="read receipt", parameters={"type": "object"})],
    )
    call = {"name": "lookup", "arguments": encode({"page": 2})}
    props = wire_request(r).schema["properties"]
    assert props["calls"]["items"]["properties"]["name"]["enum"] == ["lookup"]
    value = dict(DRAFT, action="tools", claims=[], calls=[call])
    assert translate(r, encode(value))["calls"] == [call]
    q = dict(
        DRAFT,
        action="ask_human",
        claims=[],
        question="Which store?",
        reason="Several locations",
    )
    assert translate(r, encode(q))["question"] == "Which store?"
    with pytest.raises(ModelError):
        wire_request(replace(r, name="runtime_review"))
    with pytest.raises(ModelError):
        wire_request(replace(r, name="runtime_decide"))


@pytest.mark.parametrize(
    "invalid",
    [
        dict(DRAFT, action="tools"),
        dict(DRAFT, reason="also ask"),
        dict(DRAFT, claims=[]),
        dict(DRAFT, refs=["other"]),
        dict(DRAFT, claims=[dict(CLAIM, covers=[0])]),
        dict(DRAFT, claims=[dict(CLAIM, refs=["dup", "dup"])]),
        dict(DRAFT, action="delegate", claims=[]),
    ],
)
def test_reject_mixed_or_spoofed_actions(invalid):
    with pytest.raises(ValueError):
        translate(turn(False), encode(invalid))


def test_verdict_issue_and_anchor():
    issue = dict(
        code="MISSING",
        criterion=2,
        claim=0,
        refs=["doc"],
        reason="Missing address",
        suggestion="Identify the receiving store",
        anchor="",
    )
    value = dict(PASS, verdict="NEED_REVISION", issues=[issue])
    action = translate(turn(), encode(value))
    assert Verdict.model_validate(decode(action["answer"])).issues[0].criterion == 2
    with pytest.raises(ValueError):
        translate(turn(), encode(dict(value, verdict="PASS")))
    with pytest.raises(ValueError):
        translate(turn(), encode(dict(value, issues=[dict(issue, criterion=0)])))


@pytest.mark.parametrize("k", [0, False, 61, 1.5])
def test_no_unbounded_allowance(tmp_path, k):
    with pytest.raises(ModelError):
        CodexTrial(tmp_path.resolve(), MODEL, k)


def test_explicit_private_activation_and_process_slots(tmp_path):
    trial = CodexTrial(tmp_path.resolve() / "trial", MODEL)
    assert trial.launches == RuntimeCodex.slot_limit == 20
    with pytest.raises(ModelError):
        StructuredCodex(EXE, trial, run=1)
    trial.enable()
    with pytest.raises(FileExistsError):
        trial.enable()
    with pytest.raises(ModelError):
        replace(trial, model="gpt-other").verify()
    with pytest.raises(ModelError):
        replace(trial, launches=21).verify()
    with (
        trial.permit(),
        trial.permit(),
        pytest.raises(ModelError, match="budget"),
        trial.permit(),
    ):
        pytest.fail()
    with trial.permit():
        pass
    trial.directory.rename(trial.directory.with_name("old"))
    trial.directory.mkdir(mode=0o700)
    with pytest.raises(ModelError):
        trial.verify()


def stub(monkeypatch, answer, model=None, item_type="agent_message", extra=None):
    async def invoke(argv, cwd, payload, diagnostic):
        assert not list(cwd.iterdir()) and argv[-1] == "-"
        assert argv[argv.index("--model") + 1] == MODEL
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert argv[argv.index("--web-search") + 1] == "disabled"
        assert {
            "--no-daemon",
            "--ephemeral",
            "--no-read-memories",
            "--no-subagents",
            "--ignore-user-config",
            "mcp_servers={}",
            "--json",
        } <= set(argv)
        disabled = {argv[i + 1] for i, x in enumerate(argv) if x == "--disable"}
        assert {
            "shell_tool",
            "code_mode",
            "apps",
            "plugins",
            "hooks",
            "in_app_browser",
            "goals",
            "js_repl",
            "tool_search",
        } <= disabled
        schema = Path(argv[argv.index("--output-schema") + 1])
        strict(decode(schema.read_text()))  # noqa: ASYNC240 - tiny local test fixture
        assert payload.count(b"\nDATA\n") == 1
        diagnostic.update(exit_code=0)
        events = [
            {"type": "thread.started"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": item_type, "text": encode(answer)}},
            {"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 7}},
        ]
        if extra:
            events.insert(2, extra)
        if model is not None:
            events[1]["model"] = model
        return "\n".join(map(encode, events)).encode(), b""

    monkeypatch.setattr(codex_cli, "_invoke", invoke)


@pytest.mark.asyncio
@pytest.mark.parametrize("review", [True, False])
@pytest.mark.parametrize("reported", [None, MODEL])
async def test_shared_archive_across_runs_and_raw_receipt(
    tmp_path, monkeypatch, review, reported
):
    raw = PASS if review else DRAFT
    stub(monkeypatch, raw, reported)
    trial = CodexTrial(tmp_path.resolve(), MODEL, 1)
    trial.enable()
    r = turn(review)
    client = StructuredCodex(EXE, trial, run=1)
    reply = await client.generate(r)
    assert reply.status == "completed" and reply.model == reported
    assert parse_action(reply.text).action == "finish"
    slot = trial.directory / "001"
    assert decode((slot / "request.json").read_text())["data"] == decode(r.data)
    assert decode((slot / "response.json").read_text())["text"] == encode(raw)
    assert decode((slot / "status.json").read_text())["reported_model"] == reported
    with pytest.raises(ModelError, match="budget"):
        await StructuredCodex(EXE, replace(trial), run=2).generate(r)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw,model,item",
    [
        (PASS, "gpt-other", "agent_message"),
        (dict(PASS, verdict="NEED_REVISION"), None, "agent_message"),
        (PASS, MODEL, "command_execution"),
    ],
)
async def test_rejected_but_metered_and_closed(tmp_path, monkeypatch, raw, model, item):
    trial = CodexTrial(tmp_path.resolve(), MODEL, 60)
    trial.enable()
    client = StructuredCodex(EXE, trial, run=1)
    stub(monkeypatch, raw, model, item)
    reply = await client.generate(turn())
    assert reply.status == "response" and reply.text == "" and reply.output_tokens == 7
    assert client.slots == [1]
    (trial.directory.parent / "closed.json").touch()
    with pytest.raises(ModelError):
        await client.generate(turn())
    assert client.slots == [1]


def test_subscription_cannot_silently_use_single_meter(tmp_path):
    from agentx.runtime import ReliableRuntime, Route, Runtime

    trial = CodexTrial(tmp_path.resolve(), MODEL, 1)
    trial.enable()
    client = StructuredCodex(EXE, trial, run=1)
    with pytest.raises(ValueError, match="subscription route"):
        Runtime(client, ())
    with pytest.raises(ValueError, match="subscription route"):
        ReliableRuntime(
            client,
            (),
            store=None,
            scope="test",
            operator="test",
            revision="local",
            authorize=lambda: "scope",
        )
    with pytest.raises(ValueError, match="subscription route"):
        Route(client).destination()
    assert Route(client, subscription=True).destination().subscription
    assert client.slots == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [MODEL, None])
@pytest.mark.parametrize("nested", [True, False])
async def test_contradictory_commentary_is_not_missing_metadata(
    tmp_path, monkeypatch, reported, nested
):
    event = dict(type="item.completed", item=dict(type="agent_message", phase="commentary"))
    (event["item"] if nested else event)["model"] = "gpt-other"
    stub(monkeypatch, PASS, reported, extra=event)
    trial = CodexTrial(tmp_path.resolve(), MODEL, 1)
    trial.enable()
    reply = await StructuredCodex(EXE, trial, run=1).generate(turn())
    assert reply.status == "response" and reply.text == "" and reply.output_tokens == 7
    status = decode((trial.directory / "001/status.json").read_text())
    assert status["failure"] == "ambiguous_model" and status["reported_model"] is None


def test_abandoned_lane_is_occupied_after_host_exit(tmp_path):
    trial = CodexTrial(tmp_path.resolve(), MODEL, 2)
    trial.enable()
    lane = trial.directory.parent / "process-0.active"
    lane.touch()
    with trial.permit():
        with pytest.raises(ModelError, match="budget"), replace(trial).permit():
            pytest.fail()
    assert lane.exists() and not lane.with_name("process-1.active").exists()


def test_protocol_defaults_are_not_silently_filled_in():
    partial = {k: v for k, v in CLAIM.items() if k != "reads"}
    with pytest.raises(ValueError, match="structured field"):
        translate(turn(False), encode(dict(DRAFT, claims=[partial])))
    issue = dict(
        code="MISSING",
        criterion=2,
        claim=0,
        refs=["doc"],
        reason="Missing address",
        suggestion="Name the store",
    )
    with pytest.raises(ValueError, match="structured field"):
        translate(turn(), encode(dict(PASS, verdict="NEED_REVISION", issues=[issue])))
