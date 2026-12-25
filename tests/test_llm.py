"""Offline wire-format, metering, classification and bounded retry contracts."""

import asyncio
import json
from io import StringIO

import httpx
import pytest
from pydantic import SecretStr

from agentx._evidence_example import scripted
from agentx.config import Settings
from agentx.evidence.prompts import ASSESS, EXTRACT
from agentx.evidence.store import memory_journal
from agentx.evidence_demo import run_demo
from agentx.llm import Limits, ModelError, Reply, Request, Session, decode, encode
from agentx.observability import MemoryExporter, Observability
from agentx.openai_responses import OpenAIResponses

pytestmark = pytest.mark.asyncio

CANARY = "private-synthetic-sentinel"


def payload(text='{"items":[]}'):
    return {
        "status": "completed",
        "model": "demo-model-2",
        "usage": {"input_tokens": 37, "output_tokens": 12, "total_tokens": 49},
        "output": [
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            },
        ],
    }


def adapter(handler):
    return OpenAIResponses("demo", SecretStr(CANARY), transport=httpx.MockTransport(handler))


def session(model, limits=None):
    log = []

    async def record(a):
        log.append(a)

    return Session(model, Observability(), limits or Limits(), record), log


async def request(client, check=lambda result: None, authorize=lambda: None):
    return await client.complete(EXTRACT, {"data": CANARY}, ("p",), authorize, check)


async def test_offline_responses_transport_runs_both_real_prompts_can_disagree_with_fake(
    monkeypatch, caplog, capsys
):
    seen = []

    def wire(req):
        assert str(req.url) == "https://api.openai.com/v1/responses" and req.method == "POST"
        assert req.headers["authorization"] == f"Bearer {CANARY}"
        body = decode(req.content.decode())
        assert "tools" not in body and body["store"] is False
        assert body["max_output_tokens"] == 6000
        fmt = body["text"]["format"]
        assert fmt["strict"] is True and fmt["type"] == "json_schema"
        schema = fmt["schema"]
        assert schema["type"] == "object"
        for obj in [schema, *schema["$defs"].values()]:
            if obj.get("type") == "object":
                assert set(obj["required"]) == obj["properties"].keys()
                assert obj["additionalProperties"] is False
        (message,) = body["input"]
        assert message["role"] == "user" and "本段未入选" not in message["content"]
        prompt = EXTRACT if fmt["name"] == EXTRACT.name else ASSESS
        assert body["instructions"] == prompt.instructions
        data = decode(message["content"])
        seen.append(prompt.name)
        assert "青岚包装" in message["content"] and "青岚包装" not in body["instructions"]
        simulated = scripted(Request(fmt["name"], "", message["content"], schema, 6000))
        if prompt is EXTRACT:
            assert "hypotheses" not in data and "previous" not in data
            assert not {"wire", "inventory", "unused"} & {x["ref"] for x in data["passages"]}
        else:
            assert [h["id"] for h in data["hypotheses"]] == ["H1", "H2"]
            if data["previous"]:
                assert {x["evidence"] for x in data["previous"]} == {"orders", "inventory"}
                assert all(x["version"] == 1 for x in data["previous"])
                assert "树脂" not in message["content"]
            for item in simulated["items"]:
                if item["evidence"] == "orders" and item["hypothesis"] == "H1":
                    item.update(
                        direction="oppose", rationale="Demand may have been pulled forward"
                    )
        return httpx.Response(200, json=payload(encode(simulated)))

    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.invalid")
    monkeypatch.setenv("HTTPS_PROXY", "http://unused.invalid")
    stream, sink = StringIO(), MemoryExporter()
    async with (
        memory_journal() as journal,
        Observability(Settings(), stream=stream, exporter=sink) as obs,
    ):
        history = await run_demo(journal, adapter(wire), obs)
    assert seen == [EXTRACT.name, ASSESS.name] * 2
    assert history.latest["orders", "H1"].judgment.direction == "oppose"
    assert "Demand" in history.latest["orders", "H1"].judgment.rationale
    for batch in history.batches:
        for a in batch.attempts:
            assert a.provider == "openai.responses" and a.response_model == "demo-model-2"
            assert (
                a.requested_model == "demo" and a.input_tokens == 37 and a.output_tokens == 12
            )
            assert a.elapsed_ms >= 0 and len(a.input_digest) == 64 and a.context
            assert CANARY not in a.model_dump_json()
    captured = capsys.readouterr()
    diagnostic = (
        stream.getvalue()
        + caplog.text
        + captured.out
        + captured.err
        + str([s.to_json() for s in sink.spans])
    )
    for literal in [CANARY, "青岚包装", "orders", EXTRACT.instructions, "pulled forward"]:
        assert literal not in diagnostic


async def test_real_credentials_are_never_implicit(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", CANARY)
    monkeypatch.delenv("AGENTX_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AGENTX_MODEL", "demo")
    for approval in (False, True):
        with pytest.raises(ModelError, match="configuration"):
            OpenAIResponses.from_env(confirm_paid=approval)
    monkeypatch.setenv("AGENTX_OPENAI_API_KEY", CANARY)
    with pytest.raises(ModelError):
        OpenAIResponses.from_env(confirm_paid=1)
    model = OpenAIResponses.from_env(confirm_paid=True)
    assert CANARY not in repr(model) + repr(model._key)


@pytest.mark.parametrize("status", ["incomplete", "refusal", "tool", "malformed", "mixed"])
async def test_refusals_and_incomplete_outputs_do_not_trigger_repair(status):
    body = payload()
    content = body["output"][-1]["content"]
    if status == "incomplete":
        body.update(status="incomplete", output=[])
    if status == "refusal":
        content[0] = {"type": "refusal", "refusal": CANARY}
    if status == "tool":
        body["output"].append({"type": "function_call", "name": "buy", "arguments": CANARY})
    if status == "malformed":
        body["output"] = []
    if status == "mixed":
        content.append({"type": "refusal", "refusal": CANARY})
    client, records = session(adapter(lambda req: httpx.Response(200, json=body)))
    with pytest.raises(
        ModelError, match=status if status in {"refusal", "incomplete"} else "response"
    ):
        await request(client)
    assert len(records) == 2 and records[0].outcome == "pending"
    assert records[-1].response_model == "demo-model-2"
    assert (records[-1].input_tokens, records[-1].output_tokens) == (37, 12)
    assert client.remaining == client.limits.tokens - 49
    assert all(CANARY not in a.model_dump_json() for a in records)


@pytest.mark.parametrize(
    "bad",
    [
        {"input_tokens": 1, "output_tokens": 0, "total_tokens": True},
        {"input_tokens": True, "output_tokens": 0, "total_tokens": 1},
        {"input_tokens": 1, "output_tokens": -1, "total_tokens": 0},
        {"input_tokens": 1, "output_tokens": 1, "total_tokens": 3},
        {"input_tokens": 0},
    ],
)
async def test_malformed_usage_is_not_settled(bad):
    client, records = session(
        adapter(lambda req: httpx.Response(200, json=payload() | {"usage": bad}))
    )
    with pytest.raises(ModelError, match="response"):
        await request(client)
    assert len(records) == 2 and records[-1].input_tokens is None
    assert client.remaining == client.limits.tokens - records[0].reserved


async def test_unknown_usage_keeps_reservation_with_no_automatic_repair():
    for valid in (True, False):
        body = payload() if valid else payload('{"malformed":1}')
        body.pop("usage")
        client, records = session(
            adapter(lambda req, response=body: httpx.Response(200, json=response))
        )
        if valid:
            assert not (await request(client)).items
        else:
            with pytest.raises(ModelError, match="invalid_output"):
                await request(client)
        assert len(records) == 2 and records[-1].input_tokens is None
        assert client.remaining == client.limits.tokens - records[0].reserved


@pytest.mark.parametrize(
    ("cfg", "reason"),
    [
        (Limits(input_bytes=1), "context"),
        (Limits(tokens=100), "budget"),
        (Limits(output_tokens=16), "overspend"),
    ],
)
async def test_limit_before_send_and_after_settlement(cfg, reason):
    body = payload() | {"usage": {"input_tokens": 1, "output_tokens": 17}}
    client, records = session(adapter(lambda req: httpx.Response(200, json=body)), cfg)
    with pytest.raises(ModelError, match=reason):
        await request(client)
    if reason == "overspend":
        assert client.remaining == 0 and records[-1].output_tokens == 17
    else:
        assert not records


@pytest.mark.parametrize(
    "text",
    [
        '{"items":false}',
        '{"items":[],"items":[]}',
        '{"items":[],"a":NaN}',
        '{"items":[],"a":1e900}',
        "null",
        "[",
        '{"items":[],"extra":"not-allowed"}',
        '{"items":["\\ud800"]}',
        "{" * 2000,
        "x" * 131073,
    ],
)
async def test_invalid_output_has_one_bounded_sanitized_correction(text):
    seen = []

    def mock(req):
        body = json.loads(req.content)
        seen.append(body["instructions"])
        return httpx.Response(200, json=payload(text) if len(seen) == 1 else payload())

    client, records = session(adapter(mock))
    assert not (await request(client)).items
    assert len(seen) == 2 and "Schema" in seen[1]
    assert seen[1].startswith(seen[0]) and "not-allowed" not in seen[1]
    assert [a.outcome for a in records] == ["pending", "invalid_output", "pending", "accepted"]
    assert records[-1].retry_of == records[0].call_id
    assert records[0].input_digest != records[-1].input_digest
    assert client.remaining == client.limits.tokens - 98


@pytest.mark.parametrize("status", [302, 401, 403, 429, 500])
async def test_only_rate_limit_is_http_retryable(status):
    def wire(req):
        return httpx.Response(status, headers={"Location": "https://unused.invalid"})

    client, records = session(adapter(wire))
    with pytest.raises(ModelError, match="rate_limited" if status == 429 else "transport"):
        await request(client)
    assert len(records) == (4 if status == 429 else 2)


async def test_hard_call_limit_is_shared_by_repair():
    client, records = session(
        adapter(lambda req: httpx.Response(200, json=payload("{}"))), Limits(max_calls=1)
    )
    with pytest.raises(ModelError, match="budget"):
        await request(client)
    assert len(records) == 2


@pytest.mark.parametrize("cancel", [False, True])
async def test_timeout_and_cancel_capture_unknown_usage_and_do_not_retry(cancel):
    started = asyncio.Event()

    async def wire(req):
        started.set()
        await asyncio.Event().wait()

    client, records = session(adapter(wire), Limits(timeout_s=5 if cancel else 0.02))
    task = asyncio.create_task(request(client))
    await asyncio.wait_for(started.wait(), 1)
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else ModelError):
        await task
    assert [a.outcome for a in records] == ["pending", "cancelled" if cancel else "timeout"]
    assert client.remaining == client.limits.tokens - records[-1].reserved


async def test_connect_error_can_retry_but_an_unknown_delivery_cannot():
    for cls, total in ((httpx.ConnectError, 2), (httpx.ReadError, 1), (RuntimeError, 1)):

        def wire(req, error=cls):
            raise error(CANARY)

        client, records = session(adapter(wire))
        with pytest.raises(ModelError) as raised:
            await request(client)
        assert len(records) == total * 2
        assert CANARY not in str(raised.value)


async def test_if_authorization_changes_while_saving_intent_do_not_send():
    sent = False

    class Model:
        name = model = "example"

        async def generate(self, req):
            nonlocal sent
            sent = True
            return Reply("{}", "example", 1, 1)

    client, rows = session(Model())

    def guard():
        if rows:
            raise PermissionError

    with pytest.raises(PermissionError):
        await request(client, authorize=guard)
    assert [a.outcome for a in rows] == ["pending", "denied"] and not sent


@pytest.mark.parametrize("details", [{"reason": "max_output_tokens"}, {}, "unexpected", False])
async def test_conflicting_completion_status_is_never_accepted_or_repaired(details):
    body = payload() | {"incomplete_details": details}
    client, records = session(adapter(lambda req: httpx.Response(200, json=body)))
    with pytest.raises(ModelError, match="response"):
        await request(client)
    assert [r.outcome for r in records] == ["pending", "response"]
    assert records[-1].response_model == "demo-model-2"
    assert (records[-1].input_tokens, records[-1].output_tokens) == (37, 12)
    assert client.remaining == client.limits.tokens - 49


@pytest.mark.parametrize("bad", [101, "invalid model", None])
async def test_bad_http_model_identity_cannot_hide_valid_usage(bad):
    body = payload() | {"model": bad}
    client, records = session(adapter(lambda req: httpx.Response(200, json=body)))
    with pytest.raises(ModelError, match="response"):
        await request(client)
    assert [r.outcome for r in records] == ["pending", "response"]
    assert records[-1].response_model is None
    assert (records[-1].input_tokens, records[-1].output_tokens) == (37, 12)
    assert client.remaining == client.limits.tokens - 49
