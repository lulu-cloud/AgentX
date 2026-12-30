"""Explicit, local Phase 5A experiment providers.

Each generate() is one proposal. No command, service tool, transcript or retry is
delegated to the model. The host must use the same private root across runs and
authorize both sharing and retaining every snapshot. This archive is NOT a log.
"""

import asyncio
import fcntl
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import SecretStr

from agentx._archive import claim, preserve, private_dir
from agentx.codex_cli import _POLICY, CodexCLI
from agentx.llm import ModelError, Reply, Request, decode, encode
from agentx.runtime import Limits
from agentx.runtime.critic import Draft, Verdict
from agentx.runtime.planning.contracts import OUTPUTS

_URL = "https://api.deepseek.com/chat/completions"
_FLASH = "deepseek-flash"
# See https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
# Reviewed 2026-12-29. Peak, cache miss, integer micro-CNY per token.
_FLASH_NAMES = (
    _FLASH,
    "DeepSeek-V4.1-Flash-1214",
    "deepseek-v4-flash",
    "deepseek-v4-flash-vision-exp",
)
FLASH_INPUT_LIMIT = 1_048_576
_INPUT = 2
_OUTPUT = 8
_CONTROL = {
    "finish": ("给出有材料支撑的候选结果和引用标识。", ("answer", "refs")),
    "insufficient": ("证据不足，说明缺口和可用依据。", ("answer", "refs")),
    "ask_human": ("向用户澄清，说明问题、可选项和理由。", ("question", "options", "reason")),
}
_NATIVE = """
本次通过原生函数提出动作。只提交函数请求，不输出其他文字。
tools 动作直接请求 1 到 8 个业务函数，用对象传参。仅由宿主授权和执行。
其他动作只请求一个同名函数。refs 只能选已提供的 ref。不要混合两类动作。
"""


def _root(root: Path, provider: str, run: int, invocation: int) -> Path:
    if not all(type(i) is int and 0 < i < 1 << 63 for i in (run, invocation)):
        raise ModelError("configuration")
    return private_dir(private_dir(root) / provider)


class RuntimeCodex(CodexCLI):
    """One isolated, schema-only text turn per slot. CLI has no hard output-token flag."""

    name = "runtime-codex-v1"
    slot_limit = 20

    @staticmethod
    def input_size(request: Request) -> int:
        """AgentX-controlled stdin, schema file and policy. CLI internals are opaque."""
        stdin = request.instructions + "\nDATA\n" + request.data + "\n"
        return len((stdin + encode(request.schema) + "\n" + _POLICY).encode())

    @staticmethod
    def validate_limits(limits: Limits) -> None:
        # Subscription receipts give no CNY rate. Do not accept a promise to
        # enforce a currency cap for this provider, even a zero cap.
        if limits.max_cost_micros is not None or limits.input_micros or limits.output_micros:
            raise ModelError("configuration")

    def __init__(self, executable: Path, root: Path, *, run: int, invocation: int = 1):
        super().__init__(
            executable,
            "gpt-6.2-sol",
            _root(root, "codex", run, invocation),
            research=run,
            run=run,
            invocation=invocation,
        )
        # No research identity in the generic application.
        self.identifiers.pop("research")


def flash_reservation(output_tokens: int) -> int:
    """Reserve the entire prompt window plus the explicit generation cap."""
    if type(output_tokens) is not int or not 1 <= output_tokens <= 393_216:
        raise ModelError("configuration")
    return FLASH_INPUT_LIMIT * _INPUT + output_tokens * _OUTPUT


def _settings() -> tuple[int, SecretStr]:
    amt = os.getenv("AGENTX_DEEPSEEK_MAX_CNY", "")
    if (
        os.getenv("AGENTX_DEEPSEEK_ENABLED") != "1"
        or os.getenv("AGENTX_DEEPSEEK_MODEL") != _FLASH
        or not re.fullmatch(r"(?:[0-9]|10)(?:\.[0-9]{1,6})?", amt)
    ):
        raise ModelError("configuration")
    units, _, fraction = amt.partition(".")
    limit = int(units) * 1_000_000 + int(fraction.ljust(6, "0"))
    if not 0 < limit <= 10_000_000:
        raise ModelError("configuration")
    key = SecretStr(os.getenv("DEEPSEEK_API_KEY", ""))
    if not re.fullmatch(r"[-A-Za-z0-9._~+/=]{8,1024}", key.get_secret_value()):
        raise ModelError("configuration")
    return limit, key


def _controls() -> list[dict]:
    string = {"type": "string"}
    strings = {"type": "array", "items": string}
    return [
        dict(
            name=name,
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    k: strings if k in ("options", "refs") else string for k in keys
                },
                "additionalProperties": False,
                "required": list(keys),
            },
        )
        for name, (description, keys) in _CONTROL.items()
    ]


def _schema(model):
    # Inline local definitions so the native function is self-contained.
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def expand(node):
        if isinstance(node, list):
            return [expand(v) for v in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return expand(definitions[node["$ref"].split("/")[-1]])
        return {k: expand(v) for k, v in node.items() if k not in ("title", "pattern")}

    return expand(schema)


def _review_schema(model, snapshot):
    """Describe only local identifiers. The provider may ignore all schema hints."""
    schema = _schema(model)
    review = snapshot.get("review")
    if not review or review.get("guided") is not True:
        return schema
    size = len(review["criteria"])
    fields = schema["properties"]
    group = "issues" if model is Verdict else "claims"
    values = fields[group]["items"]["properties"]
    if model is Verdict:
        draft = review.get("candidate")
        values["claim"]["maximum"] = len(draft["claims"]) if draft else 0
        values["criterion"]["maximum"] = size
        fields["verdict"]["description"] = (
            "若通过，issues 必须为空。有待改问题时不要选择 PASS。"
        )
    else:
        values["covers"]["items"]["maximum"] = size
        values["covers"]["maxItems"] = size
    refs = [row["ref"] for row in snapshot["items"]]
    if refs:
        values["refs"]["items"]["enum"] = refs
    else:
        values["refs"]["maxItems"] = 0
    return schema


def _planning_schema(request: Request, snapshot: dict) -> dict:
    """The catalog is descriptive data. No executable business function may be exposed."""
    model = OUTPUTS[request.name]
    if snapshot.get("tools") != [] or request.schema != model.model_json_schema():
        raise ModelError("configuration")
    return _schema(model)


def _body(request: Request) -> dict:
    # A fresh snapshot uses no orphaned native call IDs. Move schemas to the
    # real tools field and retain policy/version/output metadata in the snapshot.
    snapshot = decode(request.data)
    tools = snapshot["tools"]
    if type(tools) is not list or len(tools) > 125:
        raise ModelError("configuration")
    funcs = _controls()
    native = _NATIVE
    if request.name in OUTPUTS:
        native = f"\n本次只调用唯一的 {request.name} 函数填写字段，不输出文本或请求其他操作。"
        funcs = [
            dict(
                name=request.name,
                description="提交一次结构化提议。",
                parameters=_planning_schema(request, snapshot),
            )
        ]
    elif request.name == "runtime_review":
        if tools:
            raise ModelError("configuration")
        native = "\n本次只调用唯一的 review 函数并填写字段，不输出文本或请求其他操作。"
        funcs = [
            dict(
                name="review",
                description="提交一次独立审查意见。",
                parameters=_review_schema(Verdict, snapshot),
            )
        ]
    elif request.name == "runtime_candidate":
        for func in funcs:
            if func["name"] in ("finish", "insufficient"):
                func["parameters"] = _review_schema(Draft, snapshot)
        native += "直接填写 claims 数组，无需给出外层 answer、refs。"
    names = {"tools", *_CONTROL}
    for tool in tools:
        name = tool["name"]
        if (
            not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,63}", name)
            or name.lower().startswith("deepseek_")
            or name in names
            or tool["parameters"].get("type") != "object"
            or type(tool["description"]) is not str
        ):
            raise ModelError("configuration")
        funcs.append(
            dict(
                name=name,
                description=tool.pop("description"),
                parameters=tool.pop("parameters"),
            )
        )
        names.add(name)
    return {
        "model": _FLASH,
        "messages": [
            {"role": "system", "content": request.instructions + native},
            {"role": "user", "content": encode(snapshot)},
        ],
        "tools": [{"type": "function", "function": f} for f in funcs],
        "tool_choice": "required",
        "thinking": {"type": "disabled"},
        "max_tokens": request.output_tokens,
        "stream": False,
    }


def _charge(usage: dict, maximum: int) -> int:
    incoming, outgoing = usage["input_tokens"], usage["output_tokens"]
    if not (
        type(incoming) is int
        and 0 < incoming <= FLASH_INPUT_LIMIT
        and type(outgoing) is int
        and 0 <= outgoing <= maximum
    ):
        raise ModelError("overspend")
    return incoming * _INPUT + outgoing * _OUTPUT


def _prior(slot: Path, cap: int) -> int:
    reservation = decode((slot / "reservation.json").read_text(encoding="utf-8"))
    maximum = reservation["max_tokens"]
    amount = flash_reservation(maximum)
    if reservation["max_micro_cny"] != cap or reservation["reserved_micro_cny"] != amount:
        raise ModelError("budget")
    receipt = slot / "status.json"
    # A crash, timeout or pending request never releases the reservation.
    if not receipt.exists():
        return amount
    status = decode(receipt.read_text(encoding="utf-8"))
    if status["outcome"] == "overspend" or status["unverified_usage"] is not None:
        raise ModelError("budget")
    if status["usage"] is not None:
        amount = _charge(status["usage"], maximum)
    if amount != status["charge_micro_cny"]:
        raise ModelError("budget")
    return amount


def _reserve(directory: Path, cap: int, output_tokens: int, max_requests: int = 30) -> Path:
    """Across concurrent attempts, admit and record an intent before any I/O to a model."""
    amount = flash_reservation(output_tokens)
    with open(directory.parent / "budget.lock", "a", opener=_private) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if type(max_requests) is not int or not 1 <= max_requests <= 100:
            raise ModelError("configuration")
        committed = 0
        for n, slot in enumerate(sorted(directory.iterdir()), 1):
            if slot.name != f"{n:03}" or slot.is_symlink():
                raise ModelError("budget")
            prior = decode((slot / "reservation.json").read_text(encoding="utf-8"))
            if prior.get("max_requests", 30) != max_requests:
                raise ModelError("budget")
            committed += _prior(slot, cap)
        if committed + amount > cap:
            raise ModelError("budget")
        slot = claim(directory, max_requests)
        preserve(
            slot / "reservation.json",
            {
                "reserved_micro_cny": amount,
                "max_requests": max_requests,
                "max_micro_cny": cap,
                "prior_micro_cny": committed,
                "max_tokens": output_tokens,
            },
        )
        return slot


def _private(path: str, flags: int):
    return os.open(path, flags | os.O_NOFOLLOW, 0o600)


def _usage(body: dict, maximum: int) -> dict:
    raw = body["usage"]
    usage = {"input_tokens": raw["prompt_tokens"], "output_tokens": raw["completion_tokens"]}
    if any(type(n) is not int or n < 0 for n in usage.values()) or not usage["input_tokens"]:
        raise ModelError("response")
    if type(raw["total_tokens"]) is not int or raw["total_tokens"] != sum(usage.values()):
        raise ModelError("response")
    _charge(usage, maximum)
    if "prompt_cache_hit_tokens" in raw or "prompt_cache_miss_tokens" in raw:
        hit, miss = raw["prompt_cache_hit_tokens"], raw["prompt_cache_miss_tokens"]
        if (
            any(type(n) is not int or n < 0 for n in (hit, miss))
            or hit + miss != usage["input_tokens"]
        ):
            raise ModelError("response")
        usage["cached_input_tokens"] = hit
    return usage


def _translate(body: dict, role: str = "runtime_decide") -> tuple[dict | str, list[dict]]:
    """Extract only proposed functions. Never copy assistant prose or reasoning."""
    (choice,) = body["choices"]
    finish = choice["finish_reason"]
    if finish in ("length", "aborted", "insufficient_system_resource"):
        raise ModelError("incomplete")
    if finish == "content_filter":
        raise ModelError("refusal")
    message = choice["message"]
    calls = message["tool_calls"]
    if (
        body.get("error") is not None
        or body.get("object") != "chat.completion"
        or type(choice["index"]) is not int
        or choice["index"] != 0
        or finish != "tool_calls"
        or message["role"] != "assistant"
        or message.get("refusal")
        or message.get("server_tool_calls")
        or body["usage"].get("server_tool_use")
        or type(calls) is not list
        or not 1 <= len(calls) <= 8
    ):
        raise ModelError("response")

    action = dict(
        action="tools", calls=[], answer="", refs=[], question="", options=[], reason=""
    )
    ids = set()
    native = []
    for call in calls:
        identity = call["id"]
        function = call["function"]
        name, arguments = function["name"], function["arguments"]
        if (
            call["type"] != "function"
            or type(identity) is not str
            or not identity.strip()
            or identity in ids
            or type(name) is not str
            or type(arguments) is not str
        ):
            raise ModelError("response")
        ids.add(identity)
        native.append({"id": identity, "name": name, "arguments": arguments})
        if role in OUTPUTS:
            if name != role or len(calls) != 1:
                raise ModelError("response")
            # Keep even malformed JSON intact for the Runtime's metered repair policy.
            return arguments, native
        if role == "runtime_review":
            if name != "review" or len(calls) != 1:
                raise ModelError("response")
            action.update(action="finish", answer=arguments)
        elif role == "runtime_candidate" and name in ("finish", "insufficient"):
            if len(calls) != 1:
                raise ModelError("response")
            draft = Draft.model_validate(decode(arguments))
            action.update(action=name, answer=arguments, refs=draft.refs())
        elif name in _CONTROL:
            values = decode(arguments)
            if len(calls) != 1 or set(values) != set(_CONTROL[name][1]):
                raise ModelError("response")
            action.update(action=name, **values)
        else:
            # Leave the exact arguments intact for the common strict parser,
            # authorization, approval and progress checks in the executor.
            action["calls"].append(dict(name=name, arguments=arguments))
    return action, native


class DeepSeek:
    """Opt-in, one native function-call request per turn. No env proxy, fallback or retry."""

    name = "runtime-deepseek-v1"
    model = _FLASH

    @staticmethod
    def input_size(request: Request) -> int:
        """Actual HTTP JSON bytes including native tool definitions, excluding headers."""
        return len(encode(_body(request)).encode())

    def validate_limits(self, limits: Limits) -> None:
        flash_reservation(limits.output_tokens)
        if (
            limits.input_micros != _INPUT
            or limits.output_micros != _OUTPUT
            or limits.max_cost_micros is None
            or limits.max_cost_micros > self.max_micro_cny
            or limits.call_tokens < FLASH_INPUT_LIMIT + limits.output_tokens
        ):
            raise ModelError("configuration")

    def __init__(
        self,
        root: Path,
        *,
        run: int,
        invocation: int = 1,
        transport: httpx.MockTransport | None = None,
        max_requests: int = 30,
    ):
        if type(max_requests) is not int or not 1 <= max_requests <= 100:
            raise ModelError("configuration")
        self._max_requests = max_requests
        self.max_micro_cny, self._key = _settings()
        self._transport = transport
        self.directory = private_dir(_root(root, "deepseek", run, invocation) / "calls")
        self._ids = dict(run=run, invocation=invocation)
        self.slots: list[int] = []

    async def _post(self, wire: bytes) -> dict:
        headers = {
            "Authorization": "Bearer " + self._key.get_secret_value(),
            "Accept-Encoding": "identity",
            "Content-Type": "application/json",
        }
        try:
            async with (
                httpx.AsyncClient(
                    transport=self._transport,
                    trust_env=False,
                    follow_redirects=False,
                    timeout=60,
                ) as client,
                client.stream("POST", _URL, headers=headers, content=wire) as response,
            ):
                if response.status_code == 429:
                    raise ModelError("rate_limited")
                if response.status_code != 200:
                    raise ModelError("transport")
                if response.headers.get("content-encoding", "identity") != "identity":
                    raise ModelError("response")
                payload = bytearray()
                async for piece in response.aiter_bytes(chunk_size=16_384):
                    if len(payload) + len(piece) > 1_048_576:
                        raise ModelError("response")
                    payload.extend(piece)
        except httpx.TimeoutException:
            failure = "timeout"
        except httpx.HTTPError:
            failure = "transport"
        else:
            return decode(payload.decode("utf-8"))
        raise ModelError(failure)

    async def generate(self, request: Request) -> Reply:
        if _settings() != (self.max_micro_cny, self._key):
            raise ModelError("configuration")
        try:
            body = _body(request)
            wire = encode(body).encode()
            if self._key.get_secret_value().encode() in wire:
                raise ModelError("denied")
            slot = _reserve(
                self.directory, self.max_micro_cny, request.output_tokens, self._max_requests
            )
        except ModelError:
            raise
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
            raise ModelError("configuration") from None
        except OSError:
            raise ModelError("budget") from None

        self.slots.append(int(slot.name))
        start = time.monotonic_ns()
        record = dict(
            **self._ids,
            slot=int(slot.name),
            adapter=self.name,
            requested_model=self.model,
            started_at=datetime.now(UTC).isoformat(),
        )
        metered, unverified, reported, outcome = None, None, None, "transport"
        stage = "request_archive"
        try:
            preserve(
                slot / "request.json",
                {**record, "endpoint": _URL, "body": body, "wire_bytes": len(wire)},
            )
            stage = "exchange"
            reply = await self._post(wire)
            stage = "model"
            if self._key.get_secret_value() in encode(reply):
                raise ModelError("denied")
            if reply.get("model") not in _FLASH_NAMES:
                # A well-formed count from an unknown tariff is diagnostic only.
                # Keep the full reservation in both ledgers, discard any proposed action.
                unverified = _usage(reply, request.output_tokens)
                raise ModelError("response")
            reported = reply["model"]
            stage = "usage"
            metered = _usage(reply, request.output_tokens)
            stage = "action"
            action, functions = _translate(reply, request.name)
            text = action if type(action) is str else encode(action)
            if self._key.get_secret_value() in text:
                raise ModelError("denied")
            stage = "response_archive"
            preserve(
                slot / "response.json",
                {
                    "reported_model": reported,
                    "usage": metered,
                    "tool_calls": functions,
                    "text": text,
                },
            )
            outcome = "returned"
            return Reply(text, _FLASH, metered["input_tokens"], metered["output_tokens"])
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except ModelError as error:
            outcome = error.args[0]
        except (ValueError, OverflowError, TypeError, KeyError, AttributeError, RecursionError):
            outcome = "response"
        except Exception:
            outcome = "transport"
        finally:
            charge = (
                _charge(metered, request.output_tokens)
                if metered
                else flash_reservation(request.output_tokens)
            )
            preserve(
                slot / "status.json",
                {
                    **record,
                    "outcome": outcome,
                    "failure_stage": None if outcome == "returned" else stage,
                    "reported_model": reported,
                    "usage": metered,
                    "unverified_usage": unverified,
                    "charge_micro_cny": charge,
                    "elapsed_ms": round((time.monotonic_ns() - start) / 1e6, 3),
                },
            )
        if metered is not None:
            # Reject invalid content *after* settling known usage.
            status = outcome if outcome in ("refusal", "incomplete") else "response"
            return Reply("", _FLASH, metered["input_tokens"], metered["output_tokens"], status)
        raise ModelError(outcome)
