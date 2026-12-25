"""OpenAI Responses transport. No defaults, tools, fallback credentials or hidden retries."""

import os
import re

import httpx
from pydantic import SecretStr

from agentx.llm import ModelError, Reply, Request, decode

_URL = "https://api.openai.com/v1/responses"
_MODEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}")


class OpenAIResponses:
    name = "openai.responses"

    def __init__(
        self, model: str, key: SecretStr, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        if not _MODEL.fullmatch(model) or not re.fullmatch(
            r"[!-~]{1,1024}", key.get_secret_value()
        ):
            raise ModelError("configuration")
        self.model = model
        self._key = key
        self._transport = transport

    @classmethod
    def from_env(cls, *, confirm_paid: bool) -> "OpenAIResponses":
        if confirm_paid is not True:
            raise ModelError("configuration")
        return cls(
            os.getenv("AGENTX_MODEL", ""), SecretStr(os.getenv("AGENTX_OPENAI_API_KEY", ""))
        )

    async def generate(self, request: Request) -> Reply:
        body = {
            "model": self.model,
            "store": False,
            "max_output_tokens": request.output_tokens,
            "instructions": request.instructions,
            "input": [{"role": "user", "content": request.data}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": request.name,
                    "strict": True,
                    "schema": request.schema,
                }
            },
        }
        headers = {
            "Authorization": f"Bearer {self._key.get_secret_value()}",
            "Accept-Encoding": "identity",
        }
        try:
            async with (
                httpx.AsyncClient(
                    transport=self._transport,
                    trust_env=False,
                    follow_redirects=False,
                    timeout=None,
                ) as client,
                client.stream("POST", _URL, headers=headers, json=body) as response,
            ):
                if response.status_code == 429:
                    raise ModelError("rate_limited")
                if response.status_code != 200:
                    raise ModelError("transport")
                payload = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(payload) + len(chunk) > 262_144:
                        raise ModelError("response")
                    payload.extend(chunk)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise ModelError("unavailable") from None
        except httpx.HTTPError:
            raise ModelError("transport") from None
        try:
            return _reply(decode(payload.decode()))
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
            raise ModelError("response") from None


def _reply(body: dict) -> Reply:
    model = body.get("model")
    incoming = outgoing = None
    usage = body.get("usage")
    if usage is not None:
        incoming, outgoing = usage["input_tokens"], usage["output_tokens"]
        if not all(type(n) is int and 0 <= n < 1 << 31 for n in (incoming, outgoing)):
            raise ModelError("response")
        total = usage.get("total_tokens", incoming + outgoing)
        if type(total) is not int or total != incoming + outgoing:
            raise ModelError("response")

    # A refusal or malformed output may still have consumed billable tokens.
    if type(model) is not str or not _MODEL.fullmatch(model):
        return Reply("", None, incoming, outgoing, "response")
    try:
        return _output(body, model, incoming, outgoing)
    except (KeyError, ValueError, TypeError, AttributeError):
        return Reply("", model, incoming, outgoing, "response")


def _output(body, model, incoming, outgoing) -> Reply:
    if body["status"] == "incomplete":
        return Reply("", model, incoming, outgoing, "incomplete")
    if (
        body["status"] != "completed"
        or body.get("incomplete_details") is not None
        or body.get("error") is not None
        or type(body["output"]) is not list
    ):
        return Reply("", model, incoming, outgoing, "response")
    # The wire format can contain a reasoning item before the final assistant message.
    (message,) = [item for item in body["output"] if item["type"] != "reasoning"]
    if (
        message["type"] != "message"
        or message["role"] != "assistant"
        or message.get("status", "completed") != "completed"
    ):
        return Reply("", model, incoming, outgoing, "response")
    (content,) = message["content"]
    if content["type"] == "refusal":
        return Reply("", model, incoming, outgoing, "refusal")
    if content["type"] != "output_text" or type(content["text"]) is not str:
        return Reply("", model, incoming, outgoing, "response")
    return Reply(content["text"], model, incoming, outgoing)
