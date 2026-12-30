"""Opt-in schema transport for a fixed private experiment. No CLI tools are exposed."""

import fcntl
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from agentx._archive import preserve, private_dir
from agentx.codex_cli import CodexCLI
from agentx.llm import ModelError, Request, decode, encode, fingerprint
from agentx.runtime.contracts import parse_action
from agentx.runtime.critic import Draft, Verdict, candidate_action, decision_action
from agentx.runtime.planning.contracts import OUTPUTS
from agentx.runtime_adapters import RuntimeCodex, _planning_schema, _review_schema, _root


@dataclass(frozen=True, slots=True)
class CodexTrial:
    """The operator, never a model or a Run, pins the shared archive and allowance."""

    root: Path
    model: str
    launches: int = RuntimeCodex.slot_limit

    def __post_init__(self):
        if (
            type(self.launches) is not int
            or not 1 <= self.launches <= 60
            or type(self.model) is not str
            or not re.fullmatch(r"gpt-[a-zA-Z0-9._-]{1,60}", self.model)
            or self.root.resolve() != self.root
        ):
            raise ModelError("configuration")

    @property
    def directory(self):
        return self.root / "codex" / "calls"

    def _record(self):
        stat = self.directory.stat()
        return dict(
            version=1,
            model=self.model,
            maximum=self.launches,
            root=str(self.root),
            identity=[stat.st_dev, stat.st_ino],
        )

    def enable(self) -> None:
        """Once, out of band, on a new private archive. No reset or top-up operation."""
        parent = private_dir(private_dir(self.root) / "codex")
        self.directory.mkdir(mode=0o700)
        preserve(parent / "trial.json", self._record())

    def verify(self):
        try:
            for path in (self.root, self.directory.parent, self.directory):
                if path.resolve() != path or not path.is_dir():
                    raise PermissionError
                private_dir(path)
            parent = self.directory.parent
            token = parent / "trial.json"
            if (
                token.is_symlink()
                or not token.is_file()
                or token.stat().st_mode & 0o077
                or (parent / "closed.json").exists()
                or token.read_text() != encode(self._record()) + "\n"
            ):
                raise PermissionError
        except OSError:
            raise ModelError("configuration") from None

    @contextmanager
    def permit(self):
        """Across local workers. A crash leaves the consumed slot on disk."""
        self.verify()
        for i in range(2):
            path = self.directory.parent / f"process-{i}.lock"
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                self.verify()
                # A detached CLI may outlive a killed host and its flock.
                # Retain the lane until normal cleanup or operator reconciliation.
                active = path.with_suffix(".active")
                try:
                    preserve(active, {"host": os.getpid()})
                except FileExistsError:
                    continue
                try:
                    yield
                finally:
                    active.unlink()
                return
            finally:
                os.close(fd)
        raise ModelError("budget")


def _strict(schema: dict):
    """All object properties must be required. Keep the local identifier bounds."""
    if schema.get("type") == "object":
        schema["required"] = list(schema["properties"])
        for v in schema["properties"].values():
            _strict(v)
    elif schema.get("type") == "array":
        _strict(schema["items"])
    schema.pop("default", None)
    return schema


_REVIEW = """
本次使用结构化输出协议，直接返回 review 的参数对象，不加文本动作外层。
按所给字段填写。未使用的 anchor 填空字符串。只生成 JSON，不执行任何动作。"""
_CANDIDATE = """
本次使用结构化输出协议，覆盖文本传输格式。只生成 JSON，不能自行执行任何动作。
保留 action、calls、question、options、reason。交稿或信息不足把 claims 直接填在
顶层，不要 answer 或外层 refs。各条的 reads 未用时填 []。提出工具调用时 calls 内
arguments 仍为 JSON 对象编码成的字符串。未用的数组填 []，未用的字符串填空字符串。"""


def wire_request(request: Request) -> Request:
    data = decode(request.data)
    tools = data["tools"]
    if request.name in OUTPUTS:
        schema = _strict(_planning_schema(request, data))
        extra = "\n直接按给定结构返回一个 JSON 对象。不得调用任何工具或增加外层字段。"
    elif request.name == "runtime_review" and not tools:
        schema = _strict(_review_schema(Verdict, data))
        extra = _REVIEW
    elif request.name == "runtime_candidate":
        draft = _strict(_review_schema(Draft, data))
        claims = draft["properties"]["claims"]
        # Non-final actions must have no claims. A submitted Draft still requires one.
        claims["minItems"] = 0
        allowed = [x["name"] for x in tools]
        name = {"type": "string"}
        if allowed:
            name["enum"] = allowed
        call = dict(
            type="object",
            properties=dict(name=name, arguments=dict(type="string")),
            additionalProperties=False,
        )
        schema = _strict(
            dict(
                type="object",
                additionalProperties=False,
                properties=dict(
                    action=dict(
                        type="string",
                        enum=["finish", "insufficient", "ask_human"]
                        + (["tools"] if allowed else []),
                    ),
                    calls=dict(type="array", items=call, maxItems=8 if allowed else 0),
                    claims=claims,
                    question=dict(type="string"),
                    options=dict(type="array", items=dict(type="string")),
                    reason=dict(type="string"),
                ),
            )
        )
        extra = _CANDIDATE
    else:
        raise ModelError("configuration")
    return replace(request, schema=schema, instructions=request.instructions + extra)


def translate(request: Request, text: str):
    if request.name in OUTPUTS:
        # Planning responses have no Action envelope. Preserve the exact receipt
        # even when its JSON is invalid so repair remains a metered host decision.
        return text
    value = decode(text)
    if request.name == "runtime_review":
        verdict = Verdict.model_validate(value)
        if any("anchor" not in row.model_fields_set for row in verdict.issues):
            raise ValueError("missing structured field")
        return decision_action(verdict)
    if request.name != "runtime_candidate" or set(value) != {
        "action",
        "calls",
        "claims",
        "question",
        "options",
        "reason",
    }:
        raise ValueError("invalid candidate envelope")
    claims = value.pop("claims")
    if value["action"] in ("finish", "insufficient"):
        draft = Draft(claims=claims)
        if any("reads" not in row.model_fields_set for row in draft.claims):
            raise ValueError("missing structured field")
        action = candidate_action(draft, complete=value["action"] == "finish")
        if any(value[k] != action[k] for k in value):
            raise ValueError("mixed action")
    elif claims == []:
        action = dict(value, answer="", refs=[])
    else:
        raise ValueError("mixed claims")
    return parse_action(encode(action)).model_dump(mode="json")


class StructuredCodex(CodexCLI):
    """One typed proposal per restricted exec. A CLI answer is never a tool."""

    name = "structured-codex-v1"
    requires_subscription_route = True
    extra_disabled = (
        "goals",
        "chronicle",
        "external_agent_memory_import",
        "in_app_browser",
        "tool_suggest",
        "unbounded_connection_retries",
    )
    validate_limits = staticmethod(RuntimeCodex.validate_limits)

    def __init__(self, executable: Path, trial: CodexTrial, *, run: int, invocation: int = 1):
        trial.verify()
        self.trial = trial
        self.slot_limit = trial.launches
        super().__init__(
            executable,
            trial.model,
            _root(trial.root, "codex", run, invocation),
            research=run,
            run=run,
            invocation=invocation,
        )
        self.identifiers.pop("research")
        self.identifiers["trial"] = fingerprint(trial._record())

    @staticmethod
    def input_size(request):
        return RuntimeCodex.input_size(wire_request(request))

    async def generate(self, request):
        wire = wire_request(request)
        with self.trial.permit():
            if (
                self.directory != self.trial.directory
                or self.slot_limit != self.trial.launches
                or self.model != self.trial.model
                or self.identifiers["trial"] != fingerprint(self.trial._record())
            ):
                raise ModelError("configuration")
            return await super().generate(wire)

    async def _generate(self, request, slot, diagnostic):
        reply = await super()._generate(request, slot, diagnostic)
        try:
            if reply.model is not None and reply.model != self.model:
                diagnostic["failure"] = "model_mismatch"
                raise ModelError("response")
            value = translate(request, reply.text)
            return replace(reply, text=value if type(value) is str else encode(value))
        except (TypeError, ValueError, KeyError, RecursionError, OverflowError):
            diagnostic["failure"] = "invalid_parameters"
            raise ModelError("response") from None
