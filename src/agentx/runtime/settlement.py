"""Receipt admission is separate from permission to advance a task."""

from dataclasses import asdict, dataclass, field

from agentx.llm import Reply, decode, encode, fingerprint
from agentx.runtime.checkpoint import Checkpoint, Invocation
from agentx.runtime.contracts import Item, Policy, Tool, checked_items, parse_action
from agentx.runtime.critic import Draft, Verdict, candidate_action, decision_action
from agentx.runtime.planning.contracts import MAX_BYTES
from agentx.runtime.receipts import Receipt, Ticket


@dataclass(frozen=True, slots=True)
class Outcome:
    usage: tuple[int, int] | None
    result: dict | None = field(repr=False)
    freeze: bool = False
    origin: str = ""

    @property
    def digest(self) -> str:
        return self.origin or (fingerprint(self.result) if self.result is not None else "")


def _units(pair):
    if (
        type(pair) is tuple
        and len(pair) == 2
        and type(pair[0]) is int
        and 0 < pair[0] < 1 << 31
        and type(pair[1]) is int
        and 0 <= pair[1] < 1 << 31
    ):
        return pair
    return None


def inspect_receipt(
    ticket: Ticket,
    receipt: Receipt | None,
    *,
    model: str,
    allow_unreported: bool,
    tool: Tool | None,
    reviewed: bool = False,
    deciding: bool = False,
    planning: bool = False,
) -> Outcome:
    """Invalid attestations prove nothing. A malformed *known reply* is a failure."""
    absent = Outcome(None, None)
    if (
        type(receipt) is not Receipt
        or type(receipt.ticket) is not Ticket
        or encode(asdict(receipt.ticket)) != encode(asdict(ticket))
        or sum(v is not None for v in (receipt.reply, receipt.items, receipt.error)) > 1
        or (
            receipt.usage is not None
            and (
                ticket.kind != "model" or receipt.reply is not None or not _units(receipt.usage)
            )
        )
    ):
        return absent
    if receipt.error is not None:
        if receipt.error not in ("failed", "retryable"):
            return absent
        safe = (
            tool
            and tool.read_only
            and tool.policy is Policy.ALLOW
            and receipt.error == "retryable"
        )
        return Outcome(receipt.usage, {"error": "retryable" if safe else "failed"})
    if receipt.reply is not None:
        reply = receipt.reply
        if ticket.kind != "model" or type(reply) is not Reply:
            return absent
        usage = _units((reply.input_tokens, reply.output_tokens))
        if not (
            (type(reply.model) is str and reply.model == model)
            or (reply.model is None and allow_unreported)
        ):
            # A different model is not covered by the agreed unit prices.
            return absent
        if type(reply.status) is not str or reply.status != "completed":
            reason = reply.status if reply.status in ("incomplete", "refusal") else "response"
            return Outcome(usage, {"error": reason})
        try:
            if planning:
                # Retain a known bounded body, even if the JSON is malformed.
                # Validation/repair is a separate, once-only committed transition.
                if type(reply.text) is not str or len(reply.text.encode()) > MAX_BYTES:
                    raise ValueError("invalid planning response")
                return Outcome(usage, {"text": reply.text})
            action = parse_action(reply.text)
            row = action.model_dump(mode="json")
            if deciding:
                if action.action != "finish" or action.refs:
                    raise ValueError("critic has no action capability")
                row = decision_action(Verdict.model_validate(decode(action.answer)))
            elif reviewed and action.action in ("finish", "insufficient"):
                draft = Draft.model_validate(decode(action.answer))
                if set(action.refs) != set(draft.refs()):
                    raise ValueError("inconsistent citations")
                row = candidate_action(draft, complete=action.action == "finish")
            if reviewed:
                # Adding optional defaults may push a previously valid answer over
                # the durable Action byte cap. Never commit an unreadable receipt.
                parse_action(encode(row))
        except Exception:
            return Outcome(usage, {"error": "invalid_output"})
        return Outcome(usage, {"action": row})
    if receipt.items is not None:
        if ticket.kind != "tool" or tool is None:
            return absent
        try:
            rows = checked_items(receipt.items, tool.max_bytes)
            return Outcome(None, {"items": [asdict(i) for i in rows]})
        except Exception:
            return Outcome(None, {"error": "invalid_result"})
    return Outcome(receipt.usage, None)


def agrees(call: Invocation, outcome: Outcome) -> bool:
    """An identity match alone does not resolve inconsistent attestations."""
    if (
        outcome.usage
        and call.metered_us
        and (call.input_tokens, call.output_tokens) != outcome.usage
    ):
        return False
    known = call.receipt_digest or call.late_digest or call.result_digest
    return not known or outcome.result is None or known == outcome.digest


def settle(
    state: Checkpoint,
    call: Invocation,
    outcome: Outcome,
    now: int,
) -> bool:
    """Pin the first matching attestation independently of metering and ownership.

    Meter-only, body-only and combined receipts may arrive in any order. A stale
    executor can contribute proof but cannot attach content or advance the task.
    """
    if not call.sent_us or not agrees(call, outcome):
        return False
    pinned = outcome.result is not None and not call.receipt_digest
    if pinned:
        call.receipt_digest = outcome.digest
        state.mark("receipt.attested")
    usage = outcome.usage
    if not usage or call.kind != "model" or call.metered_us:
        return pinned
    call.input_tokens, call.output_tokens = usage
    call.metered_us = now
    state.frozen = state.ledger().frozen
    state.mark("usage.settled")
    return True


def audit_late(state: Checkpoint, call: Invocation, outcome: Outcome) -> bool:
    """Record proof only. Never attach late business content to a finished task."""
    if (
        state.task(call.task_id).ended_us
        and call.stage == "unknown"
        and not call.late_digest
        and outcome.result is not None
    ):
        call.late_digest = outcome.digest
        state.mark("late.verified")
        return True
    return False


def receive(state: Checkpoint, call: Invocation, outcome: Outcome, now: int):
    """Only the current owner may record a usable action. Metering was settled first."""
    task = state.task(call.task_id)
    if outcome.result is None:
        call.stage = "unknown"
        task.status, task.recovery = "waiting_receipt", "check_receipt"
        state.mark(f"{call.kind}.unknown")
        return
    call.stage, call.received_us = "received", now
    call.result = outcome.result
    call.error = outcome.result.get("error", "")
    call.result_digest = fingerprint(call.result)
    task.status = "running"
    state.mark(f"{call.kind}.received")


def items_of(result: dict) -> tuple[Item, ...]:
    return tuple(Item(**row) for row in result.get("items", []))
