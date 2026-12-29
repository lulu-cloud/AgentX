"""A trusted adapter may pass this identity to an external receipt service.

A ticket is a correlation key, never a permission or evidence of success.
"""

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

from agentx.llm import Reply
from agentx.runtime.contracts import Item


@dataclass(frozen=True, slots=True)
class Ticket:
    run_id: int
    task_id: int
    attempt_id: int
    call_id: int
    kind: Literal["model", "tool"]
    name: str
    operation: str
    fingerprint: str


_ticket: ContextVar[Ticket] = ContextVar("agentx_runtime_ticket")


def current_ticket() -> Ticket:
    """Only available in a durable model/tool dispatch. Never added to the prompt."""
    return _ticket.get()


@dataclass(frozen=True, slots=True)
class Receipt:
    """Only a configured, trusted lookup may attest a result or metering.

    Supply one of reply, items, error. A separate usage pair (in, out) may
    accompany a confirmed failure or stand alone. Missing is not zero.
    """

    ticket: Ticket
    reply: Reply | None = field(default=None, repr=False)
    items: tuple[Item, ...] | None = field(default=None, repr=False)
    error: Literal["failed", "retryable"] | None = None
    usage: tuple[int, int] | None = None


type Lookup = Callable[[Ticket], Awaitable[Receipt | None]]
