"""Single asyncio loop. Reservation and settlement never yield to another task."""

from dataclasses import dataclass

from agentx.llm import Reply
from agentx.runtime.contracts import Limits


class Exhausted(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Budget:
    calls: int
    iterations: int
    tools: int
    retries: int
    questions: int
    input_tokens: int
    output_tokens: int
    cost_micros: int
    held_tokens: int
    held_micros: int
    unanswered_calls: tuple[int, ...]
    remaining_calls: int
    remaining_tools: int
    remaining_iterations: int
    remaining_tokens: int
    remaining_micros: int | None


class Ledger:
    """Every dispatched request remains charged or held, independently of diagnostics."""

    def __init__(self, limits: Limits):
        self.limits = limits
        self.calls = self.iterations = self.tools = self.retries = self.questions = 0
        self.input = self.output = self.cost = 0
        self.pending: set[int] = set()
        self.closed: set[int] = set()
        self.subscriptions: set[int] = set()
        self.frozen = False

    @property
    def ceiling(self):
        # The provider must enforce the declared caps. Use peak input (cache miss)
        # even if the supplied receipt includes discounted cache hits.
        c = self.limits
        return c.call_tokens * c.input_micros + c.output_tokens * max(
            0, c.output_micros - c.input_micros
        )

    def snapshot(self) -> Budget:
        c = self.limits
        held = len(self.pending) * c.call_tokens
        cost = len(self.pending - self.subscriptions) * self.ceiling
        return Budget(
            self.calls,
            self.iterations,
            self.tools,
            self.retries,
            self.questions,
            self.input,
            self.output,
            self.cost,
            held,
            cost,
            tuple(sorted(self.pending)),
            c.max_calls - self.calls,
            c.max_tools - self.tools,
            c.max_iterations - self.iterations,
            c.tokens - self.input - self.output - held,
            None if c.max_cost_micros is None else c.max_cost_micros - self.cost - cost,
        )

    def check(self, cost: int = 0):
        if self.frozen:
            raise Exhausted("overspend")
        left = self.snapshot().remaining_micros
        if cost and (left is None or cost > left):
            raise Exhausted("cost")

    def question(self):
        self.check()
        if self.questions >= self.limits.max_questions:
            raise Exhausted("questions")
        self.questions += 1

    def start_iteration(self):
        self.check()
        if self.iterations >= self.limits.max_iterations:
            raise Exhausted("iterations")
        if self.calls >= self.limits.max_calls:
            raise Exhausted("calls")
        self.iterations += 1

    def reserve(self, call_id: int, *, subscription: bool = False):
        self.check(0 if subscription else self.ceiling)
        if call_id in self.pending or call_id in self.closed:
            raise ValueError("duplicate call")
        if self.calls >= self.limits.max_calls:
            raise Exhausted("calls")
        if self.snapshot().remaining_tokens < self.limits.call_tokens:
            raise Exhausted("tokens")
        self.calls += 1
        self.pending.add(call_id)
        if subscription:
            self.subscriptions.add(call_id)

    def settle(self, call_id: int, reply: Reply):
        if call_id in self.closed:
            return
        if call_id not in self.pending:
            raise ValueError("unreserved call")
        incoming, outgoing = reply.input_tokens, reply.output_tokens
        if not (
            type(incoming) is int
            and type(outgoing) is int
            and 0 < incoming < 1 << 31
            and 0 <= outgoing < 1 << 31
        ):
            # No refund. A malformed stream may still have incurred a charge.
            raise ValueError("unknown usage")
        self.pending.remove(call_id)
        self.closed.add(call_id)
        self.input += incoming
        self.output += outgoing
        c = self.limits
        if call_id not in self.subscriptions:
            self.cost += incoming * c.input_micros + outgoing * c.output_micros
        if incoming + outgoing > c.call_tokens or outgoing > c.output_tokens:
            self.frozen = True
            raise Exhausted("overspend")

    def check_tool(self, cost: int, retry: bool):
        self.check(cost)
        if self.tools >= self.limits.max_tools:
            raise Exhausted("tools")
        if retry and self.retries >= self.limits.max_retries:
            raise Exhausted("retries")

    def tool(self, cost: int, retry: bool):
        # Tools are free or have a fixed, non-refundable dispatch fee.
        self.check_tool(cost, retry)
        self.tools += 1
        self.retries += int(retry)
        self.cost += cost
