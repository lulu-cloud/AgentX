"""Versioned definition and validation journal. Execution progress lives in TaskState."""

from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from agentx.llm import decode, encode, fingerprint
from agentx.runtime.budget import Budget
from agentx.runtime.planning.contracts import PlanDraft, RouterDecision


class _Data(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )


class Attempt(_Data):
    call_id: PositiveInt
    role: Literal["router", "planner"]
    raw: str = Field(repr=False)
    errors: list[dict[str, str]] = Field(default_factory=list)


class Version(_Data, frozen=True):
    """The same bytes are shown, confirmed, compiled and restored."""

    plan_id: str
    plan_version: Literal[1] = 1
    parent_version: None = None
    source_call: PositiveInt
    definition: PlanDraft = Field(repr=False)
    execution_seal: str
    inputs: str
    budget: dict

    def balance(self) -> Budget:
        raw = dict(self.budget)
        raw["cost_micros"] = raw.pop("known_cost_micros")
        raw["unanswered_calls"] = tuple(raw["unanswered_calls"])
        return Budget(**raw)

    def digest(self, state) -> str:
        return fingerprint([state.binding, self.model_dump()])


class Approval(_Data, frozen=True):
    digest: str
    request_id: PositiveInt | None
    approved_us: PositiveInt
    # Allocate these identities only once, inside the approval transaction.
    tasks: list[list[PositiveInt]]


class Journal(_Data):
    identity: str
    needs_approval: bool
    route_only: bool
    max_repairs: int = Field(ge=0, le=2)
    phase: Literal[
        "router",
        "planner",
        "confirmation",
        "approved",
        "rejected",
        "routed",
        "invalid",
        "direct",
    ] = "router"
    attempts: list[Attempt] = Field(default_factory=list, repr=False)
    proposed: Version | None = None
    approval: Approval | None = None

    @property
    def repairs(self):
        return sum(bool(a.errors) for a in self.attempts)

    def status(self):
        return dict(
            phase=self.phase,
            plan_id=self.proposed.plan_id if self.proposed else None,
            plan_version=self.proposed.plan_version if self.approval else None,
            digest=self.approval.digest if self.approval else None,
        )

    def control(self, state):
        return state.retired or state.tasks[0]

    def consistent(self, state) -> bool:
        t = self.control(state)
        if (
            (t.task_id, t.attempt_id) != (1, 2)
            or t.plan["key"] != "__planning__"
            or t.proposals
            or t.reviews
            or t.refs
            or t.visible
            or ((self.phase == "approved") != bool(self.approval))
            or bool(state.retired) != bool(self.approval)
            or (not self.approval and len(state.tasks) != 1)
            or bool(self.proposed) != (self.phase in ("confirmation", "approved", "rejected"))
        ):
            return False
        # Derive the permitted next role from prior receipts. Malformed proposals
        # consume the common repair allowance, never a new version.
        clarifications = {
            q.iteration: q
            for q in state.humans
            if q.task_id == t.task_id and q.kind == "clarification"
        }
        linked = 0
        role = "router"
        route = None
        index = 0
        for c in state.calls:
            if c.task_id != t.task_id:
                continue
            if c.kind != "model" or c.role != role or c.review_target or c.result_refs:
                return False
            if c.stage != "applied" or c.error:
                continue
            a = self.attempts[index]
            index += 1
            if (
                (a.call_id, a.role) != (c.call_id, c.role)
                or c.result_digest != fingerprint({"text": a.raw})
                or c.result_digest != c.receipt_digest
            ):
                return False
            if not a.errors:
                if role == "router":
                    route = RouterDecision.model_validate(decode(a.raw))
                    if route.route == "PLANNED_TASK":
                        role = "planner"
                    elif route.route == "CLARIFICATION":
                        if not self.route_only and not (
                            state.reason == "questions"
                            and c.iteration == t.iteration
                            and c.iteration not in clarifications
                        ):
                            q = clarifications[c.iteration]
                            if (
                                q.question != route.question
                                or q.reason != route.reason
                                or (q.status != "consumed" and c.iteration != t.iteration)
                            ):
                                return False
                            linked += 1
                    else:
                        role = None
                else:
                    role = None
        if (
            linked != len(clarifications)
            or index != len(self.attempts)
            or (self.phase in ("router", "planner") and self.phase != role)
            or self.repairs > self.max_repairs + 1
            or (self.repairs > self.max_repairs and self.phase != "invalid")
        ):
            return False
        if self.phase == "direct":
            return bool(
                route
                and route.route == "DIRECT_RESPONSE"
                and t.status == "completed"
                and route.answer == t.answer
                and t.result_call == self.attempts[-1].call_id
            )
        if not self.proposed:
            return t.status not in ("completed", "insufficient_information")
        version = self.proposed
        if (
            not route
            or self.route_only
            or role is not None
            or version.source_call != self.attempts[-1].call_id
            or version.plan_id != plan_id(state)
            or as_balance(version.balance()) != version.budget
        ):
            return False
        digest = version.digest(state)
        requests = [q for q in state.humans if q.task_id == t.task_id and q.kind == "approval"]
        if len(requests) != int(self.needs_approval):
            return False
        if requests:
            q = requests[0]
            if (
                (
                    not t.ended_us
                    and not self.approval
                    and self.phase == "confirmation"
                    and t.question != q.request_id
                )
                or q.arguments != encode(version.model_dump())
                or q.fingerprint != digest
                or q.version != "1"
                or q.tool != "plan"
                or q.operation != version.plan_id
                or q.iteration != t.iteration
                or q.call_id is not None
                or (q.status == "consumed") != (self.phase in ("approved", "rejected"))
                or (q.status == "consumed" and q.approved != bool(self.approval))
            ):
                return False
        if not self.approval:
            return bool(requests) and t.status not in ("completed", "insufficient_information")
        approval = self.approval
        return (
            approval.digest == digest
            and t.status == "completed"
            and t.answer == digest
            and t.result_call == version.source_call
            and approval.approved_us == t.ended_us
            and approval.request_id == (requests[0].request_id if requests else None)
            and (not requests or approval.approved_us == requests[0].consumed_us)
            and approval.tasks == [[s.task_id, s.attempt_id] for s in state.tasks]
            and [spec.key for spec in version.definition.tasks]
            == [s.plan["key"] for s in state.tasks]
        )


def as_balance(budget: Budget):
    raw = asdict(budget)
    raw["known_cost_micros"] = raw.pop("cost_micros")
    raw["unanswered_calls"] = list(raw["unanswered_calls"])
    return raw


def plan_id(state):
    return fingerprint(["agentx.plan/1", state.scope, state.run_id])
