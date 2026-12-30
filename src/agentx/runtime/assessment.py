"""Bounded review history in the existing checkpoint, with receipt and revision links."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agentx.llm import fingerprint
from agentx.runtime.critic import (
    Disposition,
    Draft,
    Issue,
    Level,
    Verdict,
    candidate_action,
    decision_action,
)

type Outcome = (
    Disposition
    | Literal[
        "pending", "LIMIT", "REPEATED", "OUTSIDE_PLAN", "NO_PROGRESS", "UNANCHORED", "UNCHANGED"
    ]
)
CORRECTIONS = 2
GLOBALS = 2


class Round(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    version: int
    level: Level
    candidate_call: int | None
    complete: bool
    draft: Draft | None = Field(repr=False)
    versions: dict[str, str] = Field(repr=False)
    source_digest: str
    material_digest: str
    available_tools: list[str]
    hard: list[Issue] = Field(repr=False)
    target: str = ""
    critic_call: int | None = None
    decision: Verdict | None = Field(default=None, repr=False)
    disposition: Outcome = "pending"

    def identify(self, state, task):
        return fingerprint(
            [
                state.authority,
                state.run_id,
                task.task_id,
                task.attempt_id,
                self.model_dump(exclude={"target", "decision", "disposition", "critic_call"}),
            ]
        )

    def feedback(self):
        return self.hard + (self.decision.issues if self.decision else [])

    def gaps(self):
        # Different wording, citation order and claim renumbering cannot buy more retries.
        return {(issue.criterion, issue.code) for issue in self.feedback()}

    def unchanged(self, previous):
        return self.draft is not None and any(
            x.draft == self.draft
            and x.complete == self.complete
            and x.material_digest == self.material_digest
            and x.hard == self.hard
            for x in previous
        )

    def visible_draft(self, previous):
        if self.level != "stalled":
            return self.draft
        return next(
            (r.draft for r in reversed(previous) if r.version == self.version and r.draft), None
        )

    def grounded(self, issue, plan, previous):
        anchor = issue.anchor.strip()
        if anchor in plan["tools"]:
            return anchor in self.available_tools
        if issue.refs:
            return True
        if not anchor:
            return False
        draft = self.visible_draft(previous)
        text = plan["review"]["criteria"][issue.criterion - 1]
        return len(anchor) >= 4 and (
            anchor in text
            or (issue.claim > 0 and draft and anchor in draft.claims[issue.claim - 1].text)
        )

    def decide(self, previous: list["Round"], plan) -> Outcome:
        verdict = self.decision.verdict
        if verdict in ("WAIT", "REJECT"):
            return verdict
        if self.level == "stalled" and verdict == "PASS":
            return "NO_PROGRESS"
        if any(i.code == "PLAN" for i in self.feedback()):
            return "OUTSIDE_PLAN"
        if verdict == "PASS" and not self.hard:
            return "PASS"
        if any(not self.grounded(i, plan, previous) for i in self.decision.issues):
            return "UNANCHORED"
        if verdict == "PASS":
            verdict = "NEED_REVISION"
        if self.level == "global":
            if verdict == "NEED_MORE_EVIDENCE":
                return "OUTSIDE_PLAN"
            if self.version >= GLOBALS:
                return "LIMIT"
        elif self.level == "step" and self.version > CORRECTIONS:
            return "LIMIT"
        if any(r.level == self.level and self.gaps() & r.gaps() for r in previous):
            return "REPEATED"
        return verdict


def pending(t) -> Round | None:
    if t.reviews and t.reviews[-1].disposition == "pending":
        return t.reviews[-1]
    return None


def consistent(state, t) -> bool:
    """Failure/termination may leave an unconsumed round but never a publishable answer."""
    policy = t.plan.get("review")
    if not policy:
        return not t.reviews
    version = 0
    stalled = False
    last = 0
    for n, r in enumerate(t.reviews):
        if r.target != r.identify(state, t):
            return False
        if r.level == "stalled":
            if stalled or r.draft or r.candidate_call or r.complete or r.hard:
                return False
            stalled = True
        else:
            version += 1
            if r.level != policy["level"] or not r.candidate_call or not r.draft:
                return False
            c = state.invocation(r.candidate_call)
            if (
                c.task_id != t.task_id
                or c.kind != "model"
                or c.stage != "applied"
                or c.call_id <= last
                or c.review_target
                or c.result_digest
                != fingerprint({"action": candidate_action(r.draft, complete=r.complete)})
            ):
                return False
            last = c.call_id
        if r.version != version or version > (
            GLOBALS if r.level == "global" else CORRECTIONS + 1
        ):
            return False
        if r.unchanged(t.reviews[:n]):
            if r.critic_call or r.decision or r.disposition != "UNCHANGED":
                return False
        elif r.decision is None:
            if r.critic_call or r.disposition != "pending":
                return False
        else:
            c = state.invocation(r.critic_call)
            if (
                c.task_id != t.task_id
                or c.kind != "model"
                or c.stage != "applied"
                or c.call_id <= last
                or c.review_target != r.target
                or c.result_digest != fingerprint({"action": decision_action(r.decision)})
                or r.disposition != r.decide(t.reviews[:n], t.plan)
            ):
                return False
            last = c.call_id
        if n + 1 < len(t.reviews) and r.disposition not in (
            "NEED_MORE_EVIDENCE",
            "NEED_REVISION",
        ):
            return False
    if t.current:
        call = state.invocation(t.current)
        if call.review_target != (pending(t).target if pending(t) else ""):
            return False
    success = t.status in ("completed", "insufficient_information")
    if not success:
        return not (
            t.answer
            or t.result_call
            or t.refs
            or (t.reviews and t.reviews[-1].disposition == "PASS")
        )
    if not t.reviews:
        return False
    r = t.reviews[-1]
    return (
        r.disposition == "PASS"
        and r.level == policy["level"]
        and r.complete == (t.status == "completed")
        and t.result_call == r.candidate_call
        and t.refs == r.draft.refs()
        and t.answer == candidate_action(r.draft, complete=r.complete)["answer"]
    )
