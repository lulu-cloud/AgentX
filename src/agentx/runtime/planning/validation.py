"""Verify structure and host constraints. Textual relevance and truth require review."""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING

from pydantic import ValidationError

from agentx.llm import decode, encode
from agentx.runtime.planning.contracts import MAX_BYTES, PlanDraft, RouterDecision, TaskSpec

if TYPE_CHECKING:
    from agentx.runtime.budget import Budget
    from agentx.runtime.contracts import Limits, Tool
    from agentx.runtime.planning.context import PlanningContext


class InvalidPlan(ValueError):
    """Only bounded protocol fields are safe to feed back to the model."""

    def __init__(self, code: str, path: str, message: str):
        super().__init__(code)
        self.errors = [dict(code=code, path=path, message=message)]


_FIELDS = (
    set(RouterDecision.model_fields) | set(PlanDraft.model_fields) | set(TaskSpec.model_fields)
)


def _checked(model, value):
    try:
        result = model.model_validate(value)
    except ValidationError as error:
        issue = error.errors(include_input=False, include_context=False, include_url=False)[0]
        # An unknown property name is arbitrary model output, not trusted guidance.
        path = ".".join(str(k) if type(k) is int or k in _FIELDS else "?" for k in issue["loc"])
        raise InvalidPlan("invalid_schema", path, issue["type"]) from None
    if len(encode(result.model_dump()).encode()) > MAX_BYTES:
        raise InvalidPlan("too_large", "$", "缩短输出。")
    return result


def _parse(model, text: str):
    try:
        if type(text) is not str or len(text.encode()) > MAX_BYTES:
            raise InvalidPlan("too_large", "$", "请在字节限制内提交一个 JSON 对象。")
        value = decode(text)
    except InvalidPlan:
        raise
    except (ValueError, RecursionError, OverflowError):
        raise InvalidPlan("invalid_json", "$", "提交完整 JSON 对象，不重复字段。") from None
    return _checked(model, value)


def _unique(values: list[str], path: str):
    if len(values) != len(set(values)):
        raise InvalidPlan("duplicate", path, "同一数组内不得重复。")


def _graph(plan: PlanDraft, ctx: PlanningContext):
    if plan.objective != ctx.objective:
        raise InvalidPlan("objective", "objective", "原样保留原始目标。")
    if len(plan.tasks) > ctx.max_tasks:
        raise InvalidPlan("task_limit", "tasks", "超过任务上限，合并可合并的工作。")
    graph = {t.key: t.depends_on for t in plan.tasks}
    if len(graph) != len(plan.tasks):
        raise InvalidPlan("duplicate_key", "tasks", "每个任务需要唯一 key。")
    for i, t in enumerate(plan.tasks):
        path = f"tasks.{i}"
        _unique(t.depends_on, path + ".depends_on")
        _unique(t.inputs, path + ".inputs")
        if t.key in t.depends_on:
            raise InvalidPlan("self_dependency", path + ".depends_on", "不能依赖自己。")
        if not graph.keys() >= set(t.depends_on):
            raise InvalidPlan("unknown_dependency", path + ".depends_on", "引用已有任务。")
        if not set(t.inputs) <= set(t.depends_on):
            raise InvalidPlan("inputs", path + ".inputs", "输入只能读取直接前置任务的候选。")
        if t.key == plan.final_key and set(t.inputs) != set(t.depends_on):
            raise InvalidPlan("inputs", path + ".inputs", "汇总必须显式读取全部前置候选。")
    depth = {}
    try:
        for key in TopologicalSorter(graph).static_order():
            depth[key] = 1 + max((depth[dep] for dep in graph[key]), default=0)
    except CycleError:
        raise InvalidPlan("cycle", "tasks", "依赖图中存在环路。") from None
    if max(depth.values()) > ctx.max_depth:
        raise InvalidPlan("depth", "tasks", "最长依赖链超过 max_depth，根任务深度为 1。")
    if plan.final_key not in graph or set(graph[plan.final_key]) != graph.keys() - {
        plan.final_key
    }:
        raise InvalidPlan("final", "final_key", "末端必须直接依赖其余全部任务。")


def _reads(
    t: TaskSpec, path: str, allowed: dict[str, Tool], context_tools: tuple[str, ...]
) -> dict[tuple[int, int], int]:
    """Minimum cost for each *jointly* feasible (model decisions, approvals) pair."""
    from agentx.runtime.contracts import Policy

    keys = set(t.suggested_tools)
    must = set(t.required_tools)
    if not t.inputs and not (keys - set(context_tools)):
        raise InvalidPlan("no_evidence", path, "无输入候选的任务需要至少一个非背景取证工具。")
    if not t.inputs and not (must - set(context_tools)):
        choices = keys - set(context_tools)
    elif keys and not must:
        choices = keys
    else:
        choices = set()
    if t.tool_budget < len(must) + bool(choices) or (not keys and t.tool_budget):
        raise InvalidPlan("tool_budget", path + ".tool_budget", "建议次数须覆盖所需读取。")
    approval = sum(allowed[k].policy is Policy.REQUIRE_APPROVAL for k in must)
    cost = sum(allowed[k].cost_micros for k in must)
    # An expensive direct read cannot lend its lack of approval to a cheap
    # gated read. There are at most two alternatives after grouping by policy.
    options = {}
    for key in sorted(choices) or [None]:
        questions = approval + int(
            key is not None and allowed[key].policy is Policy.REQUIRE_APPROVAL
        )
        batched = len(must) + bool(choices) - questions
        charge = cost + (allowed[key].cost_micros if key else 0)
        pair = (questions + (batched + 7) // 8, questions)
        options[pair] = min(charge, options.get(pair, charge))
    return options


def _combine_reads(totals, options):
    # Each task contributes at most one optional read, so this table has
    # at most (number of tasks + 1)^2 cells. No script is selected or returned.
    result = {}
    for (calls, questions), cost in totals.items():
        for (dc, dq), extra in options.items():
            pair, charge = (calls + dc, questions + dq), cost + extra
            result[pair] = min(charge, result.get(pair, charge))
    return result


@dataclass(frozen=True, slots=True)
class Validator:
    ctx: PlanningContext
    limits: Limits
    budget: Budget
    priced_roles: frozenset[str] = frozenset()
    route_only: bool = False

    def route(self, text: str) -> RouterDecision:
        decision = _parse(RouterDecision, text)
        direct = decision.route == "DIRECT_RESPONSE"
        ask = decision.route == "CLARIFICATION"
        single = decision.route == "SINGLE_TASK"
        if (
            direct != bool(decision.answer)
            or ask != bool(decision.question)
            or single != (decision.task is not None)
            or direct
            and not decision.answer.strip()
            or ask
            and not decision.question.strip()
        ):
            raise InvalidPlan("mixed_route", "route", "仅填写该路径的字段，空字段按约定填。")
        if direct and not self.ctx.direct:
            raise InvalidPlan("evidence_required", "route", "不允许直接回答。")
        if single:
            self.single(decision)
        return decision

    def single(self, decision: RouterDecision) -> PlanDraft:
        """Preserve exactly the task supplied by the Router. No Planner round."""
        decision = _checked(RouterDecision, decision)
        t = decision.task
        if decision.route != "SINGLE_TASK" or t is None or decision.answer or decision.question:
            raise InvalidPlan("mixed_route", "task", "单任务路径只接收一个任务。")
        plan = PlanDraft(
            objective=self.ctx.objective,
            understanding=decision.reason,
            assumptions=[],
            uncertainties=[],
            tasks=[t],
            final_key=t.key,
            completion_criteria=t.acceptance_criteria,
        )
        self.validate(plan)
        return plan

    def plan(self, text: str) -> PlanDraft:
        plan = _parse(PlanDraft, text)
        if len(plan.tasks) < 2:
            raise InvalidPlan("task_count", "tasks", "多任务计划至少包含调查和汇总。")
        self.validate(plan)
        return plan

    def validate(self, plan: PlanDraft) -> None:
        """Validate both newly received and already persisted proposals."""
        plan = _checked(PlanDraft, plan)
        ctx = self.ctx
        _graph(plan, ctx)
        _unique(plan.completion_criteria, "completion_criteria")
        known = {tool.name for tool in ctx.tools}
        allowed = {tool.name: tool for tool in ctx.allowed_tools()}
        assigned = set()
        totals = {(0, 0): 0}
        for index, t in enumerate(plan.tasks):
            path = f"tasks.{index}"
            if t.data_cutoff != ctx.data_cutoff:
                raise InvalidPlan("cutoff", path + ".data_cutoff", "按宿主指定的数据截止日。")
            for field in ("suggested_tools", "required_tools", "acceptance_criteria"):
                _unique(getattr(t, field), f"{path}.{field}")
            criteria = set(t.acceptance_criteria) | set(ctx.rules)
            if t.key == plan.final_key:
                criteria.update(plan.completion_criteria)
                if len(plan.tasks) > 1 and (
                    t.suggested_tools or t.required_tools or t.tool_budget
                ):
                    raise InvalidPlan("final_tools", path, "汇总不能读取工具或分配读取次数。")
            if len(criteria) > 24:
                raise InvalidPlan("criteria_limit", path, "含宿主规则在内每项最多 24 条。")
            proposed = set(t.suggested_tools + t.required_tools)
            if not proposed <= known:
                raise InvalidPlan("unknown_tool", path, "只使用目录列出的工具。")
            if not proposed <= allowed.keys():
                raise InvalidPlan("unauthorized", path, "只能使用获准的只读能力。")
            if not set(t.required_tools) <= set(t.suggested_tools) & set(ctx.required_tools):
                raise InvalidPlan(
                    "required_scope", path, "必查工具须为宿主指定且在建议范围内。"
                )
            assigned.update(t.required_tools)
            totals = _combine_reads(totals, _reads(t, path, allowed, ctx.context_tools))
        if assigned != set(ctx.required_tools):
            raise InvalidPlan("missing_required", "tasks", "将全部必查工具分配到相关任务。")
        if self.route_only:
            return  # Diagnostic only. There will be no execution reservation.
        errors = {}
        for (calls, questions), cost in totals.items():
            try:
                self._budget(plan, calls, cost, questions)
                return
            except InvalidPlan as error:
                errors[str(error)] = error
        if len(errors) == 1:
            raise next(iter(errors.values()))
        raise InvalidPlan(
            "combined_budget", "tasks", "没有同时满足读取费用、审批与调用预算的一组选择。"
        )

    def _budget(self, plan: PlanDraft, decisions: int, charge: int, approvals: int):
        from agentx.runtime.budget import Ledger

        budget, limits = self.budget, self.limits
        count = len(plan.tasks)
        aggregate = int(count > 1)
        needed = {
            "executor": decisions + count,
            "step": count - aggregate,
            "global": aggregate,
        }
        calls = sum(needed.values())
        if sum(t.tool_budget for t in plan.tasks) > budget.remaining_tools:
            raise InvalidPlan("tool_budget", "tasks", "建议总读取次数超出剩余额度。")
        if calls > min(budget.remaining_calls, budget.remaining_iterations):
            raise InvalidPlan("call_budget", "tasks", "读取决策、交稿和审查的剩余调用不足。")
        # Only one full reservation is required at a time. Previously settled
        # requests are charged by actual usage, with at least one input token.
        if budget.remaining_tokens < limits.call_tokens + calls - 1:
            raise InvalidPlan("token_budget", "tasks", "无法为必要调用预留 token。")
        # Every required read precedes its own submission, Step and (if present)
        # Global review. Even with fully serial execution, the last priced turn
        # needs its entire reservation after all those fixed charges have settled.
        priced = sum(n for role, n in needed.items() if role in self.priced_roles)
        if priced:
            charge += Ledger(limits).ceiling + (priced - 1) * limits.input_micros
        if charge > (budget.remaining_micros or 0):
            raise InvalidPlan("cost_budget", "tasks", "必要工具费和模型预占超过余额。")
        if approvals + budget.questions > limits.max_questions:
            raise InvalidPlan("approval_budget", "tasks", "工具审批超过剩余人工次数。")
