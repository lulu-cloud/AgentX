"""Pure host checks. All task graphs here are deterministic fixtures, never defaults."""

from dataclasses import replace

import pytest
from pydantic import BaseModel

from agentx.llm import decode, encode
from agentx.runtime.budget import Ledger
from agentx.runtime.contracts import Item, Limits, Policy, Tool
from agentx.runtime.planning.context import PlanningContext, build_request, protocol
from agentx.runtime.planning.contracts import MAX_BYTES, PlanDraft, RouterDecision
from agentx.runtime.planning.validation import InvalidPlan, Validator

OBJECTIVE = "库房台账和盘点单哪里不一致？"
DAY = "2024-02-29"


class Args(BaseModel):
    row: int
    internal: str = "hidden-default"


async def no_io(_):
    pytest.fail("the planner must never dispatch a tool")


def tool(name="read", **kw):
    return Tool(name, "Read an authorized row", Args, no_io, **kw)


def context(**changes):
    base = PlanningContext(
        objective=OBJECTIVE,
        data_cutoff=DAY,
        tools=(tool(),),
        items=(Item("a", "旧判断仅供参考", detail="private-detail", version="v1"),),
        scope="private-tenant",
        data_scope="封存批次",
        topic="甲库",
        constraints="保留原始计量单位",
        history=("之前问过入库情况",),
        clarifications=("副库也包括在内",),
        rules=("区分实测与推断",),
    )
    return replace(base, **changes)


def validator(ctx=None, **changes):
    limits = Limits(max_calls=32, max_iterations=32)
    budget = replace(Ledger(limits).snapshot(), **changes)
    return Validator(ctx or context(), limits, budget)


def task(key="count", deps=(), tools=("read",), **updates):
    row = dict(
        key=key,
        goal="按行核对",
        purpose="解释差异",
        depends_on=list(deps),
        inputs=list(deps),
        suggested_tools=list(tools),
        required_tools=[],
        acceptance_criteria=["报告口径"],
        expected_output="带引用的差额",
        tool_budget=int(bool(tools)),
        data_cutoff=DAY,
    )
    row.update(updates)
    return row


def plan(*tasks, **updates):
    proposal = dict(
        objective=OBJECTIVE,
        understanding="检查两类库存记录",
        assumptions=[],
        uncertainties=["未知在途影响"],
        tasks=list(tasks or [task(), task("join", ("count",), ())]),
        final_key="join",
        completion_criteria=["汇总已知差异和缺口"],
    )
    proposal.update(updates)
    return encode(proposal)


def route(kind, **changes):
    return encode(
        dict(
            dict(route=kind, reason="请求范围", answer="", question="", task=None),
            **changes,
        )
    )


def test_context_is_bounded_and_distinguishes_description_from_permission():
    ctx = context(
        tools=(
            tool(authorize=lambda: "private-token", cost_micros=100),
            tool("memory"),
            tool("denied", policy=Policy.DENY),
            tool("write", policy=Policy.REQUIRE_APPROVAL, read_only=False),
            tool("different", permission="owner"),
            tool("revoked", authorize=lambda: None),
        ),
        required_tools=("read",),
        context_tools=("memory",),
    )
    checks = validator(ctx)
    req = build_request("planner", ctx, checks.limits, checks.budget, remaining_seconds=7)
    snapshot = decode(req.data)
    assert snapshot["objective"] == OBJECTIVE
    assert snapshot["items"] == [dict(ref="a", summary="旧判断仅供参考", version="v1")]
    assert snapshot["tools"] == []
    assert [t["name"] for t in snapshot["catalog"]] == ["read", "memory"]
    assert [t["context_only"] for t in snapshot["catalog"]] == [False, True]
    assert snapshot["catalog"][0]["cost_micros"] == 100
    assert snapshot["catalog"][0]["parameters"]["required"] == ["row"]
    assert snapshot["required_tools"] == ["read"]
    assert snapshot["remaining"]["seconds"] == 7
    assert snapshot["remaining"]["calls_including_this"] == 32
    assert snapshot["clarifications"] == ["副库也包括在内"]
    assert snapshot["history"] == ["之前问过入库情况"]
    assert "private" not in req.data and "hidden-default" not in req.data
    assert "旧判断" not in repr(ctx)
    assert req.schema == PlanDraft.model_json_schema()
    before = protocol()
    req.schema.clear()
    assert before == protocol()
    assert "repair" not in decode(
        build_request("planner", ctx, checks.limits, checks.budget, previous="router").data
    )
    retry = build_request(
        "planner", ctx, checks.limits, checks.budget, errors=[{"code": "cycle"}], previous="{"
    )
    assert decode(retry.data)["repair"] == dict(errors=[{"code": "cycle"}], previous="{")


def test_recheck_tool_grant_on_build_and_validation():
    stamp = ["v1"]
    ctx = context(tools=(tool(authorize=lambda: stamp[0]),), required_tools=("read",))
    v = validator(ctx)
    text = plan(task(required_tools=["read"]), task("join", ("count",), ()))
    assert ctx.snapshot()["catalog"]
    reviewed = v.plan(text)
    stamp[0] = None
    with pytest.raises(PermissionError):
        ctx.snapshot()
    with pytest.raises(InvalidPlan, match="unauthorized"):
        v.validate(reviewed)


@pytest.mark.parametrize(
    "values",
    [
        {"data_cutoff": "2023-02-29"},
        {"data_cutoff": "20240229"},
        {"items": (Item("x", "a"), Item("x", "b", version="2"))},
        {"tools": (tool(), tool())},
        {"allow_direct": "true"},
        {"permissions": ["read"]},
        {"context_tools": ("missing",)},
        {"max_depth": True},
        {"max_parallel": 0},
        {"max_tasks": 33},
        {"objective": "空" * 2731},
        {"rules": ("same", "same")},
    ],
)
def test_invalid_host_context(values):
    with pytest.raises(ValueError):
        context(**values)


def test_only_host_allowed_nonevidence_request_can_answer_without_execution():
    text = route("DIRECT_RESPONSE", answer="好的")
    ctx = context(allow_direct=True, requires_evidence=False)
    assert validator(ctx).route(text).answer == "好的"
    for changed in (
        context(),
        replace(ctx, allow_direct=False),
        replace(ctx, requires_evidence=True),
        replace(ctx, required_tools=("read",)),
    ):
        assert not changed.snapshot()["allow_direct"]
        with pytest.raises(InvalidPlan, match="evidence_required"):
            validator(changed).route(text)


def test_single_is_the_router_task_with_no_hidden_planning_and_no_rewriting():
    v = validator()
    r = v.route(route("SINGLE_TASK", task=task()))
    assert v.single(r).tasks[0].model_dump() == task()
    assert v.single(r).objective == OBJECTIVE
    assert v.route(route("PLANNED_TASK")).task is None
    assert v.route(route("CLARIFICATION", question="哪个库？")).question == "哪个库？"
    assert build_request("router", v.ctx, v.limits, v.budget).schema == (
        RouterDecision.model_json_schema()
    )
    with pytest.raises(InvalidPlan, match="task_count"):
        v.plan(encode(v.single(r).model_dump()))


@pytest.mark.parametrize(
    "text",
    [
        route("SINGLE_TASK"),
        route("SINGLE_TASK", task=task(), answer="done"),
        route("SINGLE_TASK", task=task(deps=("other",))),
        route("DIRECT_RESPONSE", task=task(), answer="done"),
        route("DIRECT_RESPONSE", answer="   "),
        route("CLARIFICATION", question=" "),
        route("CLARIFICATION", question="问" * 1366),
        route("CLARIFICATION", question="问", reason="因" * 683),
        route("PLANNED_TASK", task=task()),
        route("PLANNED_TASK", answer="提前回答"),
        route("PLANNED_TASK", approved=True),
        route("CANCEL"),
    ],
)
def test_reject_mixed_actions_and_control_requests(text):
    with pytest.raises(InvalidPlan):
        validator(context(requires_evidence=False, allow_direct=True)).route(text)


def test_unsorted_dag_including_local_edges_may_queue_more_roots_than_workers():
    text = plan(
        task("join", ("right", "local", "left"), ()),
        task("left"),
        task("right"),
        task("local", ("left",), ()),
    )
    v = validator(context(max_parallel=1, max_depth=3))
    result = v.plan(text)
    assert result.model_dump() == decode(text)
    assert result.tasks[-1].inputs == ["left"]
    with pytest.raises(InvalidPlan, match="depth"):
        validator(context(max_depth=2)).plan(text)
    with pytest.raises(InvalidPlan, match="task_limit"):
        validator(context(max_tasks=3)).plan(text)
    result.tasks[0].inputs.clear()
    with pytest.raises(InvalidPlan, match="inputs"):
        v.validate(result)


def test_scheduling_edges_need_not_share_outputs_but_must_still_form_a_dag():
    v = validator(context(tools=(tool(), tool("guide")), context_tools=("guide",)))
    left = task("left")
    right = task("right", ("left",), inputs=[])
    local = task("local", ("left", "right"), (), inputs=["right"])
    final = task("join", ("left", "right", "local"), ())
    draft = v.plan(plan(left, right, local, final))
    assert draft.tasks[1].depends_on == ["left"] and draft.tasks[1].inputs == []
    assert draft.tasks[2].inputs == ["right"]
    with pytest.raises(InvalidPlan, match="cycle"):
        v.plan(plan(dict(left, depends_on=["right"]), right, local, final))
    with pytest.raises(InvalidPlan, match="inputs"):
        v.plan(plan(left, right, local, dict(final, inputs=["left", "local"])))
    with pytest.raises(InvalidPlan, match="inputs"):
        v.plan(plan(left, right, dict(local, depends_on=["left"]), final))
    for tools in ([], ["guide"]):
        with pytest.raises(InvalidPlan, match="no_evidence"):
            v.plan(plan(left, dict(right, suggested_tools=tools), local, final))
    with pytest.raises(InvalidPlan, match="tool_budget"):
        v.plan(plan(left, dict(right, tool_budget=0), local, final))


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("{", "invalid_json"),
        ("[]", "invalid_json"),
        ('{"x":1,"x":1}', "invalid_json"),
        ('{"x": NaN}', "invalid_json"),
        ("[" * 8000, "invalid_json"),
        ("x" * (MAX_BYTES + 1), "too_large"),
        (plan(approved=True), "invalid_schema"),
        (plan(objective="另一目标"), "objective"),
        (plan(task(), task()), "duplicate_key"),
        (plan(task("one"), task("join", ("missing",), ())), "unknown_dependency"),
        (plan(task("one"), task("join", ("join",), ())), "self_dependency"),
        (plan(task("one", ("join",)), task("join", ("one",), ())), "cycle"),
        (plan(task(), task("join", ("count",), (), inputs=[])), "inputs"),
        (plan(task(), task("join", ("count", "count"), ())), "duplicate"),
        (plan(task(), task("join", ("count",), (), inputs=["other"])), "inputs"),
        (plan(task(), task("other"), task("join", ("count",), ())), "final"),
        (plan(final_key="absent"), "final"),
        (plan(task(), task("join", ("count",))), "final_tools"),
        (plan(task(tools=()), task("join", ("count",), ())), "no_evidence"),
        (plan(task(data_cutoff="2025-01-01"), task("join", ("count",), ())), "cutoff"),
        (plan(task(key="__planning__"), task("join", ("count",), ())), "invalid_schema"),
        (plan(task(tool_budget=True), task("join", ("count",), ())), "invalid_schema"),
        (plan(task(tool_budget=0), task("join", ("count",), ())), "tool_budget"),
        (plan(task(tools=("fake",)), task("join", ("count",), ())), "unknown_tool"),
        (plan(task(required_tools=["read"]), task("join", ("count",), ())), "required_scope"),
        (plan(completion_criteria=["验" * 1366]), "invalid_schema"),
        (plan(completion_criteria=[str(i) for i in range(24)]), "criteria_limit"),
        (plan(completion_criteria=["x", "x"]), "duplicate"),
        (plan(completion_criteria=[]), "invalid_schema"),
    ],
)
def test_structured_rejections(text, code):
    with pytest.raises(InvalidPlan) as ex:
        validator().plan(text)
    issue = ex.value.errors[0]
    assert issue["code"] == code
    assert issue["message"] and issue["path"]
    assert OBJECTIVE not in str(ex.value.errors)


def test_host_requirements_do_not_come_from_model_and_memory_is_not_evidence():
    ctx = context(
        tools=(tool(), tool("hint"), tool("write", read_only=False, policy=Policy.DENY)),
        context_tools=("hint",),
        required_tools=("read",),
    )
    v = validator(ctx)
    with pytest.raises(InvalidPlan, match="missing_required"):
        v.plan(plan())
    with pytest.raises(InvalidPlan, match="no_evidence"):
        v.route(route("SINGLE_TASK", task=task(tools=("hint",))))
    with pytest.raises(InvalidPlan, match="unauthorized"):
        v.route(route("SINGLE_TASK", task=task(tools=("write",))))
    with pytest.raises(InvalidPlan, match="required_scope"):
        v.route(route("SINGLE_TASK", task=task(tools=("hint",), required_tools=["read"])))
    assert v.route(route("SINGLE_TASK", task=task(required_tools=["read"]))).task


@pytest.mark.parametrize(
    ("balance", "code"),
    [
        ({"remaining_calls": 4}, "call_budget"),
        ({"remaining_iterations": 4}, "call_budget"),
        ({"remaining_tools": 0}, "tool_budget"),
        ({"remaining_tokens": 65_539}, "token_budget"),
    ],
)
def test_use_post_settlement_balance_including_read_and_reviews(balance, code):
    with pytest.raises(InvalidPlan, match=code):
        validator(**balance).plan(plan())
    assert validator(remaining_calls=5, remaining_iterations=5).plan(plan())


def test_mandatory_approvals_and_costs_count_before_approval():
    ctx = context(
        tools=(tool(cost_micros=2, policy=Policy.REQUIRE_APPROVAL), tool("other")),
        required_tools=("read", "other"),
    )
    text = route(
        "SINGLE_TASK",
        task=task(tools=("read", "other"), required_tools=["read", "other"], tool_budget=2),
    )
    with pytest.raises(InvalidPlan, match="cost_budget"):
        validator(ctx, remaining_micros=1).route(text)
    with pytest.raises(InvalidPlan, match="approval_budget"):
        validator(ctx, remaining_micros=2, questions=3).route(text)
    with pytest.raises(InvalidPlan, match="call_budget"):
        validator(ctx, remaining_micros=2, remaining_calls=3).route(text)
    assert validator(ctx, remaining_micros=2, remaining_calls=4).route(text)


@pytest.mark.parametrize(
    "roles,multi,priced",
    [
        ({"executor"}, False, 2),
        ({"executor"}, True, 3),
        ({"step"}, False, 1),
        ({"step"}, True, 1),
        ({"global"}, False, 0),
        ({"global"}, True, 1),
        ({"executor", "step", "global"}, True, 5),
        (set(), True, 0),
    ],
)
def test_last_priced_turn_requires_a_full_reservation_after_reading(roles, multi, priced):
    ctx = context(tools=(tool(cost_micros=100),))
    limits = Limits(input_micros=2, output_micros=8, max_cost_micros=1_000_000)
    ledger = Ledger(limits)
    floor = 100 + (ledger.ceiling + (priced - 1) * 2 if priced else 0)

    def check(micros):
        remaining = replace(ledger.snapshot(), remaining_micros=micros)
        v = Validator(ctx, limits, remaining, priced_roles=frozenset(roles))
        return v.plan(plan()) if multi else v.route(route("SINGLE_TASK", task=task()))

    with pytest.raises(InvalidPlan, match="cost_budget"):
        check(floor - 1)
    assert check(floor)
