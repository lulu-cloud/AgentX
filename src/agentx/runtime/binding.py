"""Reassemble a fixed plan from trusted host capabilities and compare its seal."""

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import asdict
from graphlib import TopologicalSorter
from time import monotonic

from agentx.llm import Provider, fingerprint
from agentx.observability import Observability
from agentx.runtime.checkpoint import Checkpoint, TaskState
from agentx.runtime.context import _INSTRUCTIONS, WorkingMemory, _combine, grant
from agentx.runtime.contracts import Item, Limits, Task, Tool, _text, action_schema
from agentx.runtime.critic import ReviewPolicy
from agentx.runtime.lifecycle import Run
from agentx.runtime.outputs import ordered
from agentx.runtime.planning import flow
from agentx.runtime.planning.compiler import Planning
from agentx.runtime.review import join, validate_plan, validate_result
from agentx.runtime.review_prompt import CANDIDATE, DRAFT_GUIDE, REVIEW, REVIEW_GUIDE
from agentx.runtime.routing import RoleProviders, check_billing
from agentx.runtime.settlement import items_of
from agentx.runtime.work_state import definition, load_work

type Resolver = Callable[[int], tuple[Task, ...]]
type Authority = Callable[[], str | None]


def _static(plan: dict) -> Task:
    policy = plan.get("review")
    if plan["verify"] or plan["recall"] or (policy and policy["check"]):
        raise PermissionError("trusted task resolver required")
    return Task(
        plan["key"],
        plan["goal"],
        tuple(plan["tools"]),
        scope=plan["scope"],
        permissions=tuple(plan["permissions"]),
        depends_on=tuple(plan["depends_on"]),
        require_refs=plan["require_refs"],
        review=ReviewPolicy(
            objective=policy["objective"],
            level=policy["level"],
            criteria=tuple(policy["criteria"]),
            required_tools=tuple(policy["required_tools"]),
            context_tools=tuple(policy["context_tools"]),
            support=tuple(policy["support"]) if policy["support"] is not None else None,
            revision=policy["revision"],
            guided=policy["version"] == "critic/4",
        )
        if policy
        else None,
        initial=tuple(Item(**i) for i in plan["initial"]),
    )


class Binding:
    def __init__(
        self,
        provider: Provider | RoleProviders,
        tools: tuple[Tool, ...],
        scope: str,
        operator: str,
        revision: str,
        authorize: Authority,
        resolve: Resolver | None,
        obs: Observability,
        planning: Planning | None = None,
    ):
        for value in (scope, operator, revision):
            _text(value)
        if not isinstance(provider, RoleProviders):
            check_billing(provider)
            _text(provider.name)
            _text(provider.model)
        if type(tools) is not tuple or any(type(t) is not Tool for t in tools):
            raise ValueError("invalid registry")
        self.tools = {t.name: t for t in tools}
        if len(self.tools) != len(tools) or not callable(authorize):
            raise ValueError("invalid registry")
        if planning is not None and (
            type(planning) is not Planning
            or not isinstance(provider, RoleProviders)
            or provider.router is None
            or planning.context.tools != tools
            or resolve is not None
        ):
            raise ValueError("planning requires its own context, paired roles and catalog")
        self.planning = planning
        self.provider, self.revision = provider, revision
        self.scope = fingerprint([scope, operator])
        self.operator = operator
        self.authorize, self.resolve, self.obs = authorize, resolve, obs

    def destinations(self):
        return self.provider.destinations() if isinstance(self.provider, RoleProviders) else {}

    def _identity(self):
        if isinstance(self.provider, RoleProviders):
            routes = {role: d.model_dump() for role, d in self.destinations().items()}
            return ["role/1", self.provider.revision, routes]
        return [self.provider.name, self.provider.model]

    def adapter(self):
        identity = [self.revision, *self._identity()]
        if isinstance(self.provider, RoleProviders):
            # A fresh lookup may not cross the original data-sharing generation.
            identity.extend((self.scope, self.authorized()))
        return fingerprint(identity)

    def check_adapter(self, state: Checkpoint):
        if state.adapter != self.adapter() or state.routes != self.destinations():
            raise PermissionError("different receipt adapter")

    def authorized(self):
        try:
            stamp = self.authorize()
            _text(stamp, 4096)
            return stamp
        except Exception:
            pass
        raise PermissionError("access denied")

    def seal(self, tasks: tuple[Task, ...], limits: Limits):
        if (
            type(limits) is not Limits
            or type(tasks) is not tuple
            or not tasks
            or any(type(t) is not Task for t in tasks)
        ):
            raise ValueError("invalid request")
        if (
            self.resolve is None
            and self.planning is None
            and any(
                t.recall is not None or t.verify is not None or (t.review and t.review.check)
                for t in tasks
            )
        ):
            raise ValueError("dynamic tasks require a resolver")
        if (validate := getattr(self.provider, "validate_limits", None)) is not None:
            validate(limits)
        graph = {t.key: t.depends_on for t in tasks}
        if len(graph) != len(tasks) or any(
            not self.tools.keys() >= set(t.tools) or not graph.keys() >= set(t.depends_on)
            for t in tasks
        ):
            raise ValueError("invalid plan")
        TopologicalSorter(graph).prepare()
        validate_plan(tasks, self.tools)
        capabilities = []
        for task in tasks:
            if task.verify is None and (
                task.recall is not None
                or any(self.tools[k].requires_verify for k in task.tools)
            ):
                raise ValueError("dynamic sources require verification")
            for key in task.tools:
                tool = self.tools[key]
                capabilities.append(
                    [
                        tool.describe(),
                        tool.permission,
                        tool.max_bytes,
                        tool.cost_micros,
                        tool.retries,
                        tool.requires_verify,
                        tool.timeout_s,
                        grant(tool, task),
                    ]
                )
        return fingerprint(
            [
                self.scope,
                self.revision,
                *([self.planning.identity()] if self.planning else []),
                self.authorized(),
                *self._identity(),
                _INSTRUCTIONS,
                action_schema(),
                asdict(limits),
                [definition(t) for t in tasks],
                capabilities,
                *([CANDIDATE, REVIEW] if any(t.review for t in tasks) else []),
                *(
                    [DRAFT_GUIDE, REVIEW_GUIDE]
                    if any(t.review and t.review.guided for t in tasks)
                    else []
                ),
            ]
        )

    def restore(self, state: Checkpoint):
        try:
            self.check_adapter(state)
            limits = Limits(**state.limits)
            if self.planning:
                log = state.planning
                control = self.planning.controller()
                if (
                    not log
                    or self.seal((control,), limits) != state.binding
                    or log.identity != self.planning.identity()
                    or log.route_only != self.planning.route_only
                    or log.needs_approval != self.planning.require_approval
                    or log.max_repairs != self.planning.max_repairs
                    or definition(control) != log.control(state).plan
                ):
                    raise PermissionError
                tasks = flow.restore(state, self)
            else:
                tasks = (
                    self.resolve(state.run_id)
                    if self.resolve is not None
                    else tuple(_static(t.plan) for t in state.tasks)
                )
                if state.planning or self.seal(tasks, limits) != state.binding:
                    raise PermissionError
            if [definition(t) for t in tasks] == [t.plan for t in state.tasks]:
                restored = {t.task_id: task for t, task in zip(state.tasks, tasks, strict=True)}
                return join(state, restored, self.tools)
        except Exception:
            pass
        raise PermissionError("plan, capability or grant changed")

    def local(self, state: Checkpoint, t: TaskState, task: Task, now: int):
        # A temporary 5A context builder gets the original budget and absolute deadline.
        # It never dispatches or controls the durable run.
        run = Run(state.run_id, (task,), Limits(**state.limits), self.operator, self.obs)
        run.ledger = state.ledger()
        run.deadline = monotonic() + (state.deadline_us - now) / 1_000_000
        step = run.steps[task.key]
        step.task_id, step.attempt_id, step.iteration = t.task_id, t.attempt_id, t.iteration
        work = WorkingMemory(task) if t.work is None else load_work(task, self.tools, t.work)
        return run, step, work

    async def preflight(self, tasks: tuple[Task, ...], limits: Limits):
        """Verify original material before its first durable copy."""
        binding = self.seal(tasks, limits)
        valid = self.fence(tasks)
        if any(t.initial and t.verify is not None for t in tasks):
            try:
                end = monotonic() + limits.timeout_s
                async with asyncio.timeout(limits.timeout_s):
                    for t in tasks:
                        if (
                            t.initial
                            and t.verify is not None
                            and await t.verify(t.initial) is not True
                        ):
                            raise PermissionError
                if monotonic() >= end or self.seal(tasks, limits) != binding:
                    raise PermissionError
            except Exception:
                raise PermissionError("initial sources unavailable") from None
        return binding, valid

    def fence(self, tasks: Iterable[Task]) -> Callable[[], bool]:
        """Recheck cheap, synchronous host generations after taking a DB lock."""

        plan = tuple(tasks)
        checking = self.planning if plan else None
        if checking:
            plan = (*plan, checking.controller())

        def stamp():
            return (
                self.authorized(),
                self.revision,
                self._identity(),
                checking.identity() if checking else None,
                tuple(
                    (tool.version, grant(tool, task))
                    for task in plan
                    for tool in (self.tools[k] for k in task.tools)
                ),
            )

        before = stamp()

        def unchanged():
            try:
                return before == stamp()
            except Exception:
                return False

        return unchanged

    async def verify_all(
        self, state: Checkpoint, *, task_id: int | None = None, additions: tuple[Item, ...] = ()
    ):
        tasks = self.restore(state)
        if state.retired:
            control = self.planning.controller()
            if await control.verify(control.initial) is not True:
                raise PermissionError("unverified planning sources")
        steps = ordered(state) if any(t.receives for t in tasks.values()) else state.tasks
        for t in steps:
            task = tasks[t.task_id]
            work = (
                WorkingMemory(task) if t.work is None else load_work(task, self.tools, t.work)
            )
            # Verify even the evidence of already-completed dependencies. A waiting
            # run may contain drafts from before the last authority revision.
            work.check_grants()
            # A batch can be interrupted before rows move to WorkingMemory.
            current = work.items()
            for proposal in t.proposals:
                for row in proposal.items:
                    _combine(current, Item(**row))
            if t.current and (result := state.invocation(t.current).result):
                for item in items_of(result):
                    _combine(current, item)
            if task_id == t.task_id:
                for item in additions:
                    _combine(current, item)
            if (
                task.verify is not None
                and await task.verify(tuple(current.values())) is not True
            ):
                raise PermissionError("unverified sources")
            work.check_grants()
            if task.review and t.answer:
                validate_result(state, t, work)
        self.restore(state)
        return tasks
