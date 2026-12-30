"""A process-local gateway and fixed DAG scheduler on one asyncio event loop."""

import asyncio
import secrets
from collections.abc import AsyncIterator
from graphlib import TopologicalSorter
from time import monotonic

from agentx.llm import ModelError, Provider
from agentx.observability import Observability
from agentx.runtime.budget import Exhausted
from agentx.runtime.contracts import Limits, Task, Tool, _text
from agentx.runtime.executor import Executor, TaskSlots
from agentx.runtime.lifecycle import ACTIVE, Event, Question, Run, RunResult, Status
from agentx.runtime.resources import Resources, configured
from agentx.runtime.routing import RoleProviders, check_billing

_DEFAULTS = Limits()


class Runtime:
    """Trusted host API. Use one instance per authorization boundary on a single loop."""

    def __init__(
        self,
        provider: Provider,
        tools: tuple[Tool, ...],
        *,
        obs: Observability | None = None,
        max_runs: int | None = None,
        max_tasks: int | None = None,
        max_tools: int | None = None,
        resources: Resources | None = None,
        resource_user: str | None = None,
    ):
        self._resources = configured(resources, resource_user, max_runs, max_tasks, max_tools)
        self._resource_user = resource_user
        if type(tools) is not tuple or any(type(t) is not Tool for t in tools):
            raise ValueError("invalid registry")
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("duplicate tool")
        for t in tools:
            t.describe()
        check_billing(provider)
        self._provider = provider
        self._obs = obs if obs is not None else Observability()
        self._runs: dict[int, Run] = {}

    def submit(
        self, tasks: tuple[Task, ...], *, limits: Limits = _DEFAULTS, operator="local"
    ) -> int:
        loop = asyncio.get_running_loop()
        self._resources.bind()
        _text(operator)
        if (
            type(limits) is not Limits
            or type(tasks) is not tuple
            or not tasks
            or any(type(t) is not Task for t in tasks)
        ):
            raise ValueError("invalid request")
        if isinstance(self._provider, RoleProviders):
            raise ValueError("role routing requires durable execution")
        if any(t.review for t in tasks):
            raise ValueError("review requires durable execution")
        if (validate := getattr(self._provider, "validate_limits", None)) is not None:
            validate(limits)
        graph = {t.key: t.depends_on for t in tasks}
        if len(graph) != len(tasks) or any(
            not self._tools.keys() >= set(t.tools) or not graph.keys() >= set(t.depends_on)
            for t in tasks
        ):
            raise ValueError("invalid plan")
        TopologicalSorter(graph).prepare()
        run_id = secrets.randbits(63) or 1
        while run_id in self._runs:
            run_id = secrets.randbits(63) or 1
        run = self._runs[run_id] = Run(run_id, tasks, limits, operator, self._obs)
        run.job = loop.create_task(self._drive(run, tasks))
        return run_id

    def get_status(self, run_id: int) -> RunResult:
        return self._runs[run_id].snapshot()

    def get_result(self, run_id: int) -> RunResult | None:
        run = self._runs[run_id]
        return run.snapshot() if run.ended else None

    async def wait(self, run_id: int) -> RunResult:
        """Cancelling a subscriber must not implicitly cancel the operation."""
        run = self._runs[run_id]
        await asyncio.shield(run.job)
        return run.snapshot()

    def cancel(self, run_id: int) -> bool:
        run = self._runs[run_id]
        if run.ended or run.cancelled:
            return False
        run.cancelled = True
        if run.driving and not run.job.cancelling():
            run.job.cancel()
        return True

    def forget(self, run_id: int):
        if self._runs[run_id].ended is None:
            raise RuntimeError("active run")
        del self._runs[run_id]

    def pending(self, run_id: int, *, operator="local") -> tuple[Question, ...]:
        return self._runs[run_id].pending(operator)

    def respond(
        self,
        run_id: int,
        request_id: int,
        *,
        operator="local",
        approved: bool | None = None,
        answer: str | None = None,
    ):
        self._runs[run_id].respond(request_id, operator, approved, answer)

    async def watch(self, run_id: int) -> AsyncIterator[Event]:
        run = self._runs[run_id]
        pos = 0
        while True:
            while pos < len(run.events):
                pos += 1
                yield run.events[pos - 1]
            if run.ended:
                return
            run.changed.clear()
            await run.changed.wait()

    async def _drive(self, run: Run, tasks: tuple[Task, ...]):
        run.driving = True
        slots = TaskSlots(self._resources, self._resource_user or run.operator)
        with self._obs.span("runtime.run", run_id=run.run_id):
            try:
                run.check()
                async with asyncio.timeout(run.deadline - monotonic()):
                    await slots.admit()
                    run.check()
                    run.status = Status.RUNNING
                    run.emit("run.started")
                    complete = {t.key: asyncio.Event() for t in tasks}
                    async with asyncio.TaskGroup() as group:
                        for task in tasks:
                            group.create_task(self._schedule(run, task, complete, slots))
                    run.check()
                states = [s for s in run.steps.values() if s.status != Status.BLOCKED]
                if not states or any(s.status in ACTIVE for s in states):
                    run.finish(Status.FAILED, "interrupted")
                elif len({s.status for s in states}) == 1:
                    run.finish(states[0].status, states[0].reason)
                elif any(s.status == Status.COMPLETED for s in states):
                    run.finish(Status.PARTIAL, "incomplete_tasks")
                else:
                    run.finish(Status.FAILED, "multiple_stops")
            except asyncio.CancelledError:
                run.finish(Status.CANCELLED, "cancelled")
            except (TimeoutError, Exhausted):
                run.finish(Status.EXHAUSTED, "overspend" if run.ledger.frozen else "time")
            except Exception:
                run.finish(Status.FAILED, "scheduler")
            finally:
                # Covers cancellation after admission but before the first task starts.
                slots.release_if_idle()
                run.driving = False

    async def _schedule(
        self, run: Run, task: Task, complete: dict[str, asyncio.Event], slots: TaskSlots
    ):
        step = run.steps[task.key]
        try:
            for name in task.depends_on:
                await complete[name].wait()
                if run.steps[name].status != Status.COMPLETED:
                    run.finish_task(step, Status.BLOCKED, "dependency")
                    return
            run.emit("task.scheduled", step)
            executor = Executor(run, task, self._provider, self._tools, slots)
            await executor.execute()
        except Exhausted as error:
            run.finish_task(step, Status.EXHAUSTED, error.args[0])
        except PermissionError:
            run.finish_task(step, Status.FAILED, "permission")
        except ModelError as error:
            raw = error.args[0] if error.args and type(error.args[0]) is str else "transport"
            code = ModelError(raw).args[0]
            if code == "overspend":
                run.ledger.frozen = True
            status = (
                Status.EXHAUSTED
                if code in ("budget", "overspend", "context")
                else Status.FAILED
            )
            run.finish_task(step, status, code)
        except Exception:
            run.finish_task(step, Status.FAILED, "execution")
        finally:
            complete[task.key].set()
