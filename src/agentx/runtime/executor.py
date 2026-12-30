"""One local decision loop per attempt. A model never receives runtime objects."""

import asyncio
from time import monotonic

from agentx.llm import ModelError, Provider, Reply, Request
from agentx.runtime.budget import Exhausted
from agentx.runtime.context import WorkingMemory
from agentx.runtime.contracts import Action, Task, Tool, parse_action
from agentx.runtime.lifecycle import Run, Status, Step, call_once, now
from agentx.runtime.resources import Resources
from agentx.runtime.tools import ToolExecutor


async def _decide(run: Run, step: Step, provider: Provider, request: Request) -> Action:
    call_id = next(run.ids)
    run.check()
    run.ledger.reserve(call_id)
    run.emit("model.started", step, call_id=call_id)
    started = monotonic()
    incoming = outgoing = None
    outcome = "transport"
    try:
        with run.obs.span("runtime.model", call_id=call_id) as usage:
            duration = run.limits.model_timeout_s
            async with asyncio.timeout(duration) as timer:
                reply = await call_once(provider.generate(request))
            if type(reply) is not Reply:
                raise ModelError("response")
            try:
                run.ledger.settle(call_id, reply)
            except ValueError:
                raise ModelError("response") from None
            finally:
                if call_id in run.ledger.closed:
                    usage.input_tokens = incoming = reply.input_tokens
                    usage.output_tokens = outgoing = reply.output_tokens
            if timer.expired() or monotonic() - started >= duration:
                raise ModelError("timeout")
            run.check()
            if not (
                (type(reply.model) is str and reply.model == provider.model)
                or (reply.model is None and run.limits.allow_unreported_model)
            ):
                raise ModelError("response")
            if type(reply.status) is not str or reply.status != "completed":
                raise ModelError(
                    reply.status
                    if type(reply.status) is str and reply.status in ("refusal", "incomplete")
                    else "response"
                )
            try:
                action = parse_action(reply.text)
            except Exception:
                raise ModelError("invalid_output") from None
            outcome = action.action
            return action
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    except TimeoutError:
        outcome = "timeout"
        raise ModelError(outcome) from None
    except Exhausted:
        outcome = "budget"
        raise
    except ModelError as error:
        # Normalize untrusted error metadata once more at the event boundary.
        code = error.args[0] if error.args and type(error.args[0]) is str else "transport"
        outcome = ModelError(code).args[0]
        raise ModelError(outcome) from None
    except Exception:
        raise ModelError("transport") from None
    finally:
        run.emit(
            "model.completed",
            step,
            call_id=call_id,
            reason=outcome,
            input_tokens=incoming,
            output_tokens=outgoing,
            elapsed_ms=round((monotonic() - started) * 1000, 3),
        )


class TaskSlots:
    """One run permit shared by its runnable tasks, including those queued for a task.

    Always acquire in run -> task order. Multiple human answers can arrive together,
    so only one coroutine may reacquire the shared permit. Releases never yield.
    """

    def __init__(self, resources: Resources, user: str):
        self._runs = resources._permit("runs", user=user)
        self._tasks = resources._permit("tasks")
        self.models = resources._permit("models")
        self.tools = resources._permit("tools")
        self._gate = asyncio.Lock()
        self._admitted = False
        self._active = 0

    async def admit(self):
        if not self._admitted:
            await self._runs.acquire()
            self._admitted = True

    def release_if_idle(self):
        if self._admitted and not self._active:
            self._admitted = False
            self._runs.release()

    async def acquire(self):
        async with self._gate:
            await self.admit()
            self._active += 1
        try:
            await self._tasks.acquire()
        except BaseException:
            self._active -= 1
            self.release_if_idle()
            raise

    def release(self):
        self._tasks.release()
        self._active -= 1
        self.release_if_idle()


class Executor:
    def __init__(
        self,
        run: Run,
        task: Task,
        provider: Provider,
        tools: dict[str, Tool],
        task_slots: TaskSlots,
    ):
        self.run = run
        self.task = task
        self.step = run.steps[task.key]
        self.provider = provider
        self.work = WorkingMemory(task)
        self.tools = {name: tools[name] for name in task.tools}
        self.dispatch = ToolExecutor(run, self.step, self.work, self.tools, task_slots.tools)
        self.slots = task_slots
        self.holding = False

    async def _enter(self):
        await self.slots.acquire()
        self.holding = True

    async def ask(self, kind, **fields):
        self.holding = False
        self.slots.release()
        # No DB transaction, tool slot or model reservation held across this wait.
        answer = await self.run.ask(self.step, self.task, kind, **fields)
        await self._enter()
        await self.work.verify(self.run)
        return answer

    async def execute(self):
        await self._enter()
        try:
            self.run.check()
            self.step.started = now()
            self.step.status = Status.RUNNING
            self.run.emit("task.started", self.step)
            with self.run.obs.span(
                "runtime.task", task_id=self.step.task_id, attempt_id=self.step.attempt_id
            ):
                await self._loop()
        finally:
            if self.holding:
                self.slots.release()

    async def _loop(self):
        run, step, work = self.run, self.step, self.work
        while True:
            run.check()
            async with self.slots.models:
                run.check()
                run.ledger.start_iteration()
                step.iteration += 1
                with run.obs.span("runtime.context"):
                    await work.recall(run, step)
                    await work.verify(run)
                    request, selection, visible = work.request(
                        run, step, self.tools, self.provider
                    )
                run.emit(
                    "context.built",
                    step,
                    count=len(selection["trimmed"]),
                    input_bytes=selection["input_bytes"],
                    candidate_bytes=selection["candidate_bytes"],
                )
                work.check_grants()
                action = await _decide(run, step, self.provider, request)
            await work.verify(run)
            if action.action == "ask_human":
                answer = await self.ask(
                    "clarification",
                    question=action.question,
                    options=tuple(action.options),
                    reason=action.reason,
                )
                work.human.append(dict(question=action.question, answer=answer))
                continue
            if action.action == "tools":
                await self.dispatch.execute(action.calls, visible, self.ask)
                run.check()
                if work.stalls:
                    run.emit("progress.diagnostic", step, reason=work.stall_reason)
                    run.emit(
                        "progress.stalled",
                        step,
                        count=work.stalls,
                        reason=(
                            "action"
                            if len(work.actions) > 1 and work.actions[-1] == work.actions[-2]
                            else "result"
                        ),
                    )
                if reason := work.stalled(run.limits.max_stalls):
                    run.finish_task(step, Status.NO_PROGRESS, reason)
                    return
                continue
            complete = action.action == "finish"
            if not work.sent.issuperset(action.refs) or (
                complete and self.task.require_refs and not action.refs
            ):
                run.finish_task(step, Status.FAILED, "invalid_refs")
                return
            # Only the candidate and checked references survive this attempt.
            step.answer = action.answer
            step.refs = tuple(action.refs)
            run.finish_task(
                step, Status.COMPLETED if complete else Status.INSUFFICIENT, action.action
            )
            return
