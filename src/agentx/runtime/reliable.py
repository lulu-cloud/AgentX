"""Durable entry point. The host explicitly drives or resumes a bounded fixed plan."""

import asyncio
import secrets
from collections.abc import Callable
from dataclasses import asdict
from functools import wraps
from time import monotonic

from agentx.llm import ModelError, Provider, encode, fingerprint
from agentx.observability import Observability
from agentx.runtime.binding import Authority, Binding, Resolver
from agentx.runtime.budget import Exhausted
from agentx.runtime.checkpoint import OPEN, Busy, Checkpoint, TaskState, micros
from agentx.runtime.contracts import Limits, Task, Tool, _number, _text
from agentx.runtime.dispatch import Dispatcher
from agentx.runtime.outputs import lineage
from agentx.runtime.planning.compiler import Planning
from agentx.runtime.planning.flow import check_balance
from agentx.runtime.planning.records import Journal
from agentx.runtime.receipts import Lookup
from agentx.runtime.resources import (
    QueueCancelled,
    QueueExpired,
    Resources,
    WaitGroup,
    configured,
)
from agentx.runtime.review import proposal
from agentx.runtime.routing import RoleProviders
from agentx.runtime.store import MAX_BYTES, InvalidCheckpoint, RunStore
from agentx.runtime.transitions import prepare_tool
from agentx.runtime.work_state import definition

_DEFAULTS = Limits()


class _Stopped(Exception):
    """A terminal transition won, including the deadline check in our own transaction."""


def _work(state: Checkpoint, now: int, checked: set[int]) -> list[TaskState]:
    done = {t.plan["key"]: t for t in state.tasks}
    ready = []
    for t in state.tasks:
        if t.status not in OPEN:
            continue
        if t.question:
            q = state.interaction(t.question)
            if q.status == "pending" and now < q.expires_us:
                continue
        if t.status == "waiting_receipt" and t.current in checked:
            continue
        if all(done[k].status not in OPEN for k in t.plan["depends_on"]):
            ready.append(t)
    return ready


def _park_or_finish(state: Checkpoint, now: int, checked: set[int]) -> bool:
    # An answer can race with the unlocked scheduler read. Recheck under the same lock
    # that hands the lease back; never clear a freshly answered question here.
    if _work(state, now, checked):
        return False
    steps = [t for t in state.tasks if t.status != "blocked"]
    statuses = {t.status for t in steps}
    if statuses & OPEN:
        state.lease_until_us = 0
        state.status = "waiting_receipt" if "waiting_receipt" in statuses else "waiting_human"
        state.mark("run.parked")
    elif len(statuses) == 1:
        state.close(steps[0].status, steps[0].reason, now)
    elif "completed" in statuses:
        state.close("partial", "incomplete_tasks", now)
    else:
        state.close("failed", "multiple_stops", now)
    return True


class ReliableRuntime:
    """Trusted one-loop host, scoped to one authenticated principal and partition.

    submit persists, recover drives until parked or terminal. An unconfirmed write
    propagates StoreError: inspect the same run id, never replace it with a new run.
    """

    def __init__(
        self,
        provider: Provider | RoleProviders,
        tools: tuple[Tool, ...],
        *,
        store: RunStore,
        scope: str,
        operator: str,
        revision: str,
        authorize: Authority,
        resolve: Resolver | None = None,
        planning: Planning | None = None,
        lookup: Lookup | None = None,
        obs: Observability | None = None,
        max_runs: int | None = None,
        max_tasks: int | None = None,
        max_tools: int | None = None,
        resources: Resources | None = None,
        resource_user: str | None = None,
        lease_s: float = 15.0,
        reconcile_s: float = 300.0,
    ):
        self._resources = configured(resources, resource_user, max_runs, max_tasks, max_tools)
        self._resource_user = resource_user or operator
        for seconds in (lease_s, reconcile_s):
            _number(seconds, 0, seconds=True)
        if lease_s < 0.1:
            raise ValueError("lease too short")
        self._host = Binding(
            provider,
            tools,
            scope,
            operator,
            revision,
            authorize,
            resolve,
            obs if obs is not None else Observability(),
            planning,
        )
        self._scope, self._store = self._host.scope, store
        self._lease, self._review = micros(lease_s), micros(reconcile_s)
        self._dispatch = Dispatcher(
            self._host, self._edit, self._resources, lookup, self._owned
        )

    async def submit(
        self, tasks: tuple[Task, ...], *, limits: Limits = _DEFAULTS, run_id: int | None = None
    ) -> int:
        planning = self._host.planning
        if planning:
            if type(tasks) is not tuple or tasks:
                raise ValueError("initial planning cannot accept a prebuilt graph")
            tasks = (planning.controller(),)
        binding, valid = await self._host.preflight(tasks, limits)
        if run_id is None:
            run_id = secrets.randbits(63) or 1
        if type(run_id) is not int or not 0 < run_id < 1 << 63:
            raise ValueError("invalid identity")
        steps = [
            TaskState(task_id=2 * i + 1, attempt_id=2 * i + 2, plan=definition(t))
            for i, t in enumerate(tasks)
        ]

        def build(now):
            if not valid():
                raise PermissionError("stale grant")
            raw = Checkpoint(
                format_version="agentx.run/2" if planning else "agentx.run/1",
                planning=Journal(
                    identity=planning.identity(),
                    needs_approval=planning.require_approval,
                    route_only=planning.route_only,
                    max_repairs=planning.max_repairs,
                )
                if planning
                else None,
                scope=self._scope,
                run_id=run_id,
                binding=binding,
                adapter=self._host.adapter(),
                routes=self._host.destinations(),
                limits=asdict(limits),
                tasks=steps,
                created_us=now,
                deadline_us=now + micros(limits.timeout_s),
                reconcile_us=self._review,
                sequence=2 * len(tasks),
            ).model_dump(mode="json")
            if len(encode(raw).encode()) > MAX_BYTES // 2:
                raise ValueError("oversized plan")
            return raw

        await self._store.create(self._scope, run_id, build)
        return run_id

    async def _read(self, rid: int):
        data, now = await self._store.read(self._scope, rid)
        return Checkpoint.load(data, self._scope, rid), now

    async def _edit[T](
        self,
        rid: int,
        action: Callable[[Checkpoint, int], T],
        epoch: int | None = None,
        *,
        valid: Callable[[], bool] | None = None,
    ) -> T:
        @wraps(action)
        def apply(raw, now):
            state = Checkpoint.load(raw, self._scope, rid)
            if epoch is not None:
                if not state.active:
                    return _Stopped
                state.check_time(now)
                if not state.active:
                    raw.update(state.model_dump(mode="json"))
                    return _Stopped
                state.owned(epoch, now)
            if valid is not None and not valid():
                raise PermissionError("stale grant")
            result = action(state, now)
            out = state.model_dump(mode="json")
            if raw.get("retired") and (
                out.get("planning") != raw["planning"] or out.get("retired") != raw["retired"]
            ):
                raise InvalidCheckpoint("approved version is immutable")
            # Protect capacity for terminal flags and late metering. Do not discard
            # trustworthy usage if the just-received material would overflow the row.
            if state.active and len(encode(out).encode()) > MAX_BYTES - 65536:
                previous = Checkpoint.load(raw, self._scope, rid)
                if state.checkpoint in ("model.received", "tool.received"):
                    for c in state.calls:
                        if (
                            c.stage == "received"
                            and previous.invocation(c.call_id).stage != "received"
                        ):
                            c.error = "checkpoint_size"
                            c.result = {"error": c.error}
                            c.result_digest = fingerprint(c.result)
                elif state.checkpoint != "usage.settled":
                    state = previous
                state.close("budget_exhausted", "checkpoint_size", now)
                out, result = state.model_dump(mode="json"), _Stopped
            raw.update(out)
            return result

        result = await self._store.change(self._scope, rid, apply)
        if result is _Stopped:
            raise _Stopped
        return result

    async def _control_read(self, run_id: int):
        valid = self._host.fence(())
        state, now = await self._read(run_id)
        if not valid():
            raise PermissionError("stale grant")
        return state, now

    async def get_status(self, run_id: int):
        state, now = await self._control_read(run_id)
        return state.view(now)

    async def get_result(self, run_id: int):
        state, now = await self._control_read(run_id)
        if state.active:
            return None
        await self._host.verify_all(state)
        self._host.restore(state)
        return tuple(
            dict(
                task_id=t.task_id,
                attempt_id=t.attempt_id,
                status=t.status,
                reason=t.reason,
                answer=t.answer,
                refs=list(t.refs),
            )
            for t in state.tasks
        )

    async def get_plan(self, run_id: int):
        """Authorized journal and lineage for one run. Status alone reveals neither."""
        state, _ = await self._control_read(run_id)
        if not state.planning:
            return None
        tasks = await self._host.verify_all(state)
        ctx = self._host.planning.with_answers(state.humans)
        plan = dict(
            **state.planning.model_dump(mode="json"),
            context=ctx.snapshot(),
            lineage=lineage(state, tasks, self._host.tools) if state.retired else [],
        )
        self._host.restore(state)
        return plan

    async def get_reviews(self, run_id: int):
        """Authorized review snapshots, including gaps. Never a domain commit token."""
        state, _ = await self._control_read(run_id)
        await self._host.verify_all(state)
        return tuple(
            dict(task_id=t.task_id, **r.model_dump()) for t in state.tasks for r in t.reviews
        )

    async def get_proposal(self, run_id: int):
        state, _ = await self._control_read(run_id)
        if state.active:
            return None
        await self._host.verify_all(state)
        return proposal(state)

    async def _discover(self, after, limit, unsettled):
        valid = self._host.fence(())
        page = await self._store.discover(
            self._scope, after=after, limit=limit, unsettled=unsettled
        )
        if not valid():
            raise PermissionError("stale grant")
        return page

    async def list_recoverable_runs(self, *, after=0, limit=100):
        return await self._discover(after, limit, False)

    async def list_unsettled_runs(self, *, after=0, limit=100):
        return await self._discover(after, limit, True)

    async def cancel(self, run_id: int) -> bool:
        valid = self._host.fence(())

        def cancel(state, now):
            if not state.active:
                return False
            state.close("cancelled", "cancelled", now)
            return True

        self._resources.bind()
        cancelled = await self._edit(run_id, cancel, valid=valid)
        # A repeated control request also confirms a terminal state, even when
        # the acknowledgement of the original cancellation was lost.
        self._resources._cancel((self._scope, run_id))
        return cancelled

    async def reconcile(self, run_id: int, call_id: int) -> bool:
        """Only approved lookup adapters can meter. This endpoint never resumes work."""
        valid = self._host.fence(())
        state, _ = await self._control_read(run_id)
        if type(call_id) is not int or not any(c.call_id == call_id for c in state.calls):
            raise ValueError("unknown call")
        call = state.invocation(call_id)
        self._host.check_adapter(state)
        if not call.owed or (state.active and call.metered_us and call.receipt_digest):
            return False
        changed = await self._dispatch.meter(state, call)
        # Trusted metering survives revocation in flight. Do not disclose its result.
        if not valid():
            raise PermissionError("stale grant")
        return changed

    async def pending(self, run_id: int):
        state, now = await self._control_read(run_id)
        if not state.active or now >= state.deadline_us:
            return ()
        await self._host.verify_all(state)
        current, now = await self._control_read(run_id)
        if not current.active or now >= current.deadline_us:
            return ()
        self._host.restore(current)
        result = []
        for q in state.humans:
            if q != current.interaction(q.request_id):
                continue
            if q.status != "pending" or now >= q.expires_us:
                continue
            result.append(
                q.model_dump(
                    exclude={
                        "grant",
                        "binding",
                        "responded_by",
                        "approved",
                        "answer",
                    }
                )
            )
        return tuple(result)

    async def respond(
        self,
        run_id: int,
        request_id: int,
        *,
        approved: bool | None = None,
        answer: str | None = None,
    ):
        self._host.authorized()
        if type(request_id) is not int:
            raise ValueError("not pending")
        state, now = await self._control_read(run_id)
        q = state.interaction(request_id)
        if q.status != "pending" or now >= q.expires_us:
            raise ValueError("not pending")
        tasks = await self._host.verify_all(state)
        if q.kind == "approval":
            if type(approved) is not bool or answer is not None:
                raise ValueError("decision required")
            step = state.task(q.task_id)
            if state.planning and step.task_id == 1:
                if approved:
                    check_balance(state)
            else:
                ready = prepare_tool(tasks[q.task_id], self._host.tools, step)
                if ready.key != q.fingerprint or ready.arguments != q.arguments:
                    raise PermissionError("stale approval")
        else:
            if approved is not None:
                raise ValueError("clarification required")
            _text(answer, 4096)

        valid = self._host.fence(tasks.values())

        def respond(current, at):
            if current.binding != state.binding:
                raise PermissionError("stale grant")
            asked = current.interaction(request_id)
            if (
                not current.active
                or asked != q
                or asked.status != "pending"
                or at >= asked.expires_us
            ):
                raise ValueError("not pending")
            if current.planning and asked.task_id == 1 and approved:
                check_balance(current)
            asked.status = "answered"
            asked.responded_us, asked.responded_by = at, self._host.operator
            asked.approved, asked.answer = approved, answer
            current.mark("human.responded")

        with self._host.obs.span(
            "runtime.human", run_id=run_id, task_id=q.task_id, attempt_id=q.attempt_id
        ):
            await self._edit(run_id, respond, valid=valid)

    def _claim(self, state: Checkpoint, now: int):
        if not state.active:
            return None
        if state.lease_until_us > now:
            raise Busy("active lease")
        for t in state.tasks:
            state.detach(t)
        state.check_time(now)
        if not state.active:
            return None
        state.epoch += 1
        state.lease_until_us = min(state.deadline_us, now + self._lease)
        state.status = "running"
        state.mark("run.claimed")
        return state.epoch

    async def _keep(self, rid: int, epoch: int, done: asyncio.Event, group: WaitGroup):
        def renew(state, now):
            state.lease_until_us = min(state.deadline_us, now + self._lease)

        while not done.is_set():
            try:
                await asyncio.wait_for(done.wait(), self._lease / 3_000_000)
            except TimeoutError:
                try:
                    await self._edit(rid, renew, epoch)
                except _Stopped:
                    group.stop()
                    return
                except Busy:
                    group.stop(Busy)
                    return
                except BaseException:
                    # A lost renewal cannot leave a stale owner waiting on an
                    # unrelated provider. The driver joins this task in finally.
                    group.stop()
                    raise

    async def recover(self, run_id: int, *, queue_timeout_s: float | None = None):
        """Schedule until parked or terminal. A shorter initial wait may return Busy.

        Run admission occurs before claiming or renewing a lease. Only the database
        clock determines deadline expiry. Time spent in any permit queue is not refunded.
        """
        if queue_timeout_s is not None:
            _number(queue_timeout_s, 0, seconds=True)
        valid = self._host.fence(())
        with self._resources._register((self._scope, run_id)) as group:
            return await self._admit(run_id, queue_timeout_s, group, valid)

    async def _admit(self, run_id, queue_timeout_s, group, valid):
        if not self._resources._available(self._resource_user):
            state, now = await self._control_read(run_id)
            if not state.active:
                return await self.get_status(run_id)
            if now < state.lease_until_us:
                raise Busy("active lease")
            remaining = (state.deadline_us - now) / 1_000_000
            queue_timeout_s = min(queue_timeout_s or remaining, remaining)
        epoch = None
        try:
            async with self._resources._permit(
                "runs", user=self._resource_user, group=group, timeout=queue_timeout_s
            ):
                self._host.authorized()
                epoch = await self._edit(run_id, self._claim, valid=valid)
                if epoch is not None:
                    with self._host.obs.span("runtime.run", run_id=run_id):
                        done = asyncio.Event()
                        pulse = asyncio.create_task(self._keep(run_id, epoch, done, group))
                        try:
                            await self._drive(run_id, epoch, group)
                        except _Stopped:
                            pass
                        finally:
                            done.set()
                            await pulse
        except QueueCancelled:
            pass  # A control request or heartbeat observed a terminal state.
        except QueueExpired:
            await self._queue_timeout(run_id, epoch, valid)
        return await self.get_status(run_id)

    async def _queue_timeout(self, rid, epoch, valid):
        self._host.authorized()

        def check(s, n):
            if s.active and n >= s.deadline_us:
                for task in s.tasks:
                    s.detach(task)
                s.check_time(n)
            elif s.active and s.epoch == epoch and n < s.lease_until_us:
                # Host elapsed time and DB time can differ. Yield our own lease
                # after an interrupted scheduling pass without extending a deadline.
                s.lease_until_us = 0
            return s.active

        if await self._edit(rid, check, valid=valid):
            raise Busy("resource queue timeout")

    async def _owned(self, rid, epoch):
        state, now = await self._read(rid)
        if not state.active:
            raise _Stopped
        # The absolute deadline also caps the lease. Report the deadline first,
        # including when a task has just waited for a local execution slot.
        if now >= state.deadline_us:
            await self._edit(rid, lambda s, n: s.check_time(n))
            raise _Stopped
        state.owned(epoch, now)
        return state, now

    async def _drive(self, rid, epoch, group):
        checked: set[int] = set()
        while True:
            state, now = await self._owned(rid, epoch)
            deadline = monotonic() + (state.deadline_us - now) / 1_000_000
            try:
                async with asyncio.timeout(deadline - monotonic()):
                    tasks = await self._host.verify_all(state)
            except InvalidCheckpoint:
                raise
            except (TimeoutError, Exhausted):
                await self._edit(
                    rid, lambda s, n: s.close("budget_exhausted", "time", n), epoch
                )
                return
            except Exception:
                await self._edit(rid, lambda s, n: s.close("failed", "permission", n), epoch)
                return
            ready = _work(state, now, checked)
            if not ready:
                if await self._edit(rid, lambda s, n: _park_or_finish(s, n, checked), epoch):
                    return
                continue
            if state.planning:
                ready = ready[: self._host.planning.context.max_parallel]
            results = await asyncio.gather(
                *(
                    self._advance(state, t, tasks[t.task_id], checked, deadline, group)
                    for t in ready
                ),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    async def _advance(self, snapshot, step, task, checked, deadline, group):
        rid, tid, epoch = snapshot.run_id, step.task_id, snapshot.epoch
        if step.question:
            expiry = snapshot.interaction(step.question).expires_us
            deadline -= (snapshot.deadline_us - expiry) / 1_000_000
        try:
            await self._run_step(rid, tid, epoch, task, checked, deadline, group)
        except QueueExpired:
            if not step.question:
                raise

            # Monotonic timers only wake the waiter. Recheck the actual question
            # and DB time under the owner's lock. Do not close sibling tasks.
            def expire(s, n):
                current = s.task(tid)
                if (
                    current.question != step.question
                    or n < s.interaction(step.question).expires_us
                ):
                    return False
                s.close_task(current, "budget_exhausted", "human_timeout", n)
                s.mark("task.budget_exhausted")
                return True

            if not await self._edit(rid, expire, epoch):
                raise

    async def _run_step(self, rid, tid, epoch, task, checked, deadline, group):
        async with self._resources._permit(
            "tasks", group=group, timeout=deadline - monotonic()
        ):
            state, now = await self._owned(rid, epoch)
            step = state.task(tid)

            async def finish(status, reason):
                def stop(s, n):
                    if reason == "overspend":
                        s.frozen = True
                    s.close_task(s.task(tid), status, reason, n)
                    s.mark("task." + status)

                await self._edit(rid, stop, epoch)

            if (state.planning or not (task.review and task.review.level == "global")) and any(
                t.plan["key"] in task.depends_on and t.status != "completed"
                for t in state.tasks
            ):
                await finish("blocked", "dependency")
                return
            if step.question and now >= state.interaction(step.question).expires_us:
                await finish("budget_exhausted", "human_timeout")
                return
            with self._host.obs.span("runtime.task", task_id=tid, attempt_id=step.attempt_id):
                try:
                    await self._dispatch.advance(state, step, task, now, checked, group)
                except Exhausted as error:
                    await finish("budget_exhausted", error.args[0])
                except ModelError as error:
                    raw = error.args[0] if error.args and type(error.args[0]) is str else ""
                    code = ModelError(raw).args[0]
                    limited = code in ("budget", "context", "overspend")
                    await finish("budget_exhausted" if limited else "failed", code)
                except PermissionError:
                    await finish("failed", "permission")
