"""Split external work at durable boundaries. No store callback awaits an adapter."""

import asyncio
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from time import monotonic

from agentx.llm import ModelError, Provider, Request, fingerprint
from agentx.runtime.assessment import pending
from agentx.runtime.binding import Binding
from agentx.runtime.budget import Exhausted
from agentx.runtime.checkpoint import Busy, Checkpoint, Invocation, TaskState
from agentx.runtime.contracts import Action, RetryableToolError, Task
from agentx.runtime.lifecycle import call_once
from agentx.runtime.planning import flow
from agentx.runtime.receipts import Lookup, Receipt, Ticket, _ticket
from agentx.runtime.resources import Resources, WaitGroup
from agentx.runtime.review import projection
from agentx.runtime.routing import Role, RoleProviders
from agentx.runtime.settlement import (
    Outcome,
    agrees,
    audit_late,
    inspect_receipt,
    items_of,
    receive,
    settle,
)
from agentx.runtime.store import InvalidCheckpoint
from agentx.runtime.tools import _Prepared, prepare_batch
from agentx.runtime.transitions import (
    apply_result,
    approved,
    feedback,
    prepare_tool,
    use_response,
)
from agentx.runtime.work_state import BoundInputs, dump_work


class Dispatcher:
    def __init__(self, host: Binding, edit, resources: Resources, lookup: Lookup | None, owned):
        self.host, self.edit, self.lookup = host, edit, lookup
        self.resources = resources
        self.owned = owned

    async def advance(
        self,
        state: Checkpoint,
        t: TaskState,
        task: Task,
        now: int,
        checked: set[int],
        group: WaitGroup,
    ):
        """One runnable step of one task. The scheduler never overlaps sibling turns
        of this same task. Independent tasks can race for the last reservation.
        """
        if isinstance(task.verify, BoundInputs) and task.verify.over_capacity:
            raise Exhausted("input_capacity")
        # Capture the validated generation before any source read or queue wait.
        # Every forward transition checks it again in its own short transaction.
        current = self.host.restore(state)
        valid = self.host.fence(current.values())
        edit = partial(self.edit, valid=valid)
        run, step, work = self.host.local(state, t, task, now)
        rid, tid, epoch = state.run_id, t.task_id, state.epoch
        await self._verify(run, work, step, first=not t.started_us)
        if not t.started_us:

            def start(s, n):
                current = s.task(tid)
                current.started_us, current.status, current.work = (
                    n,
                    "running",
                    dump_work(work),
                )
                s.mark("task.started")

            await edit(rid, start, epoch)
            return
        control = state.planning and state.retired is None
        if t.current:
            call = state.invocation(t.current)
            if call.stage == "unknown":
                checked.add(call.call_id)
                if not valid():
                    raise PermissionError("stale grant")
                outcome = await self._query(state, call, run.deadline - monotonic())
                await self._commit(state, call.ticket(rid), outcome, run.deadline)
                return
            if call.stage != "received":
                raise InvalidCheckpoint("unexpected dispatch state")
            if control:
                await edit(rid, lambda s, n: flow.apply(s, self.host, n), epoch)
                return
            batch = []
            if call.kind == "model" and not call.error:
                action = Action.model_validate(call.result["action"])
                batch = prepare_batch(
                    task,
                    self.host.tools,
                    action.calls,
                    t.visible,
                    range(1, len(action.calls) + 1),
                )

            def apply(s, n):
                apply_result(s, s.task(tid), work, self.host.tools, n, batch)

            await edit(rid, apply, epoch)
            return
        if control and t.question:
            await edit(rid, lambda s, n: flow.consume(s, self.host, n), epoch)
            return
        if t.question and state.interaction(t.question).approved is not True:

            def answer(s, n):
                use_response(s, s.task(tid), work, n)

            await edit(rid, answer, epoch)
            return
        if t.proposals and not t.ready():

            def update(s, n):
                feedback(s, s.task(tid), work, n)

            await edit(rid, update, epoch)
            return
        # No dispatch liability is created while waiting. Approval, authority,
        # deadline and ownership are rechecked at reserve, intent and confirmation.
        kind = "tools" if t.proposals else "models"
        until = run.deadline
        if t.question:
            expiry = state.interaction(t.question).expires_us
            until -= (state.deadline_us - expiry) / 1_000_000
        async with self.resources._permit(
            kind, group=group, timeout=until - monotonic()
        ) as queued:
            if queued:
                # Other tasks may settle expensive reservations during the wait.
                # Rebuild the visible balance before asking for the next action.
                state, clock = await self.owned(rid, epoch)
                self.host.restore(state)
                run.ledger = state.ledger()
                run.deadline = min(
                    run.deadline, monotonic() + (state.deadline_us - clock) / 1_000_000
                )
                await self._verify(run, work)
            if t.proposals:
                auth = prepare_tool(task, self.host.tools, t)
                await self._send(edit, state, t, run, work, None, {}, auth, checked)
                return
            run.ledger.start_iteration()
            step.iteration += 1
            provider, role, share = self.host.provider, None, None
            review = pending(t)
            if isinstance(provider, RoleProviders):
                if not valid():
                    raise PermissionError("stale grant")
                role = (
                    state.planning.phase if control else review.level if review else "executor"
                )
                routes = provider

                def share(req):
                    # Even sizing can expose the full snapshot. Re-check the
                    # original host generation on every pass and after policy.
                    if not valid():
                        raise PermissionError("stale grant")
                    routes.check(role, req)
                    if not valid():
                        raise PermissionError("stale grant")

                provider = routes.select(role).provider
            with run.obs.span("runtime.context"):
                if control:
                    request = flow.request(state, self.host, run, provider, share)
                    visible = {}
                else:
                    request, _, visible = work.request(
                        run,
                        step,
                        {key: self.host.tools[key] for key in task.tools},
                        provider,
                        review=projection(state, t, work) if task.review else None,
                        deciding=bool(review),
                        check_share=share,
                    )
            await self._send(
                edit,
                state,
                t,
                run,
                work,
                request,
                visible,
                None,
                checked,
                provider,
                role,
                share,
            )

    @staticmethod
    async def _verify(run, work, step=None, *, first=False):
        try:
            async with asyncio.timeout(run.deadline - monotonic()):
                if first:
                    # Freeze passive recall once. Verification is repeated, recall is not.
                    await work.recall(run, step)
                await work.verify(run)
                return
        except (TimeoutError, Exhausted):
            raise Exhausted("time") from None
        except Exception:
            pass
        raise PermissionError("source unavailable")

    async def _send(
        self,
        edit,
        state,
        t,
        run,
        work,
        request: Request | None,
        visible: dict[str, str],
        tool: _Prepared | None,
        checked: set[int],
        provider: Provider | None = None,
        role: Role | None = None,
        share=None,
    ):
        rid, tid, epoch = state.run_id, t.task_id, state.epoch
        key = tool.key if tool else fingerprint(asdict(request))
        kind = "tool" if tool else "model"
        if role:
            # Bind the ordinary receipt ticket to this exact role map and grant.
            key = fingerprint([state.authority, role, key])
            share(request)

        def reserve(s: Checkpoint, n: int):
            step = s.task(tid)
            if step.current:
                raise InvalidCheckpoint("outstanding call")
            ledger = s.ledger()
            cid = s.allocate()
            retry = None
            if tool:
                p = step.ready()
                approved(s, step, tool, n)
                cost = tool.tool.cost_micros
                retry = p.retry_of
                ledger.check_tool(cost, retry is not None)
                name = tool.tool.name
            else:
                ledger.start_iteration()
                subscription = bool(role and s.routes[role].subscription)
                ledger.reserve(cid, subscription=subscription)
                name, cost = provider.name, 0 if subscription else ledger.ceiling
            c = Invocation(
                call_id=cid,
                task_id=tid,
                attempt_id=step.attempt_id,
                iteration=step.iteration + int(not tool),
                kind=kind,
                name=name,
                role=role,
                operation=s.operation(step, step.ready().index if tool else None),
                fingerprint=key,
                retry_of=retry,
                review_target=pending(step).target if pending(step) else "",
                created_us=n,
                reserved_tokens=0 if tool else ledger.limits.call_tokens,
                reserved_micros=cost,
                review_us=s.deadline_us,
            )
            s.calls.append(c)
            step.current = c.call_id
            s.mark(kind + ".prepared")
            return c.ticket(rid)

        ticket = await edit(rid, reserve, epoch)
        cid = ticket.call_id
        await self._verify(run, work)
        ready = self._current(state, t, tool)
        if role:
            share(request)
        run.check()

        def intent(s: Checkpoint, n: int):
            step = s.task(tid)
            c = s.invocation(cid)
            if c.stage != "prepared" or step.current != cid or s.frozen:
                raise InvalidCheckpoint("reservation mismatch")
            c.sent_us, c.stage = n, "sent"
            c.review_us = min(n + s.reconcile_us, s.deadline_us)
            if ready:
                approved(s, step, ready, n, consume=cid)
                step.ready().call_id = cid
                c.metered_us = n  # fixed dispatch fee
            else:
                step.work, step.visible = dump_work(work), visible
                step.iteration += 1
            step.status = "running"
            s.mark(kind + ".sent")
            return c.retry_of

        retry_of = await edit(rid, intent, epoch)
        # Network and user code execute only after durable intent. No blind retries,
        # even if a transport says it timed out before receiving any bytes.

        def confirm(s: Checkpoint, n: int):
            # A process may have been suspended awaiting the intent's COMMIT.
            # Recheck the database generation, cancellation and approval at release.
            c = s.invocation(cid)
            if c.ticket(rid) != ticket or c.stage != "sent" or s.task(tid).current != cid:
                raise InvalidCheckpoint("dispatch changed")
            expiry = s.lease_until_us
            if t.question:
                q = s.interaction(t.question)
                if q.call_id != cid or q.status != "consumed" or n >= q.expires_us:
                    raise Exhausted("human_timeout")
                expiry = min(expiry, q.expires_us)
            return (expiry - n) / 1_000_000

        if work.task.verify is not None:
            # Check cancellation on both sides of potentially slow source I/O.
            # The host generation covers changes during the final DB wait.
            await edit(rid, confirm, epoch)
            if work.task.receives or state.retired:
                # The downstream view is a projection. Recheck the originals too.
                try:
                    async with asyncio.timeout(run.deadline - monotonic()):
                        await self.host.verify_all(state)
                except TimeoutError:
                    raise Exhausted("time") from None
                except InvalidCheckpoint:
                    raise
                except Exception:
                    raise PermissionError("expired sources") from None
            await self._verify(run, work)
        before = monotonic()
        window = await edit(rid, confirm, epoch)
        ready = self._current(state, t, ready)
        if role:
            share(request)
            if fingerprint([state.authority, role, fingerprint(asdict(request))]) != key:
                raise PermissionError("changed request")
        run.check()
        if monotonic() - before >= window:
            raise Busy("dispatch confirmation expired")
        outcome = await self._invoke(
            state, ticket, request, ready, run.deadline, retry_of, provider
        )
        checked.add(cid)
        await self._commit(state, ticket, outcome, run.deadline)

    def _current(self, state, t, tool):
        task = self.host.restore(state)[t.task_id]
        if tool is not None:
            fresh = prepare_tool(task, self.host.tools, t)
            if fresh.key != tool.key or fresh.arguments != tool.arguments:
                raise PermissionError("changed tool arguments")
            return fresh
        return None

    def _inspect(self, state: Checkpoint, ticket: Ticket, receipt: Receipt | None):
        try:
            t = state.task(ticket.task_id)
            # During a new invocation 'state' predates the reservation. A later
            # reconciliation instead uses the original dispatch, never the current phase.
            prior = next((c for c in state.calls if c.call_id == ticket.call_id), None)
            review = pending(t)
            deciding = bool(prior.review_target if prior else review)
            planning = bool(state.planning and ticket.task_id == 1)
            if state.routes and ticket.kind == "model":
                role = (
                    prior.role
                    if prior
                    else state.planning.phase
                    if planning
                    else review.level
                    if review
                    else "executor"
                )
                dest = state.routes[role]
                if dest.name != ticket.name:
                    return Outcome(None, None)
                model, allow = dest.model, dest.allow_unreported
            else:
                model = self.host.provider.model if ticket.kind == "model" else ""
                allow = state.limits["allow_unreported_model"]
            return inspect_receipt(
                ticket,
                receipt,
                reviewed=bool(t.plan.get("review")),
                planning=planning,
                deciding=deciding,
                model=model,
                allow_unreported=allow,
                tool=self.host.tools.get(ticket.name) if ticket.kind == "tool" else None,
            )
        except Exception:
            return Outcome(None, None)

    async def _invoke(self, state, ticket, request, tool, deadline, retry_of, provider):
        obs = self.host.obs
        token = _ticket.set(ticket)
        cap = tool.tool.timeout_s if tool else state.limits["model_timeout_s"]
        end = min(monotonic() + cap, deadline)
        try:
            review = pending(state.task(ticket.task_id))
            stage = (
                obs.span(f"runtime.{review.level}_review", call_id=ticket.call_id)
                if review
                else nullcontext()
            )
            with (
                stage,
                obs.span(
                    f"runtime.{ticket.kind}", call_id=ticket.call_id, retry_of=retry_of
                ) as metrics,
            ):
                async with asyncio.timeout(end - monotonic()) as timer:
                    if tool:
                        items = await call_once(tool.tool.invoke(tool.params))
                        receipt = Receipt(ticket, items=items)
                    else:
                        reply = await call_once(provider.generate(request))
                        receipt = Receipt(ticket, reply=reply)
                outcome = self._inspect(state, ticket, receipt)
                if outcome.usage:
                    metrics.input_tokens, metrics.output_tokens = outcome.usage
                # A blocking adapter can return before the loop runs its timeout callback.
                if outcome.result is not None and (timer.expired() or monotonic() >= end):
                    return Outcome(outcome.usage, {"error": "timeout"}, origin=outcome.digest)
                return outcome
        except ModelError as exc:
            return Outcome(None, None, freeze=not tool and str(exc) == "overspend")
        except RetryableToolError:
            if monotonic() >= end:
                return Outcome(None, {"error": "timeout"})
            if tool:
                return self._inspect(state, ticket, Receipt(ticket, error="retryable"))
            return Outcome(None, None)
        except Exception:
            # Silence is not authoritative failure. Lookup is the only safe next action.
            return Outcome(None, None)
        finally:
            _ticket.reset(token)

    async def _query(self, state, call, remaining):
        if self.lookup is not None and remaining > 0:
            ticket = call.ticket(state.run_id)
            try:
                timeout = min(remaining, state.limits["model_timeout_s"])
                end = monotonic() + timeout
                async with asyncio.timeout(timeout) as timer:
                    receipt = await call_once(self.lookup(ticket))
                if timer.expired() or monotonic() >= end:
                    return Outcome(None, None)
                return self._inspect(state, ticket, receipt)
            except Exception:
                pass
        return Outcome(None, None)

    async def _commit(
        self, state: Checkpoint, ticket: Ticket, outcome: Outcome, deadline: float
    ):
        # Do not admit plaintext on the strength of the pre-dispatch grant.
        # Source I/O happens here, before acquiring the row lock. The host must
        # expose a cheap generation that changes on withdrawal while waiting.
        keep = None
        material = outcome.result is not None and "error" not in outcome.result
        if material:
            try:
                async with asyncio.timeout(deadline - monotonic()):
                    tasks = await self.host.verify_all(
                        state, task_id=ticket.task_id, additions=items_of(outcome.result)
                    )
                    keep = self.host.fence(tasks.values())
            except Exception:
                pass

        def record(s: Checkpoint, n: int):
            c = s.invocation(ticket.call_id)
            if c.ticket(s.run_id) != ticket:
                raise InvalidCheckpoint("unexpected ticket")
            valid = outcome if agrees(c, outcome) else Outcome(None, None)
            if valid.freeze:
                s.frozen = True
                s.mark("usage.frozen")
            settle(s, c, valid, n)
            s.check_time(n)
            # A late invocation may settle usage. Only the current owner may
            # advance this task or turn material into another model decision.
            if (
                s.active
                and state.epoch == s.epoch
                and n < s.lease_until_us
                and c.stage in ("unknown", "sent")
            ):
                if (
                    valid.result is not None
                    and material
                    and (keep is None or s.binding != state.binding or not keep())
                ):
                    valid = Outcome(valid.usage, {"error": "permission"}, origin=valid.digest)
                receive(s, c, valid, n)
            else:
                audit_late(s, c, valid)

        await self.edit(state.run_id, record)

    async def meter(self, state: Checkpoint, call: Invocation):
        outcome = await self._query(state, call, state.limits["model_timeout_s"])
        if not outcome.usage and outcome.result is None:
            return False

        def apply(s: Checkpoint, n: int):
            current = s.invocation(call.call_id)
            if current.ticket(s.run_id) != call.ticket(s.run_id):
                raise InvalidCheckpoint("meter mismatch")
            if not agrees(current, outcome):
                return False
            changed = settle(s, current, outcome, n)
            s.check_time(n)
            return audit_late(s, current, outcome) or changed

        return await self.edit(state.run_id, apply)
