"""Authenticated host API for ordered business turns and out-of-band controls."""

import secrets
from collections.abc import Callable
from dataclasses import replace

from agentx.llm import encode, fingerprint
from agentx.observability import Observability
from agentx.runtime import Busy, ReliableRuntime, Resources
from agentx.runtime.checkpoint import OPEN, micros
from agentx.runtime.store import InvalidCheckpoint
from agentx.sessions.model import (
    MAX_TURNS,
    Context,
    Edit,
    Exchange,
    Message,
    OrderConflict,
    Plan,
    Principal,
    Request,
    Run,
    Session,
    State,
    Store,
    identity,
    text,
)


def _new_id() -> int:
    return secrets.randbelow((1 << 63) - 1) + 1


class _Expired(Exception):
    pass


class Sessions:
    """One trusted principal, one application. Multiple facades share the pool and Resources.

    authorize and plan are fast, synchronous host functions. The former must change
    on permission or source-generation changes. plan must reconstruct a fixed DAG
    for this turn without I/O. Never derive permissions from free text.
    """

    def __init__(
        self,
        principal: Principal,
        *,
        authorize: Callable[[], str | None],
        revision: str,
        store: Store,
        resources: Resources,
        plan: Callable[[Context], Plan],
        queue_seconds: int = 900,
        lease_s: float = 15.0,
        reconcile_s: float = 300.0,
        obs: Observability | None = None,
    ):
        if type(principal) is not Principal or not isinstance(resources, Resources):
            raise ValueError("trusted principal and shared resources required")
        if not callable(authorize) or not callable(plan):
            raise ValueError("missing host")
        text(revision)
        if type(queue_seconds) is not int or not 1 <= queue_seconds <= 86400:
            raise ValueError("invalid queue timeout")
        for seconds in (lease_s, reconcile_s):
            if type(seconds) not in (int, float) or not 0.1 <= seconds <= 86400:
                raise ValueError("invalid timeout")
        self._scope, self._user = principal.scope, principal.user
        self._authorize, self._revision, self._plan = authorize, revision, plan
        self._store, self._resources = store, resources
        self._ttl, self._lease, self._review = micros(queue_seconds), lease_s, reconcile_s
        self._obs = obs if obs is not None else Observability()

    def _grant(self):
        try:
            value = self._authorize()
            text(value, 4096)
            return fingerprint([self._scope, value, self._revision])
        except Exception:
            pass
        raise PermissionError("conversation access denied")

    def _check(self, expected: str):
        if self._grant() != expected:
            raise PermissionError("conversation authorization changed")
        return expected

    async def create(self, *, constraints: str = "", session_id: int | None = None) -> Session:
        text(constraints, 4096, empty=True)
        sid = _new_id() if session_id is None else session_id
        identity(sid)
        grant = self._grant()

        def build(now):
            return State(
                version="agentx.session/1",
                scope=self._scope,
                session_id=sid,
                grant=self._check(grant),
                created_us=now,
                updated_us=now,
                constraints=constraints,
                closed=False,
                active=False,
                messages=[],
            ).model_dump()

        with self._obs.span("session.create"):
            await self._store.create(self._scope, sid, build)
            return await self.get(sid)

    async def _snapshot(self, sid: int) -> tuple[State, int]:
        identity(sid)
        before = self._grant()
        raw, now = await self._store.read(self._scope, sid)
        state = State.load(raw, self._scope, sid)
        self._check(before)
        self._check(state.grant)
        return state, now

    async def _read(self, sid: int) -> State:
        return (await self._snapshot(sid))[0]

    def _edit(self, sid: int, action) -> Edit:
        identity(sid)
        before = self._grant()

        def edit(raw, now):
            state = State.load(raw, self._scope, sid)
            self._check(before)
            self._check(state.grant)
            result = action(state, now)
            state.active = bool(state.head)
            fresh = state.model_dump()
            if fresh != raw:
                fresh["updated_us"] = max(state.updated_us, now)
                State.load(fresh, self._scope, sid)
                raw.update(fresh)
            return result

        return edit

    async def _change(self, sid, action):
        return await self._store.change(self._scope, sid, self._edit(sid, action))

    async def get(self, session_id: int) -> Session:
        return (await self._read(session_id)).view()

    async def list_active(self, *, after=0, limit=100) -> tuple[int, ...]:
        """A scoped restart scan. Do not expose IDs from a superseded grant."""
        return await self.list_sessions(after=after, limit=limit, active_only=True)

    async def list_sessions(self, *, after=0, limit=100, active_only=False) -> tuple[int, ...]:
        """Include closed conversations to rediscover terminal unsettled calls."""
        grant = self._grant()
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("invalid page size")
        visible = []
        while True:
            remaining = limit - len(visible)
            page = await self._store.discover(
                self._scope, after=after, limit=remaining, active_only=active_only
            )
            for sid in page:
                raw, _ = await self._store.read(self._scope, sid)
                if State.load(raw, self._scope, sid).grant == grant:
                    visible.append(sid)
            self._check(grant)
            if not page or len(page) < remaining or len(visible) >= limit:
                return tuple(visible)
            after = page[-1]

    async def submit(
        self, session_id: int, message: str, *, key: str, sequence: int, subject: str = ""
    ) -> Run:
        """Append, never drive inline. Match retries before checking the next sequence."""
        token = Request(key, sequence, message, subject)

        def append(state, now):
            for m in state.messages:
                if m.key == key:
                    if m.request() != token:
                        raise OrderConflict("key reused for another request")
                    return m.view()
            if state.closed or len(state.messages) >= MAX_TURNS:
                raise OrderConflict("closed or full conversation")
            if sequence != len(state.messages) + 1:
                raise OrderConflict("unexpected sequence")
            m = Message(
                key=key,
                sequence=sequence,
                message=message,
                subject=subject,
                run_id=_new_id(),
                submitted_us=now,
                expires_us=now + self._ttl,
            )
            state.messages.append(m)
            # Reserve ample space for every outstanding state transition.
            if len(encode(state.model_dump()).encode()) > 1024 * 1024:
                raise OrderConflict("conversation size")
            return m.view()

        with self._obs.span("session.enqueue"):
            return await self._change(session_id, append)

    def _runtime(self, state: State, m: Message, *, start=False):
        sid = state.session_id
        ctx = state.context(m)
        self._check(state.grant)
        plan = self._plan(ctx)
        if type(plan) is not Plan or type(plan.tasks) is not tuple:
            raise ValueError("invalid turn plan")
        tasks = tuple(ctx.bind(t) for t in plan.tasks)
        planning = plan.planning
        if planning is not None:
            base = planning.context
            if tasks or base.objective != ctx.message:
                raise ValueError("use the original request without a host graph")
            # Trusted factories supply pinned capabilities and sources. Conversation
            # identity, constraints and prior questions come from the ordered row.
            if (
                (base.topic and base.topic != ctx.subject)
                or (base.constraints and base.constraints != ctx.constraints)
                or base.history
            ):
                raise ValueError("conversation context is session-owned")
            planning = replace(
                planning,
                context=replace(
                    base,
                    topic=ctx.subject,
                    constraints=ctx.constraints,
                    history=tuple(
                        encode(dict(question=q, status=status)) for q, status in ctx.previous
                    ),
                ),
            )

        def launch(current, now):
            head = current.head
            if not head or head.run_id != m.run_id or head.status != "queued":
                raise Busy("request no longer at head")
            if now >= head.expires_us:
                raise _Expired
            if current.context(head) != ctx or current.grant != state.grant:
                raise InvalidCheckpoint("conversation context changed")
            head.started_us, head.status = now, "running"

        store = (
            self._store.for_start(self._scope, sid, self._edit(sid, launch))
            if start
            else self._store.runs
        )
        runtime = ReliableRuntime(
            plan.provider,
            plan.tools,
            store=store,
            scope=fingerprint([self._scope, sid]),
            operator=self._user,
            revision=self._revision,
            authorize=lambda: self._check(state.grant),
            resolve=None if planning else (lambda rid: tasks if rid == m.run_id else ()),
            planning=planning,
            lookup=plan.lookup,
            obs=self._obs,
            resources=self._resources,
            resource_user=self._user,
            lease_s=self._lease,
            reconcile_s=self._review,
        )
        return runtime, tasks, plan.limits

    async def _sync(self, sid, rid, status):
        # Only terminal states advance the queue. A stale parking report must
        # never reopen a completed or cancelled request.
        def save(s, _):
            m = s.find(rid)
            if m.status not in OPEN:
                return
            if not m.started_us or s.head is not m or status["run_id"] != rid:
                raise InvalidCheckpoint("unexpected run association")
            if not status["active"]:
                m.status, m.reason = status["status"], status["reason"]

        await self._change(sid, save)

    async def drive(self, session_id: int, *, wait_s: float | None = None):
        """Drain this bounded FIFO until parked or empty. Busy is retriable.

        A new caller may drive another conversation concurrently. No event loop
        task, per-session lock or persistent DB transaction is held while parked.
        """
        if wait_s is not None and (
            type(wait_s) not in (int, float) or not 0 < wait_s < 1 << 62
        ):
            raise ValueError("invalid queue timeout")
        while True:
            state, now = await self._snapshot(session_id)
            m = state.head
            if m is None:
                return None
            rid = m.run_id
            with self._obs.span("session.advance", run_id=rid):
                if not m.started_us and now >= m.expires_us:
                    await self._expire(session_id, rid)
                    continue
                runtime, tasks, limits = self._runtime(state, m, start=not m.started_us)
                if not m.started_us:
                    try:
                        await runtime.submit(tasks, limits=limits, run_id=rid)
                    except _Expired:
                        await self._expire(session_id, rid)
                        continue
                result = await runtime.recover(rid, queue_timeout_s=wait_s)
                await self._sync(session_id, rid, result)
                if result["active"]:
                    return result

    async def _expire(self, sid, rid):
        def stop(s, now):
            m = s.find(rid)
            if m.status == "queued" and now >= m.expires_us:
                m.status, m.reason = "budget_exhausted", "queue_timeout"

        await self._change(sid, stop)

    async def _locate(self, sid: int, rid: int):
        state = await self._read(sid)
        m = state.find(rid)
        runtime = self._runtime(state, m)[0] if m.started_us else None
        return state, m, runtime

    async def get_status(self, session_id: int, run_id: int) -> dict:
        state, m, rt = await self._locate(session_id, run_id)
        if rt is None:
            return dict(
                run_id=run_id,
                status=m.status,
                reason=m.reason,
                active=m.status == "queued",
                calls=[],
                humans=[],
                budget=None,
            )
        status = await rt.get_status(run_id)
        self._check(state.grant)
        return status

    async def _view(self, s, m):
        if m.started_us and m.status in OPEN:
            info = await self._runtime(s, m)[0].get_status(m.run_id)
            return replace(m.view(), status=info["status"], reason=info["reason"])
        return m.view()

    async def list_runs(self, session_id: int) -> tuple[Run, ...]:
        s = await self._read(session_id)
        out = [await self._view(s, m) for m in s.messages]
        self._check(s.grant)
        return tuple(out)

    async def get_history(self, session_id: int) -> tuple[Exchange, ...]:
        """Reverify candidates via the originating run. No second cache of evidence."""
        state = await self._read(session_id)
        rows = []
        for m in state.messages:
            run = await self._view(state, m)
            candidates = ()
            if m.started_us and run.status in (
                "completed",
                "insufficient_information",
                "partial",
            ):
                rt = self._runtime(state, m)[0]
                candidates = tuple(
                    result
                    for result in (await rt.get_result(m.run_id) or ())
                    if result["status"] in ("completed", "insufficient_information")
                )
            subject = state.context(m).subject if m.started_us else m.subject
            rows.append(Exchange(run, m.message, subject, candidates))
        self._check(state.grant)
        return tuple(rows)

    async def get_plan(self, session_id: int, run_id: int) -> dict | None:
        state, _, rt = await self._locate(session_id, run_id)
        journal = await rt.get_plan(run_id) if rt else None
        self._check(state.grant)
        return journal

    async def get_reviews(self, session_id: int, run_id: int) -> tuple[dict, ...]:
        state, _, rt = await self._locate(session_id, run_id)
        rows = await rt.get_reviews(run_id) if rt else ()
        self._check(state.grant)
        return rows

    async def get_proposal(self, session_id: int, run_id: int) -> dict | None:
        state, _, rt = await self._locate(session_id, run_id)
        proposal = await rt.get_proposal(run_id) if rt else None
        self._check(state.grant)
        return proposal

    async def pending(self, session_id: int, run_id: int) -> tuple[dict, ...]:
        state, _, rt = await self._locate(session_id, run_id)
        result = await rt.pending(run_id) if rt else ()
        self._check(state.grant)
        return result

    async def respond(
        self,
        session_id: int,
        run_id: int,
        request_id: int,
        *,
        approved: bool | None = None,
        answer: str | None = None,
    ):
        """Record one control reply. The caller can drive the same queue again."""
        _, m, rt = await self._locate(session_id, run_id)
        if rt is None or m.status not in OPEN:
            raise ValueError("no pending interaction")
        with self._obs.span("session.control", run_id=run_id):
            await rt.respond(run_id, request_id, approved=approved, answer=answer)

            def touch(s, now):
                s.updated_us = max(now, s.updated_us)

            await self._change(session_id, touch)

    async def cancel(self, session_id: int, run_id: int) -> bool:
        identity(run_id)

        def drop(s, _):
            m = s.find(run_id)
            if m.status not in OPEN:
                return False
            if not m.started_us:
                m.status, m.reason = "cancelled", "cancelled"
                return True
            return None

        with self._obs.span("session.control", run_id=run_id):
            done = await self._change(session_id, drop)
            if done is not None:
                return done
            _, _, rt = await self._locate(session_id, run_id)
            changed = await rt.cancel(run_id)
            await self._sync(session_id, run_id, await rt.get_status(run_id))
            return changed

    async def reconcile(self, session_id: int, run_id: int, call_id: int) -> bool:
        """This path remains available after closing the conversation."""
        _, _, rt = await self._locate(session_id, run_id)
        if rt is None:
            raise ValueError("no calls")
        return await rt.reconcile(run_id, call_id)

    async def close(self, session_id: int):
        def close(s, _):
            if s.head:
                raise Busy("finish or cancel outstanding requests first")
            s.closed = True

        with self._obs.span("session.control"):
            await self._change(session_id, close)
