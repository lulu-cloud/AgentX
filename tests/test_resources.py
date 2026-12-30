"""One event loop, multiple trusted gateways. DB clock is controlled by the test."""

import asyncio
from contextvars import ContextVar
from dataclasses import replace

import pytest
from test_reliable_runtime import ASK, BASE, FINISH, LIMITS, PAGE, PLAIN, READ, Local, Script

from agentx.llm import FakeModel, Reply, encode
from agentx.runtime import Busy, Policy, Resources, Runtime, Task
from agentx.runtime.store import StoreError

pytestmark = pytest.mark.asyncio
SIMPLE = Task("query", "Inspect", ())


async def until(condition):
    # All peers are local coroutines driven by this same loop, no network or timers.
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0)
    pytest.fail("expected queue transition did not occur")


def idle(r):
    assert not r._groups and not r._gates["runs"].held
    for k in ("runs", "tasks", "models", "tools"):
        row = r.snapshot()[k]
        assert row["active"] == row["waiting"] == 0
        assert row["peak"] <= row["limit"]


async def test_cross_gateway_admission_skips_saturated_user_but_respects_model_cap():
    owner = ContextVar("owner", default="first")
    events, answers = [], []
    release, started = asyncio.Event(), asyncio.Event()

    async def block(_):
        started.set()
        await release.wait()
        return Reply(encode(PLAIN), "test", 100, 20)

    def observe(kind, event):
        events.append((owner.get(), kind, event))
        raise RuntimeError("diagnostic failure")

    r = Resources(max_runs=2, per_user=1, max_tasks=2, max_models=1, on_change=observe)
    a = Script(block).host(Local(), resources=r, resource_user="private-alice")
    rid = await a.submit((SIMPLE,))
    first = asyncio.create_task(a.recover(rid))
    await until(started.is_set)

    def submit(user, name):
        gateway = Runtime(
            FakeModel(lambda req: answers.append(name) or PLAIN),
            (),
            resources=r,
            resource_user=user,
        )
        owner.set(name)
        return gateway, gateway.submit((SIMPLE,), operator=name)

    second, r2 = submit("private-alice", "second")
    await until(lambda: r.snapshot()["runs"]["waiting"] == 1)
    third, r3 = submit("bob", "third")
    await until(lambda: r.snapshot()["models"]["waiting"] == 1)
    assert not answers
    assert r.snapshot()["tasks"]["active"] == r.snapshot()["runs"]["active"] == 2
    assert third.get_status(r3).budget.calls == 0
    release.set()
    async with asyncio.timeout(3):
        assert (await first)["status"] == "completed"
        assert (await third.wait(r3)).status == (await second.wait(r2)).status == "completed"
    assert answers == ["third", "second"]
    assert ("second", "runs", "queued") in events and ("third", "models", "queued") in events
    snap = r.snapshot()
    assert "private-alice" not in repr(snap)
    assert snap["models"]["peak"] == snap["per_user"]["peak"] == 1
    assert snap["models"]["admitted"] == 3
    assert snap["runs"]["wait_s"] >= snap["runs"]["max_wait_s"] > 0
    snap["runs"]["limit"] = 100
    assert r.snapshot()["runs"]["limit"] == 2
    idle(r)


async def test_volatile_and_durable_gateways_share_real_tool_slots_and_can_park():
    r = Resources(max_runs=2, max_tools=1)
    blocked, release = asyncio.Event(), asyncio.Event()
    script = Script(READ, FINISH)

    async def read(args):
        blocked.set()
        await release.wait()
        return (PAGE,)

    actions = iter((ASK, READ, FINISH))
    a = Runtime(FakeModel(lambda req: next(actions)), (script.tool(invoke=read),), resources=r)
    rid = a.submit((BASE,))
    await until(lambda: a.pending(rid))
    idle(r)
    a.respond(rid, a.pending(rid)[0].request_id, answer="morning")
    await until(blocked.is_set)
    b = script.host(Local(), resources=r)
    other = await b.submit((BASE,))
    job = asyncio.create_task(b.recover(other))
    await until(lambda: r.snapshot()["tools"]["waiting"] == 1)
    assert not script.hits and len((await b.get_status(other))["calls"]) == 1
    release.set()
    async with asyncio.timeout(3):
        assert (await a.wait(rid)).status == (await job)["status"] == "completed"
    assert len(script.hits) == 1 and r.snapshot()["tools"]["peak"] == 1
    idle(r)


@pytest.mark.parametrize("kind", ["runs", "tasks", "models", "tools"])
async def test_cancel_queued_run_leaves_no_liability_or_permit(kind):
    r = Resources(max_runs=1, max_tasks=1, max_models=1, max_tools=1)
    db, script = Local(), Script(READ, FINISH)
    a = script.host(db, resources=r)
    rid = await a.submit((BASE,))
    async with r._permit(kind, user="other"):
        job = asyncio.create_task(a.recover(rid))
        await until(lambda: r.snapshot()[kind]["waiting"] == 1)
        before = await a.get_status(rid)
        assert len(before["calls"]) == int(kind == "tools")
        assert not script.hits
        assert await script.host(db, resources=r).cancel(rid)
        async with asyncio.timeout(3):
            after = await job
        assert after["status"] == "cancelled" and after["calls"] == before["calls"]
        assert r.snapshot()[kind]["waiting"] == 0
    idle(r)


async def test_cancel_targets_only_this_scope_and_operator_even_with_same_run_number():
    db, r = Local(), Resources(max_models=1)
    a, b = Script(PLAIN), Script(PLAIN)
    hosts = [a.host(db, resources=r), b.host(db, resources=r, operator="other")]
    async with r._permit("models"):
        for host in hosts:
            await host.submit((SIMPLE,), run_id=1)
        jobs = [asyncio.create_task(host.recover(1)) for host in hosts]
        await until(lambda: r.snapshot()["models"]["waiting"] == 2)
        assert await hosts[0].cancel(1)
        await until(jobs[0].done)
        assert jobs[0].result()["status"] == "cancelled" and not jobs[1].done()
        assert r.snapshot()["models"]["waiting"] == 1
    assert (await jobs[1])["status"] == "completed"
    assert not a.calls and len(b.calls) == 1
    idle(r)


async def test_short_admission_timeout_or_caller_cancellation_does_not_claim_or_reset_clock():
    db, script, r = Local(), Script(PLAIN), Resources(max_runs=1)
    a = script.host(db, resources=r)
    rid = await a.submit((SIMPLE,))
    initial = await a.get_status(rid)
    async with r._permit("runs", user="other"):
        with pytest.raises(Busy, match="resource queue timeout"):
            await a.recover(rid, queue_timeout_s=0.01)
        job = asyncio.create_task(a.recover(rid))
        await until(lambda: r.snapshot()["runs"]["waiting"] == 1)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert await a.get_status(rid) == initial and not script.calls
    done = await a.recover(rid)
    assert done["status"] == "completed" and done["deadline_us"] == initial["deadline_us"]
    assert r.snapshot()["runs"]["queued"] == 2
    idle(r)


@pytest.mark.parametrize("kind", ["runs", "tasks", "models"])
async def test_queue_does_not_extend_database_deadline(kind):
    db, script, r = Local(), Script(PLAIN), Resources(max_runs=1, max_tasks=1, max_models=1)
    a = script.host(db, resources=r)
    rid = await a.submit((SIMPLE,))
    async with r._permit(kind, user="other"):
        job = asyncio.create_task(a.recover(rid))
        await until(lambda: r.snapshot()[kind]["waiting"] == 1)
        db.now = db.row()["deadline_us"]
    status = await job
    assert status["status"] == "budget_exhausted" and not status["calls"] and not script.calls
    idle(r)


@pytest.mark.parametrize("changed", ["approval", "grant", "authority"])
async def test_no_durable_intent_after_an_approval_expires_or_a_grant_changes_in_queue(changed):
    db, script, r = Local(), Script(READ, FINISH), Resources(max_tools=1)
    tool = script.tool(policy=Policy.REQUIRE_APPROVAL)
    host = script.host(db, resources=r, tool=tool)
    rid = await host.submit((BASE,), limits=replace(LIMITS, human_timeout_s=1))
    assert (await host.recover(rid))["status"] == "waiting_human"
    idle(r)
    [question] = await host.pending(rid)
    await host.respond(rid, question["request_id"], approved=True)
    async with r._permit("tools"):
        job = asyncio.create_task(host.recover(rid))
        await until(lambda: r.snapshot()["tools"]["waiting"] == 1)
        if changed == "approval":
            db.now = question["expires_us"]
        elif changed == "grant":
            script.grant = "v2"
        else:
            script.access = "v2"
    status = await job
    if changed == "approval":
        assert status["reason"] == "human_timeout"
    else:
        assert status["reason"] == "permission"
    assert not script.hits
    assert len(status["calls"]) == 1 and "tool.prepared" not in db.commits
    idle(r)


async def test_handoff_race_immediately_returns_unobserved_permit_to_next_fifo_waiter():
    r, order = Resources(max_runs=1), []

    async def visit(n):
        async with r._permit("runs", user="one"):
            order.append(n)

    async with r._permit("runs", user="other"):
        jobs = [asyncio.create_task(visit(i)) for i in range(4)]
        await until(lambda: r.snapshot()["runs"]["waiting"] == 4)
    # The first grant already occupies capacity but its task has not resumed.
    jobs[0].cancel()
    async with asyncio.timeout(3):
        results = await asyncio.gather(*jobs, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError)
    assert order == [1, 2, 3]
    idle(r)


async def test_invalid_limits_and_mixed_policies_rejected():
    for key in ("max_runs", "max_models", "max_tasks", "max_tools", "per_user"):
        for value in (0, True, 1.5):
            with pytest.raises(ValueError):
                Resources(**{key: value})
    with pytest.raises(ValueError):
        Resources(on_change=until)
    for options in (dict(max_runs=1), dict(resource_user=""), dict(max_tasks=0)):
        with pytest.raises(ValueError):
            Script().host(Local(), resources=Resources(), **options)
        with pytest.raises(ValueError):
            Runtime(FakeModel(lambda req: PLAIN), (), resources=Resources(), **options)


async def test_cancel_wins_even_if_the_pre_queue_read_returns_its_previous_snapshot():
    class Paused(Local):
        async def read(self, scope, run_id):
            result = await super().read(scope, run_id)
            if not stale.is_set():
                stale.set()
                await release.wait()
            return result

    stale, release = asyncio.Event(), asyncio.Event()
    db, script, r = Paused(), Script(PLAIN), Resources(max_runs=1)
    a = script.host(db, resources=r)
    rid = await a.submit((SIMPLE,))
    async with r._permit("runs", user="other"):
        job = asyncio.create_task(a.recover(rid))
        await until(stale.is_set)
        assert await a.cancel(rid)
        release.set()
        await until(lambda: job.done() or r.snapshot()["runs"]["waiting"])
        finished = job.done()
    assert (await job)["status"] == "cancelled" and not script.calls
    assert finished, "cancelled work waited on another run"
    idle(r)


@pytest.mark.parametrize("deadline_elapsed", [True, False])
async def test_inner_wait_expires_without_discarding_database_deadline(deadline_elapsed):
    db, script, r = Local(), Script(PLAIN), Resources(max_models=1)
    host = script.host(db, resources=r)
    rid = await host.submit((SIMPLE,), limits=replace(LIMITS, timeout_s=0.05))
    deadline = db.row()["deadline_us"]
    async with r._permit("models"):
        job = asyncio.create_task(host.recover(rid))
        await until(lambda: r.snapshot()["models"]["waiting"] == 1)
        if deadline_elapsed:
            db.now = deadline
            assert (await job)["status"] == "budget_exhausted"
        else:
            with pytest.raises(Busy, match="resource queue timeout"):
                await job
        assert db.row()["lease_until_us"] == 0 and not script.calls
    result = await host.recover(rid)
    assert result["deadline_us"] == deadline
    assert result["status"] == ("budget_exhausted" if deadline_elapsed else "completed")
    assert len(script.calls) == int(not deadline_elapsed)
    idle(r)


async def test_heartbeat_losing_ownership_retires_its_waiters_only():
    db, script, r = Local(), Script(PLAIN), Resources(max_models=1)
    first = script.host(db, resources=r, lease_s=0.15)
    rid = await first.submit((SIMPLE,))
    async with r._permit("models"):
        stale = asyncio.create_task(first.recover(rid))
        await until(lambda: r.snapshot()["models"]["waiting"] == 1)
        db.now = db.row()["lease_until_us"] + 1
        next_owner = script.host(db, resources=r)
        fresh = asyncio.create_task(next_owner.recover(rid))
        await until(lambda: db.row()["epoch"] == 2)
        async with asyncio.timeout(3):
            with pytest.raises(Busy):
                await stale
        assert not script.calls and r.snapshot()["models"]["waiting"] == 1
    assert (await fresh)["status"] == "completed" and len(script.calls) == 1
    idle(r)


async def test_confirmed_terminal_state_releases_queue_after_lost_cancel_acknowledgement():
    db, script, r = Local(), Script(PLAIN), Resources(max_runs=1)
    host = script.host(db, resources=r)
    rid = await host.submit((SIMPLE,))
    async with r._permit("runs", user="other"):
        job = asyncio.create_task(host.recover(rid))
        await until(lambda: r.snapshot()["runs"]["waiting"])
        db.fail = "run.cancelled"
        with pytest.raises(StoreError):
            await host.cancel(rid)
        assert (await host.get_status(rid))["status"] == "cancelled"
        assert not await host.cancel(rid)
        await until(job.done)
    assert (await job)["status"] == "cancelled" and not script.calls
    idle(r)


async def test_heartbeat_failure_interrupts_own_waiters_and_propagates_original_error():
    class Once(Local):
        async def change(self, scope, rid, edit):
            if edit.__name__ == "renew":
                raise StoreError("lost renewal")
            return await super().change(scope, rid, edit)

    db, script, r = Once(), Script(PLAIN), Resources(max_runs=1, max_models=1)
    host = script.host(db, resources=r, lease_s=0.15)
    rid = await host.submit((SIMPLE,))
    async with r._permit("models"):
        job = asyncio.create_task(host.recover(rid))
        finished, _ = await asyncio.wait([job], timeout=1)
        if job not in finished:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            pytest.fail("renewal failure did not wake the queue")
        with pytest.raises(StoreError, match="lost renewal"):
            await job
        assert not r.snapshot()["models"]["waiting"]
        assert not script.calls and not r.snapshot()["runs"]["active"]
    db.now = db.row()["lease_until_us"] + 1
    assert (await host.recover(rid))["status"] == "completed"
    idle(r)


@pytest.mark.parametrize("kind", ["tasks", "tools"])
async def test_approval_deadline_wakes_waiter_before_an_unrelated_run_releases(kind):
    db, script, r = Local(), Script(READ, FINISH), Resources(max_tools=1, max_tasks=1)
    tool = script.tool(policy=Policy.REQUIRE_APPROVAL)
    host = script.host(db, resources=r, tool=tool)
    rid = await host.submit((BASE,), limits=replace(LIMITS, human_timeout_s=0.10))
    await host.recover(rid)
    [q] = await host.pending(rid)
    await host.respond(rid, q["request_id"], approved=True)
    async with r._permit(kind), asyncio.timeout(1):
        job = asyncio.create_task(host.recover(rid))
        await until(lambda: r.snapshot()[kind]["waiting"] == 1)
        db.now = q["expires_us"]
        # No other task is going to release the blocked gate during this check.
        result = await job
        assert result["reason"] == "human_timeout" and not script.hits
        assert not r.snapshot()["runs"]["active"]
    idle(r)


async def test_model_waiter_sees_settled_sibling_budget():
    release = asyncio.Event()

    async def delayed(_):
        await release.wait()
        return Reply(encode(PLAIN), "test", 100, 20)

    db, script, r = Local(), Script(delayed, PLAIN), Resources(max_models=1)
    api = script.host(db, resources=r)
    limits = replace(LIMITS, tokens=10120, max_cost_micros=22280, max_calls=2, max_iterations=2)
    rid = await api.submit((SIMPLE, replace(SIMPLE, key="second")), limits=limits)
    job = asyncio.create_task(api.recover(rid))
    await until(lambda: r.snapshot()["models"]["waiting"] == 1)
    release.set()
    assert (await job)["status"] == "completed"
    remaining = script.inputs[1]["remaining"]
    assert (remaining["tokens"], remaining["cost_micros"]) == (10000, 22000)


@pytest.mark.parametrize("deny", [True, False])
async def test_answer_expires_while_waiting_for_commit(deny):
    class CrossDeadline(Local):
        async def change(self, scope, rid, edit):
            if edit.__name__ == "answer":
                self.now = self.row()["humans"][0]["expires_us"]
            return await super().change(scope, rid, edit)

    db, script = CrossDeadline(), Script(READ if deny else ASK, FINISH)
    api = script.host(db, tool=script.tool(policy=Policy.REQUIRE_APPROVAL))
    rid = await api.submit((BASE,), limits=replace(LIMITS, human_timeout_s=1))
    await api.recover(rid)
    [q] = await api.pending(rid)
    response = dict(approved=False) if deny else dict(answer="ok")
    await api.respond(rid, q["request_id"], **response)
    info = await api.recover(rid)
    assert info["reason"] == "human_timeout" and info["humans"][0]["status"] == "expired"
    assert not script.hits and len(script.calls) == 1
