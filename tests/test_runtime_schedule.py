"""Single-process admission, concurrency and deterministic cancellation points."""

import asyncio
import gc
import weakref
from dataclasses import replace

import pytest
from test_runtime import BASE, PLAN, Script, action, batch, execute, manual, read

from agentx.llm import FakeModel, ModelError, Reply, decode
from agentx.runtime import Limits, Runtime, Status, Task
from agentx.runtime.budget import Ledger


@pytest.mark.asyncio
async def test_dag_fork_join_waits_for_both_and_isolates_each_attempt():
    entered = []
    ready = asyncio.Barrier(2)

    class Both(FakeModel):
        async def generate(self, r):
            data = decode(r.data)
            goal = data["goal"]
            entered.append(goal)
            if goal in ("left", "right") and data["iteration"] == 1:
                await ready.wait()
                return await FakeModel(
                    lambda r: batch(read(1 if goal == "left" else 2))
                ).generate(r)
            if goal in ("left", "right"):
                expected = "p1" if goal == "left" else "p2"
                assert [it["ref"] for it in data["items"]] == [expected]
            else:
                assert not data["items"] and not data["feedback"]
            return await super().generate(r)

    rt = Runtime(Both(lambda r: action()), (BASE,), max_tasks=2)
    graph = tuple(
        Task(key, key, ("read",), depends_on=deps)
        for key, deps in (
            ("join", ("left", "right")),
            ("right", ("start",)),
            ("left", ("start",)),
            ("start", ()),
        )
    )
    async with asyncio.timeout(3):
        result = await rt.wait(rt.submit(graph))
    assert result.status == Status.COMPLETED
    assert entered[0] == "start" and entered[-1] == "join"
    assert entered.count("left") == entered.count("right") == 2
    assert len({t.attempt_id for t in result.tasks}) == 4
    assert all(t.started_at and t.ended_at for t in result.tasks)
    joined, right, left, start = result.tasks
    assert start.ended_at <= min(left.started_at, right.started_at)
    assert joined.started_at >= max(left.ended_at, right.ended_at)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["insufficient", "invalid_output"])
async def test_unsatisfied_predecessors_cannot_unlock_the_join(failure):
    def answer(req):
        if decode(req.data)["goal"] == "blocked":
            return action("insufficient" if failure == "insufficient" else "invent")
        return action()

    rt = Runtime(FakeModel(answer), ())
    tasks = (
        Task("a", "blocked", ()),
        Task("b", "skip", (), depends_on=("a",)),
        Task("c", "ok", ()),
        Task("d", "skip", (), depends_on=("c", "b")),
    )
    result = await rt.wait(rt.submit(tasks))
    assert result.status == Status.PARTIAL
    assert result.budget.calls == 2
    a, b, c, d = result.tasks
    assert a.reason == failure and c.status == Status.COMPLETED
    assert b.status == d.status == Status.BLOCKED
    assert b.started_at is d.started_at is None


@pytest.mark.asyncio
async def test_graph_validation_and_provider_preflight_before_scheduling():
    model = Script()
    runtime = Runtime(model, (BASE,))
    for invalid in (
        (),
        (PLAN, PLAN),
        (replace(PLAN, depends_on=("x",)),),
        (replace(PLAN, tools=("uninstalled",)),),
        (replace(PLAN, depends_on=("b",)), Task("b", "cycle", (), depends_on=("check",))),
    ):
        with pytest.raises(ValueError):
            runtime.submit(invalid)

    def reject(limits):
        raise ModelError("configuration")

    model.validate_limits = reject
    with pytest.raises(ModelError):
        runtime.submit((PLAN,))
    assert not model.requests
    with pytest.raises(ValueError):
        Runtime(model, (BASE, BASE))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tools": True},
        {"tokens": -1},
        {"model_timeout_s": float("inf")},
        {"timeout_s": float("nan")},
        {"output_tokens": -1},
        {"input_bytes": 70000},
        {"input_micros": 1},
        {"allow_unreported_model": 1},
        {"max_stalls": False},
    ],
)
def test_budget_configuration_fails_closed(kwargs):
    with pytest.raises(ValueError):
        Limits(**kwargs)


def test_no_double_credit_on_repeat_settlement_and_freeze_on_overspend():
    ledger = Ledger(Limits(max_cost_micros=300_000, input_micros=2, output_micros=8))
    ledger.reserve(1)
    with pytest.raises(ValueError):
        ledger.reserve(1)
    reply = Reply("", "model", 200, 9)
    assert ledger.snapshot().held_micros == 65536 * 2 + 2048 * 6
    with pytest.raises(ValueError):
        ledger.settle(2, reply)
    ledger.settle(1, reply)
    first = ledger.snapshot()
    assert first.remaining_micros == 300_000 - 472
    assert first.remaining_tokens == 524288 - 209
    ledger.settle(1, reply)
    assert ledger.snapshot() == first


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "maxima,reason",
    [
        (dict(max_iterations=0), "iterations"),
        (dict(max_calls=0), "calls"),
        (dict(tokens=65535), "tokens"),
        (dict(input_bytes=20), "context"),
        (dict(input_micros=2, output_micros=8, max_cost_micros=143359), "cost"),
    ],
)
async def test_preflight_exhaustion_has_no_billable_attempt(maxima, reason):
    script = Script(action())
    result = await execute(script, **maxima)
    assert result.status == Status.EXHAUSTED and result.reason == reason
    assert result.budget.calls == 0 and not script.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "constraint,reason",
    [
        (dict(max_calls=1), "calls"),
        (dict(max_iterations=1), "iterations"),
        (dict(tokens=65536), "tokens"),
        (dict(input_micros=2, output_micros=8, max_cost_micros=143360), "cost"),
    ],
)
async def test_only_one_task_can_take_the_last_reservation(constraint, reason):
    started = asyncio.Event()
    release = asyncio.Event()

    class Hold(FakeModel):
        async def generate(self, r):
            started.set()
            await release.wait()
            return await super().generate(r)

    rt = Runtime(Hold(lambda r: action()), ())
    async with asyncio.timeout(3):
        rid = rt.submit(
            tuple(Task(str(i), "race", ()) for i in range(6)), limits=Limits(**constraint)
        )
        await started.wait()
        async for event in rt.watch(rid):
            if event.kind == "budget.exhausted":
                assert event.reason == reason
                break
        assert rt.get_status(rid).budget.held_tokens == 65536
        release.set()
        result = await rt.wait(rid)
    assert result.status == Status.PARTIAL and result.budget.calls == 1
    assert sum(step.status == Status.COMPLETED for step in result.tasks) == 1
    assert result.budget.held_tokens == 0


@pytest.mark.asyncio
async def test_parallel_read_cap_and_last_tool_credit():
    active = peak = 0
    together = asyncio.Barrier(2)

    async def tracked(args):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if args.page <= 2:
            await together.wait()
        active -= 1
        return await manual(args)

    provider = Script(batch(*(read(i) for i in range(1, 5))), action(refs=["p1", "p4"]))
    rt = Runtime(provider, (replace(BASE, invoke=tracked),), max_tools=2)
    async with asyncio.timeout(3):
        result = await rt.wait(rt.submit((PLAN,)))
    assert result.status == Status.COMPLETED and peak == 2 and active == 0
    assert result.budget.tools == 4

    charged = []

    async def paid(args):
        charged.append(args.page)
        return await manual(args)

    result = await execute(
        Script(batch(read(), read(2))),
        replace(BASE, invoke=paid, cost_micros=3),
        max_cost_micros=3,
    )
    assert result.status == Status.EXHAUSTED and result.reason == "cost"
    assert len(charged) == 1 and result.budget.cost_micros == 3
    result = await execute(
        Script(batch(read(), read(2))), replace(BASE, invoke=paid), max_tools=1
    )
    assert len(charged) == 2 and result.reason == "tools"


@pytest.mark.asyncio
async def test_admission_queue_time_counts_and_cancelling_a_subscriber_is_safe():
    first = asyncio.Event()
    release = asyncio.Event()

    class Wait(FakeModel):
        async def generate(self, r):
            first.set()
            await release.wait()
            return await super().generate(r)

    rt = Runtime(Wait(lambda r: action()), (BASE,), max_runs=1)
    async with asyncio.timeout(3):
        run_id = rt.submit((PLAN,))
        await first.wait()
        observer = asyncio.create_task(rt.wait(run_id))
        await asyncio.sleep(0)
        observer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await observer
        assert rt.get_result(run_id) is None
        with pytest.raises(RuntimeError):
            rt.forget(run_id)
        queued = rt.submit((PLAN,), limits=Limits(timeout_s=0.05))
        assert rt.get_status(queued).status == Status.QUEUED
        expired = await rt.wait(queued)
        assert expired.reason == "time" and expired.budget.calls == 0
        release.set()
        assert (await rt.wait(run_id)).status == Status.COMPLETED


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["before", "model", "tool", "deadline"])
async def test_cancel_drains_children_holds_unknown_usage_and_releases_slots(location):
    active = asyncio.Event()
    cleaned = []

    async def hold():
        active.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.append(True)

    async def tool(args):
        await hold()

    class Provider(FakeModel):
        async def generate(self, r):
            if decode(r.data)["goal"] == "recover":
                return await FakeModel(lambda r: action()).generate(r)
            if location == "model":
                await hold()
            return await super().generate(r)

    rt = Runtime(
        Provider(lambda r: batch(read())),
        (replace(BASE, invoke=tool),),
        max_runs=1,
        max_tasks=1,
        max_tools=1,
    )
    async with asyncio.timeout(3):
        rid = rt.submit((PLAN,), limits=Limits(timeout_s=0.2 if location == "deadline" else 5))
        if location != "before":
            await active.wait()
        if location != "deadline":
            assert rt.cancel(rid) and not rt.cancel(rid)
        stopped = await rt.wait(rid)
        recovered = await rt.wait(rt.submit((replace(PLAN, goal="recover"),)))
    assert stopped.status == (Status.EXHAUSTED if location == "deadline" else Status.CANCELLED)
    assert stopped.budget.held_tokens == (65536 if location == "model" else 0)
    assert recovered.status == Status.COMPLETED and not rt.cancel(rid)
    assert cleaned == ([] if location == "before" else [True])


@pytest.mark.asyncio
async def test_active_runs_and_attempt_state_are_independent_and_released():
    barrier = asyncio.Barrier(2)

    class Simultaneous(FakeModel):
        async def generate(self, r):
            await barrier.wait()
            return await super().generate(r)

    def decide(req):
        data = decode(req.data)
        page = 1 if data["goal"] == "a" else 2
        if not data["feedback"]:
            return batch(read(page))
        assert [item["ref"] for item in data["items"]] == [f"p{page}"]
        return action(refs=[f"p{page}"])

    class Checker:
        async def __call__(self, items):
            return True

    rt = Runtime(Simultaneous(decide), (BASE,), max_runs=2)
    checker = Checker()
    ref = weakref.ref(checker)
    ids = [rt.submit((replace(PLAN, goal=side, verify=checker),)) for side in "ab"]
    del checker
    async with asyncio.timeout(3):
        left, right = await asyncio.gather(*(rt.wait(id_) for id_ in ids))
    assert left.run_id != right.run_id
    assert left.tasks[0].refs == ("p1",) and right.tasks[0].refs == ("p2",)
    gc.collect()
    assert ref() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["model", "tool"])
@pytest.mark.parametrize("first", ["deadline", "cancel"])
async def test_single_call_timeout_and_run_cancel_never_interrupt_async_cleanup(target, first):
    entered = asyncio.Event()
    draining = asyncio.Event()
    release = asyncio.Event()
    history = []

    async def block():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            history.append("closing")
            draining.set()
            await release.wait()
            history.append("closed")

    class Model(FakeModel):
        async def generate(self, request):
            if target == "model":
                await block()
            return await super().generate(request)

    async def tool(args):
        await block()

    model = Model(lambda _: batch(read()))
    runtime = Runtime(model, (replace(BASE, invoke=tool, timeout_s=0.05),))
    rid = runtime.submit((PLAN,), limits=Limits(model_timeout_s=0.05))
    async with asyncio.timeout(3):
        await entered.wait()
        if first == "cancel":
            assert runtime.cancel(rid)
        await draining.wait()
        if first == "deadline":
            assert runtime.cancel(rid)
        await asyncio.sleep(0.075)
        assert runtime.get_result(rid) is None
        release.set()
        result = await runtime.wait(rid)
    assert result.status == Status.CANCELLED
    assert history == ["closing", "closed"]
    assert result.budget.calls == 1 and result.budget.tools == (target == "tool")
    assert result.budget.held_tokens == (65_536 if target == "model" else 0)
