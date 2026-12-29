"""Run permits belong to runnable work. Re-entry must obey the same limits."""

import asyncio
from dataclasses import replace

import pytest
from test_runtime import BASE, PLAN, action, batch, manual, read
from test_runtime_human import APPROVE, ASK, question

from agentx.llm import FakeModel, decode
from agentx.runtime import Limits, Runtime, Status, Task


class Gate(FakeModel):
    """Keep a competing run active until the test releases it."""

    def __init__(self, decide):
        super().__init__(decide)
        self.running = asyncio.Event()
        self.resume = asyncio.Event()
        self.visits = []

    async def generate(self, request):
        data = decode(request.data)
        self.visits.append((data["goal"], data["iteration"]))
        if data["goal"] == "busy":
            self.running.set()
            await self.resume.wait()
            return await FakeModel(lambda _: action()).generate(request)
        return await super().generate(request)


BUSY = Task("hold", "busy", ())


async def _blocked(rt):
    queued = rt.submit((Task("probe", "blocked", ()),), limits=Limits(timeout_s=0.05))
    stopped = await rt.wait(queued)
    assert stopped.reason == "time" and not stopped.budget.calls


@pytest.mark.asyncio
async def test_only_the_last_idle_sibling_yields_the_run_slot():
    model = Gate(lambda r: ASK if not decode(r.data)["human"] else action())
    rt = Runtime(model, (), max_runs=1, max_tasks=3)
    async with asyncio.timeout(4):
        first = rt.submit((Task("ask", "ask", ()), BUSY))
        pending = await question(rt, first)
        await model.running.wait()
        # One live sibling still holds this run's permit.
        await _blocked(rt)
        model.resume.set()
        other = await rt.wait(rt.submit((BUSY,)))
        assert other.status == Status.COMPLETED
        assert rt.get_status(first).status == Status.WAITING_HUMAN
        rt.respond(first, pending.request_id, answer="first edition")
        result = await rt.wait(first)
    assert result.status == Status.COMPLETED and result.budget.calls == 3
    assert result.budget.questions == 1


@pytest.mark.asyncio
async def test_two_replies_behind_another_run_reacquire_one_shared_permit():
    both = asyncio.Barrier(2)

    class ResumeTogether(Gate):
        async def generate(self, request):
            if decode(request.data)["human"]:
                await both.wait()
            return await super().generate(request)

    model = ResumeTogether(lambda r: ASK if not decode(r.data)["human"] else action())
    rt = Runtime(model, (), max_runs=1, max_tasks=3)
    async with asyncio.timeout(4):
        first = rt.submit(tuple(Task(k, k, ()) for k in ("left", "right")))
        async for event in rt.watch(first):
            if event.kind == "human.requested" and len(rt.pending(first)) == 2:
                break
        requests = rt.pending(first)
        assert len(requests) == 2
        before = rt.get_status(first).budget
        second = rt.submit((BUSY,))
        await model.running.wait()
        for request in requests:
            rt.respond(first, request.request_id, answer="second edition")
        await _blocked(rt)
        assert not both.n_waiting and rt.get_status(first).budget == before
        assert not any(iteration == 2 for _, iteration in model.visits)
        model.resume.set()
        assert (await rt.wait(second)).status == Status.COMPLETED
        done = await rt.wait(first)
    assert done.status == Status.COMPLETED and done.budget.calls == 4
    assert done.budget.questions == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_cancel_or_timeout_during_reentry_cannot_release_another_runs_permit(cancel):
    model = Gate(lambda _: ASK)
    rt = Runtime(model, (BASE,), max_runs=1, max_tasks=1)
    async with asyncio.timeout(4):
        first = rt.submit((PLAN,), limits=Limits(timeout_s=3 if cancel else 0.3))
        pending = await question(rt, first)
        second = rt.submit((BUSY,))
        await model.running.wait()
        rt.respond(first, pending.request_id, answer="current")
        async for event in rt.watch(first):
            if event.kind == "human.responded":
                break
        if cancel:
            assert rt.cancel(first)
        done = await rt.wait(first)
        assert done.reason == ("cancelled" if cancel else "time")
        assert done.budget.calls == done.budget.questions == 1
        await _blocked(rt)
        model.resume.set()
        assert (await rt.wait(second)).status == Status.COMPLETED
        assert (await rt.wait(rt.submit((BUSY,)))).status == Status.COMPLETED


@pytest.mark.asyncio
async def test_approved_operation_expires_while_competing_run_holds_slot(monkeypatch):
    called = []

    async def invoke(args):
        called.append(args)
        return await manual(args)

    model = Gate(lambda _: batch(read()))
    rt = Runtime(model, (replace(APPROVE, invoke=invoke),), max_runs=1, max_tasks=1)
    async with asyncio.timeout(4):
        first = rt.submit((PLAN,))
        pending = await question(rt, first)
        second = rt.submit((BUSY,))
        await model.running.wait()
        rt.respond(first, pending.request_id, approved=True)
        async for event in rt.watch(first):
            if event.kind == "human.responded":
                break
        # Only advance the clock seen by the final tool admission check.
        monkeypatch.setattr("agentx.runtime.tools.monotonic", lambda: float("inf"))
        model.resume.set()
        assert (await rt.wait(second)).status == Status.COMPLETED
        done = await rt.wait(first)
    assert done.status == Status.EXHAUSTED and done.reason == "human_timeout"
    assert not called and not done.budget.tools
    assert done.budget.calls == done.budget.questions == 1


@pytest.mark.asyncio
async def test_cancel_while_queued_for_a_task_releases_only_that_run():
    both = asyncio.Barrier(3)
    hold = {"left": asyncio.Event(), "right": asyncio.Event()}

    class Hold(FakeModel):
        async def generate(self, req):
            goal = decode(req.data)["goal"]
            if goal in hold:
                await both.wait()
                await hold[goal].wait()
            return await super().generate(req)

    rt = Runtime(Hold(lambda _: action()), (), max_runs=2, max_tasks=2)
    async with asyncio.timeout(4):
        busy = rt.submit(tuple(Task(name, name, ()) for name in hold))
        await both.wait()
        queued = rt.submit((BUSY,))
        async for event in rt.watch(queued):
            if event.kind == "task.scheduled":
                break
        assert rt.cancel(queued)
        result = await rt.wait(queued)
        assert result.status == Status.CANCELLED and not result.budget.calls
        hold["left"].set()
        assert (await rt.wait(rt.submit((BUSY,)))).status == Status.COMPLETED
        assert rt.get_result(busy) is None
        hold["right"].set()
        assert (await rt.wait(busy)).status == Status.COMPLETED
