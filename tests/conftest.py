"""Run the same interleavings on an in-memory demo DB and two real MySQL connections."""

import asyncio

import pytest

from agentx._evidence_example import example_reader, first_review, scripted
from agentx.evidence.materials import Scope
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Conflict, Journal
from agentx.llm import FakeModel
from agentx.observability import Observability


@pytest.fixture
def compete():
    async def exercise(book: Journal, study: int, order: str):
        # Both writers finish the initial read before either owns a key.
        checked = asyncio.Barrier(2)
        started, finish = asyncio.Event(), asyncio.Event()
        calls = []
        reader = example_reader()
        reader.research = study
        first = first_review().model_copy(
            update={"incoming": ("orders",), "hypotheses": (), "research": study}
        )
        second = first.model_copy(update={"incoming": ("inventory",)})
        if order == "both_model":
            second = first.model_copy(update={"incoming": ("cost",)})
        if order == "same_request":
            second = first

        class Slow(FakeModel):
            async def generate(self, request):
                calls.append(request)
                started.set()
                await finish.wait()
                return await super().generate(request)

        check = book._check_new

        async def ready(req, head):
            await check(req, head)
            await checked.wait()
            if req == first and order == "fact_first":
                await finish.wait()
            elif req == second and order in {"model_first", "both_model"}:
                await started.wait()

        book._check_new = ready
        model = Slow(scripted)
        async with asyncio.timeout(10), Observability() as obs:
            service = EvidenceService(reader, book, model, obs)
            a = asyncio.create_task(service.register(first))
            b = asyncio.create_task(service.register(second))
            await asyncio.wait({a, b}, return_when=asyncio.FIRST_COMPLETED)
            finish.set()
            results = await asyncio.gather(a, b, return_exceptions=True)
            book._check_new = check

            winner = int(order == "fact_first")
            if order == "same_request" and isinstance(results[0], Conflict):
                winner = 1
            batch = results[winner]
            assert isinstance(results[1 - winner], Conflict)
            scope = Scope(reader, study, "research", first.as_of)
            assert (await book.history(scope)).batches == (batch,)
            assert await service.register(batch.receipt.request) == batch
            if order != "same_request":
                with pytest.raises(Conflict):
                    await service.register((first, second)[1 - winner])
            assert len(calls) == int(order != "fact_first")
            return scope, batch

    return exercise


@pytest.fixture
def research_race():
    """Two independent reservations compete; only the winner may send the request."""

    from agentx._evidence_example import fake
    from agentx.research.demo import example_inputs, example_proposal
    from agentx.research.service import Research

    async def exercise(sessions, obs):
        reader = example_reader()
        reader.research = 61
        inputs = example_inputs(reader)
        await EvidenceService(reader, Journal(sessions), fake(), obs).register(
            inputs.reviews[0]
        )
        barrier = asyncio.Barrier(2)
        sent = []

        class Race(Research):
            async def _record(self, ctx, stages):
                if "reserve" in stages:
                    await barrier.wait()
                await super()._record(ctx, stages)

        def answer(request):
            sent.append(request)
            return example_proposal(request)

        async with asyncio.timeout(10):
            results = await asyncio.gather(
                *(Race(sessions, obs).update(inputs, FakeModel(answer)) for _ in range(2)),
                return_exceptions=True,
            )
        assert len(sent) == 1
        assert sum(isinstance(r, Conflict) for r in results) == 1
        ((_, duplicate),) = [r for r in results if not isinstance(r, Exception)]
        assert not duplicate
        return inputs

    return exercise


@pytest.fixture
def research_failure():
    """Inject a rollback before COMMIT and a lost acknowledgement after COMMIT."""

    from agentx._evidence_example import fake
    from agentx.research.demo import example_inputs, example_proposal
    from agentx.research.service import Research

    async def exercise(database):
        reader = example_reader()
        reader.research = 62
        inputs = example_inputs(reader)
        sent = []

        class Fault(Research):
            fail = True

            async def _append(self, ctx, state, authorize):
                def check():
                    authorize()
                    if self.fail:
                        raise RuntimeError("rollback")

                await super()._append(ctx, state, check)
                raise TimeoutError("commit reply lost")

        def answer(request):
            sent.append(request)
            return example_proposal(request)

        provider = FakeModel(answer)
        async with Observability() as obs:
            async with database() as sessions:
                await EvidenceService(reader, Journal(sessions), fake(), obs).register(
                    inputs.reviews[0]
                )
                with pytest.raises(RuntimeError, match="rollback"):
                    await Fault(sessions, obs).update(inputs, provider)
            async with database() as sessions:
                app = Fault(sessions, obs)
                assert not (await app.read(inputs))[1]
                with pytest.raises(Conflict):
                    await app.update(inputs, provider)
                reader.revoked.add("orders")
                with pytest.raises(PermissionError):
                    await app.update(inputs, provider, confirmed_rollback=True)
                reader.revoked.clear()
                app.fail = False
                with pytest.raises(TimeoutError, match="commit reply lost"):
                    await app.update(inputs, provider, confirmed_rollback=True)
            async with database() as sessions:
                app = Research(sessions, obs)
                state, duplicate = await app.update(inputs, provider)
                assert duplicate and state.version == 1 and len(sent) == 1
                assert (await app.read(inputs))[1] == (state,)

    return exercise
