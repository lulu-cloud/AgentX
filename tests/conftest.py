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
