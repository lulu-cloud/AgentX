"""Same business tests on SQLite and the isolated MySQL suite."""

import asyncio
from io import StringIO

import pytest
import sqlalchemy as sa

from agentx._evidence_example import example_reader, fake
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Journal
from agentx.llm import FakeModel
from agentx.memory import Command, Conflict, Memory, Query, Slot
from agentx.memory.model import Guard
from agentx.memory_demo import CASE, LESSON, NOTES, OWNER, SLOT, scripted
from agentx.memory_sources import Sources
from agentx.memory_sql import SQLStore
from agentx.observability import Observability
from agentx.research.demo import example_inputs, example_proposal
from agentx.research.service import Research


def command(action, expected=0, *, key=None, slot=SLOT, **kwargs):
    return Command(
        key=key or f"{action}-{expected}",
        slot=slot,
        action=action,
        expected=expected,
        reason="模拟授权复核",
        **kwargs,
    )


def example(tag):
    scope = CASE.model_copy(update={"space": tag})
    sources = Sources(scope, notes=NOTES)
    return sources, OWNER.model_copy(update={"scope": scope})


async def race(sessions):
    sources, owner = example("race")
    pin = await sources.pin("note", "guide", 1)
    cmd = command("extract", refs=(pin,))
    sent = []
    first = asyncio.Barrier(2)
    second = asyncio.Barrier(2)

    class Race(SQLStore):
        async def record(self, call, guard):
            if call.attempt.outcome == "pending":
                await first.wait()
            await super().record(call, guard)

        async def append(self, event, guard):
            if event.version == 2:
                await second.wait()
            await super().append(event, guard)

    def answer(req):
        sent.append(req)
        return scripted(req)

    async with asyncio.timeout(10), Observability(stream=StringIO()) as obs:
        memory = Memory(Race(sessions), sources, obs, owner)
        for attempts in (
            [memory.write(cmd, FakeModel(answer)) for _ in range(2)],
            [memory.write(command(op, 1)) for op in ("approve", "reject")],
        ):
            results = await asyncio.gather(*attempts, return_exceptions=True)
            assert sum(isinstance(x, Conflict) for x in results) == 1, results
            assert sum(not isinstance(x, Exception) for x in results) == 1
        assert len(sent) == 1
        assert len(await memory.history(SLOT)) == 2
        assert len(await memory.call(cmd.key)) == 2
        assert (await memory.write(cmd, FakeModel(answer))).duplicate
        assert len(sent) == 1


async def recover(database):
    sources, owner = example("recover")
    pin = await sources.pin("note", "guide", 1)
    cmd = command("extract", refs=(pin,))
    sent = []

    class Fault(SQLStore):
        def __init__(self, sessions, rollback):
            super().__init__(sessions)
            self.rollback = rollback

        async def append(self, event, guard):
            checks = 0

            def verify():
                nonlocal checks
                guard.check()
                checks += 1
                if self.rollback and checks >= 2:
                    raise RuntimeError("rollback after insert")

            await super().append(event, Guard(verify, guard.proofs))
            raise TimeoutError("lost acknowledgement")

    def answer(req):
        sent.append(req)
        return scripted(req)

    provider = FakeModel(answer)
    async with Observability(stream=StringIO()) as obs:
        async with database() as sessions:
            memory = Memory(Fault(sessions, True), sources, obs, owner)
            with pytest.raises(RuntimeError, match="rollback after insert"):
                await memory.write(cmd, provider)
        async with database() as sessions:
            memory = Memory(Fault(sessions, False), sources, obs, owner)
            assert not await memory.history(SLOT)
            assert (await memory.call(cmd.key))[-1].attempt.outcome == "accepted"
            with pytest.raises(Conflict):
                await memory.write(cmd, provider)
            with pytest.raises(ValueError):
                await memory.write(cmd, provider, confirmed_rollback="false")
            with pytest.raises(Conflict):
                await memory.write(
                    cmd.model_copy(update={"reason": "其他目的"}),
                    provider,
                    confirmed_rollback=True,
                )
            sources.revoked.add("guide")
            with pytest.raises(PermissionError):
                await memory.write(cmd, provider, confirmed_rollback=True)
            sources.revoked.clear()
            with pytest.raises(TimeoutError):
                await memory.write(cmd, provider, confirmed_rollback=True)
        async with database() as sessions:
            memory = Memory(SQLStore(sessions), sources, obs, owner)
            result = await memory.write(cmd, provider)
            assert result.duplicate and result.event.version == 1 and len(sent) == 1
            assert await memory.history(SLOT) == (result.event,)


async def authority(sessions):
    """A one-connection pool must stay usable while the provider is running."""
    reader = example_reader()
    reader.research = 74
    initial = example_inputs(reader)
    both = example_inputs(reader, second=True)
    async with asyncio.timeout(15), Observability(stream=StringIO()) as obs:
        evidence = EvidenceService(reader, Journal(sessions), fake(), obs)
        app = Research(sessions, obs)
        memory_study = FakeModel(example_proposal)
        await evidence.register(initial.reviews[0])
        await app.update(initial, memory_study)
        old = Sources(CASE, app, studies=(initial,))
        first = Memory(SQLStore(sessions), old, obs, OWNER)
        fact = await old.pin("factual", "74:inventory", 1)
        slot = Slot(kind="factual", topic="库存", subject="包装行业")
        wrong = slot.model_copy(update={"subject": "其他行业"})
        with pytest.raises(PermissionError):
            await first.write(command("register", slot=wrong, refs=(fact,)))
        reg = command("register", slot=slot, refs=(fact,))
        await first.write(reg)
        query = Query(scene="研究", subject="包装行业", max_bytes=64000)
        (hit,) = (await first.recall(query)).hits
        assert hit.content is None and "行业库存同比" in hit.projection
        await evidence.register(both.reviews[-1])
        # An old application that knows only v1 cannot silently omit later events.
        assert not (await first.recall(query)).hits
        with pytest.raises(PermissionError):
            await first.write(reg)
        await app.update(both, memory_study)
        sources = Sources(CASE, app, studies=(both,))
        memory = Memory(SQLStore(sessions), sources, obs, OWNER)
        hyp = await sources.pin("hypothesis", "74:H2", 1)
        state = await sources.pin("research", "74", 2)
        for key, ref in (("old", hyp), ("current", state)):
            await memory.write(
                command("register", key=key, slot=Slot(kind=ref.kind, topic=key), refs=(ref,))
            )
        hits = (await memory.recall(query)).hits
        assert {h.slot.kind for h in hits} == {"research", "factual"}
        assert any("旧" in h.projection or "促销" in h.projection for h in hits)
        historical = await memory.recall(query.model_copy(update={"historical": True}))
        assert [h.slot.kind for h in historical.hits if h.historical] == ["hypothesis"]
        past = await sources.pin("hypothesis", "74:H2", 1, retrospective=True)
        latest = await sources.pin("hypothesis", "74:H2", 2)
        with pytest.raises(Conflict):
            await memory.write(command("extract", refs=(hyp,)), FakeModel(scripted))

        class Model(FakeModel):
            async def generate(self, request):
                async with sessions.begin() as tx:
                    assert await tx.scalar(sa.text("SELECT 1")) == 1
                assert "历史复盘" in request.data and "挑战" not in request.instructions
                return await super().generate(request)

        extract = command("extract", refs=(past, latest))
        result = await memory.write(extract, Model(scripted))
        assert result.event.status == "pending"
        assert (await memory.pending()) == (result.event,)
        reader.revoked.add("orders")
        assert not (await memory.recall(query)).hits
        assert not await memory.pending()
        for task in (
            memory.history(slot),
            memory.call(extract.key),
            memory.write(reg),
            memory.write(extract, Model(scripted)),
            memory.write(command("approve", 1)),
        ):
            with pytest.raises(PermissionError):
                await task
        reader.revoked.clear()
        reader.allow_model = False
        assert not (await memory.recall(query, share=True)).hits
        assert (await memory.recall(query)).hits == hits


async def purge(sessions, retention):
    sources, owner = example("purge")
    pin = await sources.pin("note", "guide", 1)
    cmd = command("extract", refs=(pin,))
    async with Observability(stream=StringIO()) as obs:
        memory = Memory(SQLStore(sessions), sources, obs, owner)
        worker = Memory(SQLStore(retention), sources, obs, owner)
        await memory.write(cmd, FakeModel(scripted))
        other = SLOT.model_copy(update={"topic": "保留"})
        await memory.write(command("propose", slot=other, content=LESSON, refs=(pin,)))
        with pytest.raises(PermissionError):
            await worker.erase(SLOT, confirmed="false")
        sources.revoked.add("guide")
        await worker.erase(SLOT, confirmed=True)
        await worker.erase(SLOT, confirmed=True)
        assert not await memory.history(SLOT) and not await memory.call(cmd.key)
        sources.revoked.clear()
        assert len(await memory.history(other)) == 1
        with pytest.raises(PermissionError):
            await memory.write(cmd, FakeModel(scripted))
        async with sessions.begin() as tx:
            params = dict(scope=owner.scope.digest, slot=SLOT.digest)
            for table, expected in [("memory_calls", ["erased"]), ("memory_events", [])]:
                assert (
                    list(
                        await tx.scalars(
                            sa.text(
                                f"SELECT payload FROM {table} WHERE scope=:scope AND slot=:slot"
                            ),
                            params,
                        )
                    )
                    == expected
                )


async def withdrawal_window(sessions, *, when):
    """Withdraw a real synthetic Evidence entry on either side of the provider boundary."""
    from agentx._evidence_example import SECOND
    from agentx.evidence.records import Event, Review

    reader = example_reader()
    rid = reader.research = 81 if when == "pending" else 82
    inputs = example_inputs(reader)
    study = CASE.model_copy(update={"space": f"dispatch-{rid}"})
    user = OWNER.model_copy(update={"scope": study})
    sent = []
    async with asyncio.timeout(10), Observability(stream=StringIO()) as obs:
        registry = EvidenceService(reader, Journal(sessions), fake(), obs)
        await registry.register(inputs.reviews[0])
        sources = Sources(study, Research(sessions, obs), studies=(inputs,))
        pin = await sources.pin("factual", f"{rid}:inventory", 1)

        async def withdraw():
            await registry.register(
                Review(
                    research=rid,
                    run=11,
                    as_of=SECOND,
                    topic="撤回",
                    incoming=(),
                    events=(Event(action="withdraw", target="inventory", reason="撤回"),),
                )
            )
            with pytest.raises(PermissionError):
                await sources.resolve(user, pin, share=True)

        class Interrupt(SQLStore):
            async def record(self, call, guard):
                if when == "accepted" and call.attempt.outcome == "accepted":
                    await withdraw()
                await super().record(call, guard)
                if when == "pending" and call.attempt.outcome == "pending":
                    await withdraw()

        def answer(req):
            sent.append(req)
            return scripted(req)

        store = Interrupt(sessions)
        memory = Memory(store, sources, obs, user)
        cmd = command("extract", refs=(pin,))
        with pytest.raises(PermissionError):
            await memory.write(cmd, FakeModel(answer))
        assert len(sent) == int(when == "accepted")
        assert not await memory.history(SLOT)
        receipt = (await store.calls(study, cmd.key))[-1]
        assert receipt.attempt.outcome == "denied" and receipt.advice is None
        if when == "accepted":
            assert receipt.attempt.input_tokens
