"""Rebind the existing application ports; no domain imports enter Runtime."""

from functools import partial
from io import StringIO

import pytest
from memory_checks import command
from test_reliable_runtime import ASK, Local, Script, action

from agentx._evidence_example import example_reader, fake
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Journal
from agentx.llm import FakeModel
from agentx.memory import Memory
from agentx.memory_demo import CASE, LESSON, NOTES, OWNER, SLOT
from agentx.memory_demo import disposable as memory_db
from agentx.memory_sources import Sources
from agentx.memory_sql import SQLStore
from agentx.observability import Observability
from agentx.research.demo import disposable, example_inputs, example_proposal
from agentx.research.service import Research
from agentx.runtime import Task
from agentx.runtime_memory import Experiences
from agentx.study_tools import Empty, EvidenceRef, PriorResearch

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("revoke", [False, True])
async def test_fixed_experience_reverified_in_fresh_adapter(revoke, active):
    async with memory_db() as sessions, Observability(stream=StringIO()) as obs:
        sources = Sources(CASE, notes=NOTES)
        memory = Memory(SQLStore(sessions), sources, obs, OWNER)
        ref = await sources.pin("note", "guide", 1)
        await memory.write(command("propose", refs=(ref,), content=LESSON))
        await memory.write(command("approve", 1))
        db = Local()
        search = action("tools", calls=[("search_memory", {"question": "索引未命中"})])
        model = Script(search, ASK) if active else Script(ASK)

        def setup():
            app = Experiences(memory, SLOT.scene, "sample")
            task = Task(
                "memo",
                "索引未命中",
                ("search_memory",) if active else (),
                recall=None if active else app.recall,
                verify=partial(app.verify_pinned, topics=(SLOT.topic,)),
                require_refs=True,
            )
            return model.host(db, obs=obs, tool=app.tool(), resolve=lambda rid: (task,)), task

        first, task = setup()
        rid = await first.submit((task,))
        assert (await first.recover(rid))["status"] == "waiting_human"
        [hit] = model.inputs[-1]["items"]
        assert LESSON.limits in hit["summary"]
        model.script.append(action(answer="method only", refs=[hit["ref"]]))
        fresh, _ = setup()
        [q] = await fresh.pending(rid)
        if revoke:
            sources.revoked.add("guide")
            with pytest.raises(PermissionError):
                await fresh.pending(rid)
            with pytest.raises(PermissionError):
                await fresh.respond(rid, q["request_id"], answer="closing")
            sources.revoked.remove("guide")
        await fresh.respond(rid, q["request_id"], answer="closing")
        if revoke:
            sources.revoked.add("guide")
        status = await fresh.recover(rid)
        if revoke:
            assert status["status"] == "failed" and len(model.calls) == 1 + int(active)
            with pytest.raises(PermissionError):
                await fresh.get_result(rid)
        else:
            assert status["status"] == "completed" and model.inputs[-1]["items"] == [hit]
            assert len(await memory.history(SLOT)) == 2


@pytest.mark.parametrize("active", [False, True])
async def test_dynamic_experience_requires_explicit_verifier(active):
    async with memory_db() as sessions, Observability(stream=StringIO()) as obs:
        app = Experiences(
            Memory(SQLStore(sessions), Sources(CASE, notes=NOTES), obs, OWNER),
            SLOT.scene,
            "sample",
        )
        task = Task(
            "memo",
            "query",
            ("search_memory",) if active else (),
            recall=None if active else app.recall,
        )
        host = Script().host(Local(), obs=obs, tool=app.tool(), resolve=lambda rid: (task,))
        with pytest.raises(ValueError, match="verif"):
            await host.submit((task,))


async def test_evidence_and_research_are_still_read_only_and_snapshot_pinned():
    reader = example_reader()
    case = example_inputs(reader)
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        await EvidenceService(reader, Journal(sessions), fake(), obs).register(case.reviews[0])
        app = Research(sessions, obs)
        await app.update(case, FakeModel(example_proposal))
        history, (state,) = await app.read(case)
        key = "evidence." + next(iter(history.entries))
        port = PriorResearch(app, case, expected_digest=state.digest)
        (prior,) = await port.get_research_state(Empty())
        (source,) = await port.get_evidence(EvidenceRef(ref=key))
        model = Script(ASK, action(answer="candidate", refs=[prior.ref, key]))
        db = Local()

        def setup():
            current = PriorResearch(Research(sessions, obs), case, expected_digest=state.digest)
            task = Task("a", "check", (), initial=(prior, source), verify=current.verify)
            return model.host(db, obs=obs, resolve=lambda rid: (task,)), (task,)

        rt, tasks = setup()
        rid = await rt.submit(tasks)
        await rt.recover(rid)
        new, _ = setup()
        [q] = await new.pending(rid)
        await new.respond(rid, q["request_id"], answer="closing")
        assert (await new.recover(rid))["status"] == "completed"
        assert (await new.get_result(rid))[0]["refs"] == [prior.ref, key]
        after, versions = await app.read(case)
        assert after.entries == history.entries and after.batches == history.batches
        assert versions == (state,)
        reader.allow_model = False
        with pytest.raises(PermissionError):
            await new.get_result(rid)
