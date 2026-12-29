"""Read-only application bridges, tested without model access or external data."""

from dataclasses import replace
from io import StringIO

import pytest
from memory_checks import command
from pydantic import ValidationError
from test_study import report, write_plan

from agentx._evidence_example import example_reader, fake
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Journal
from agentx.llm import FakeModel, decode, encode
from agentx.memory import Memory
from agentx.memory_demo import CASE, LESSON, NOTES, OWNER, SLOT
from agentx.memory_demo import disposable as memory_db
from agentx.memory_sources import Sources
from agentx.memory_sql import SQLStore
from agentx.observability import Observability
from agentx.research.demo import disposable, example_inputs, example_proposal
from agentx.research.service import Research
from agentx.runtime import Runtime, Status, Task
from agentx.runtime_memory import Experiences
from agentx.study.materials import PackageReader, ReportHeader
from agentx.study_tools import (
    Documents,
    Empty,
    EvidenceRef,
    Period,
    PriorResearch,
    Search,
    Section,
)

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("kind", ["search_document", "query_timeseries", "query_metrics"])
async def test_bare_year_is_rejected_before_dispatch_and_correctable_from_schema(
    tmp_path, kind
):
    reader = PackageReader(write_plan(tmp_path, report()), allow_model=True)
    tools = Documents(reader, reader.review.incoming).tools()
    header = ReportHeader.model_json_schema()["properties"]["period"]["enum"]
    seen = []

    def propose(request):
        data = decode(request.data)
        seen.append(data)
        step = len(seen)
        if step == 3:
            return dict(
                action="finish",
                answer="checked",
                refs=data["feedback"][0]["refs"],
                calls=[],
                question="",
                options=[],
                reason="",
            )
        args = dict(period="2025" if step == 1 else "2025FY")
        if kind == "search_document":
            args["keyword"] = "需求"
        return dict(
            action="tools",
            answer="",
            refs=[],
            calls=[dict(name=kind, arguments=encode(args))],
            question="",
            options=[],
            reason="",
        )

    runtime = Runtime(FakeModel(propose), tools)
    plan = Task("period", "核对报告", (kind,), require_refs=True)
    result = await runtime.wait(runtime.submit((plan,)))
    assert result.status == Status.COMPLETED
    assert result.budget.calls == 3 and result.budget.tools == 1
    assert len(seen) == 3 and len(result.tasks[0].refs) == 1
    for data in seen:
        (spec,) = data["tools"]
        period = spec["parameters"]["properties"]["period"]
        assert set(period["enum"]) == {"all", *header}
    (rejected,) = seen[1]["feedback"]
    assert rejected["status"] == "invalid_arguments" and rejected["arguments"] is None
    assert seen[2]["feedback"][0]["status"] == "ok"


async def test_allowed_rows_only_full_location_period_and_revocation(tmp_path):
    report_data = report()
    first, other = (p["ref"] for p in report_data["passages"])
    path = write_plan(tmp_path, report_data)
    reader = PackageReader(path, allow_model=True)
    with pytest.raises(PermissionError):
        Documents(reader, (other,))
    with pytest.raises(PermissionError):
        Documents(PackageReader(path, allow_model=False), (first,))
    docs = Documents(reader, reader.review.incoming)
    rows = await docs.search_document(Search(keyword="需求"))
    assert len(rows) == 1 and "执行命令" in rows[0].summary
    assert "11.pdf#page=2&paragraph=1" in rows[0].summary
    assert rows == await docs.read_section(Section(ref=first, radius=3))
    assert not await docs.search_document(Search(keyword="UNSELECTED"))
    assert not docs.section(other, 1)
    assert not await docs.query_timeseries(Period(period="2026Q3"))
    (amount,) = await docs.query_metrics(Period())
    assert "142.20 元" in amount.summary
    (price,) = await docs.query_timeseries(Period())
    assert "2026-03-24" in price.summary and "lineage" in price.detail
    (header,) = await docs.list_reports(Empty())
    assert await docs.verify((*rows, price, amount, header))
    assert not await docs.verify((replace(amount, version="wrong"),))
    assert not await docs.verify((replace(rows[0], summary="another report"),))
    assert len(docs.tools(financial=False)) == 3
    assert len(docs.tools()) == 5
    with pytest.raises(ValidationError):
        Section(ref=first, radius=4)
    with pytest.raises(ValidationError):
        Section(ref=first, path="unrelated")
    reader.allow_model = False
    with pytest.raises(PermissionError):
        await docs.verify(rows)
    reader.allow_model = True
    path.write_text("{}")
    with pytest.raises(ValueError):
        await docs.search_document(Search(keyword="需求"))


async def test_memory_two_paths_same_grant_and_no_use_record():
    async with memory_db() as sessions, Observability(stream=StringIO()) as obs:
        sources = Sources(CASE, notes=NOTES)
        app = Memory(SQLStore(sessions), sources, obs, OWNER)
        ref = await sources.pin("note", "guide", 1)
        await app.write(command("propose", refs=(ref,), content=LESSON))
        adapter = Experiences(app, SLOT.scene, "sample")
        assert not await adapter.recall("索引未命中")
        await app.write(command("approve", 1))
        (hit,) = await adapter.recall("索引未命中")
        assert LESSON.limits in hit.summary
        assert "模拟审核" in hit.summary
        fresh = Experiences(app, SLOT.scene, "sample")
        assert not await fresh.verify((hit,))
        tool = adapter.tool()
        assert (hit,) == await tool.invoke(tool.parameters(question="补看附录"))
        assert await adapter.verify((hit,))
        assert not await adapter.verify((replace(hit, ref="different"),))
        with pytest.raises(ValidationError):
            tool.parameters(question="索引", scene="unrelated")
        assert len(await app.history(SLOT)) == 2
        sources.revoked.add("guide")
        assert not await adapter.recall("检索")
        assert not await adapter.verify((hit,))


async def test_prior_dossier_rechecks_version_and_authority():
    reader = example_reader()
    case = example_inputs(reader)
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        await EvidenceService(reader, Journal(sessions), fake(), obs).register(case.reviews[0])
        app = Research(sessions, obs)
        await app.update(case, FakeModel(example_proposal))
        history, (state,) = await app.read(case)
        adapter = PriorResearch(app, case, expected_digest=state.digest)
        (prior,) = await adapter.get_research_state(Empty())
        assert state.view in prior.summary
        ref = next(iter(history.entries))
        (doc,) = await adapter.get_evidence(EvidenceRef(ref="evidence." + ref))
        assert doc.ref in prior.summary and history.entries[ref].source.excerpt in doc.summary
        assert not await adapter.get_evidence(EvidenceRef(ref="evidence.unknown"))
        assert await adapter.verify((prior, doc))
        assert not await adapter.verify((replace(doc, version="mismatch"),))
        with pytest.raises(PermissionError):
            await PriorResearch(app, case, expected_digest="wrong").get_research_state(Empty())
        reader.allow_model = False
        with pytest.raises(PermissionError):
            await adapter.verify((prior,))


@pytest.mark.parametrize(
    ("mode", "tools", "terminal"),
    [
        ("approve", 1, "completed"),
        ("decline", 0, "insufficient_information"),
        ("change", 0, "insufficient_information"),
        ("interactive", 1, "completed"),
    ],
)
async def test_demo_approval_binds_current_version(monkeypatch, mode, tools, terminal):
    from agentx import runtime_demo

    answers = iter(("白班", "y"))

    async def answer():
        return next(answers)

    monkeypatch.setattr(runtime_demo, "_line", answer)
    result = await runtime_demo.demo(mode)
    assert result.status.value == terminal
    assert (result.budget.questions, result.budget.calls, result.budget.tools) == (2, 3, tools)
    requests = [e.reason for e in result.events if e.kind == "human.requested"]
    assert requests == ["clarification", "approval"]
    assert result.tasks[0].refs == (
        ("manual.2" if mode == "interactive" else "manual.9",) if tools else ()
    )
    if mode == "change":
        assert any(e.reason == "stale_or_denied" for e in result.events)


async def test_demo_cancel_on_empty(monkeypatch):
    from agentx import runtime_demo

    async def stop():
        return ""

    monkeypatch.setattr(runtime_demo, "_line", stop)
    result = await runtime_demo.demo("interactive")
    assert result.status.value == "cancelled" and result.budget.tools == 0


@pytest.mark.parametrize("late_error", [False, True])
async def test_reader_cancellation_keeps_slot_until_worker_stops(
    tmp_path, monkeypatch, late_error
):
    import asyncio
    import threading

    reader = PackageReader(write_plan(tmp_path, report()), allow_model=True)
    docs = Documents(reader, reader.review.incoming)
    entered = asyncio.Event()
    release = threading.Event()
    exited = threading.Event()
    loop = asyncio.get_running_loop()

    def blocking(period):
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(timeout=4)
            if late_error:
                raise ValueError("discarded")
            return ()
        finally:
            exited.set()

    monkeypatch.setattr(docs, "_matching", blocking)
    read = asyncio.create_task(docs.query_metrics(Period()))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        for _ in range(2):
            read.cancel()
            await asyncio.sleep(0)
            assert not read.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await read
    assert exited.is_set()
