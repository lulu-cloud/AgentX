"""Checkpoint reconstruction with bounded synthetic inputs. Never call a real provider."""

import asyncio
from dataclasses import replace
from time import monotonic

import pytest
from test_runtime import BASE, PLAN, Script, action, batch, read

from agentx.llm import decode, encode
from agentx.observability import Observability
from agentx.runtime import Item, Limits
from agentx.runtime.budget import Exhausted
from agentx.runtime.context import WorkingMemory
from agentx.runtime.contracts import Call
from agentx.runtime.executor import _decide
from agentx.runtime.lifecycle import Run
from agentx.runtime.store import InvalidCheckpoint
from agentx.runtime.tools import ToolExecutor, prepare_batch
from agentx.runtime.work_state import dump_work, load_work


def restore(work, tools):
    return load_work(work.task, tools, decode(encode(dump_work(work))))


def runner(task, **limits):
    run = Run(37, (task,), Limits(**limits), "tester", Observability())
    return run, run.steps[task.key]


@pytest.mark.asyncio
async def test_long_loop_rebuilds_real_window_preserving_limits_and_reopening(monkeypatch):
    initial = Item("scope", "Original edition only. Counterexample applies on Sundays.")
    memory = Item("tip", "Try appendix. Advice only.", version="v3")

    async def recall(goal):
        return (memory,)

    pages = []

    async def large(args):
        pages.append(args.page)
        return (
            Item(
                f"p{args.page}",
                f"Cap {args.page}, except on Sundays.",
                f"detail-{args.page} " + "正文" * 850,
                version="r2",
            ),
        )

    task = replace(PLAN, initial=(initial,), recall=recall, require_refs=True)
    tools = {"read": replace(BASE, invoke=large)}
    models = Script(
        *(batch(read(p), read(p + 1)) for p in range(1, 21, 2)),
        batch(read(2)),
        action(refs=["scope", "p2", "p20"]),
    )
    run, step = runner(task, input_bytes=12800, max_calls=12, max_iterations=12, max_tools=21)
    work = WorkingMemory(task)
    work.human.append(dict(question="Which edition?", answer="Only v2."))
    # Compare byte-exact requests at the same clock reading. Real time continues to
    # count against run.deadline, including time spent outside this process.
    now = monotonic()
    monkeypatch.setattr("agentx.runtime.context.monotonic", lambda: now)
    for turn in range(1, 13):
        run.ledger.start_iteration()
        step.iteration += 1
        await work.recall(run, step)
        resumed = restore(work, tools)
        await resumed.verify(run)
        req, choice, visible = resumed.request(run, step, tools, models)
        assert (req, choice, visible) == work.request(run, step, tools, models)
        work = restore(resumed, tools)
        data = decode(req.data)
        size = len(encode([req.instructions, req.data, req.schema]).encode())
        assert size == choice["input_bytes"] <= run.limits.input_bytes
        assert data["remaining"]["calls"] == 13 - turn
        assert data["human"] == [dict(question="Which edition?", answer="Only v2.")]
        assert choice["memory"] == ["tip"]
        items = {i["ref"]: i for i in data["items"]}
        assert items["scope"]["summary"] == initial.summary
        assert items["tip"]["summary"] == memory.summary
        for p in set(pages):
            assert items[f"p{p}"]["summary"] == f"Cap {p}, except on Sundays."
        if 2 <= turn <= 11:
            start = (turn - 2) * 2 + 1
            latest = [start, start + 1]
            # Budget pressure removes an otherwise eligible *fresh* detail.
            assert choice["trimmed"][f"p{start}"] == "budget"
            assert items[f"p{start}"]["detail"] == ""
            assert items[f"p{start + 1}"]["detail"].startswith(f"detail-{start + 1} ")
            assert [f["arguments"]["page"] for f in data["feedback"]] == latest
            assert [f["refs"] for f in data["feedback"]] == [[f"p{p}"] for p in latest]
            assert len(data["previous"]) == start - 1
        if turn == 12:
            assert choice["candidate_bytes"] > 100000
            assert choice["reopened"] == ["p2"]
            assert choice["trimmed"]["p20"] == "older"
            assert items["p2"]["detail"].startswith("detail-2 ")
            assert work.stalls == 1 and work.stall_reason == "repeated_detail"
        selected = await _decide(run, step, models, req)
        if turn == 12:
            assert selected.action == "finish" and set(selected.refs) <= work.sent
        else:
            await ToolExecutor(run, step, work, tools, asyncio.Semaphore(2)).execute(
                selected.calls, visible, None
            )
    assert pages == [*range(1, 21), 2] and run.ledger.tools == 21
    saved = encode(dump_work(work))
    assert saved.count("detail-2 ") == 1
    assert "candidate_bytes" not in saved and initial.summary not in saved


@pytest.mark.asyncio
async def test_mandatory_constraints_that_cannot_fit_stop_before_dispatch():
    task = replace(PLAN, initial=(Item("scope", "限制" * 2000),))
    run, step = runner(task, input_bytes=5200)
    work = restore(WorkingMemory(task), {"read": BASE})
    before = dump_work(work)
    with pytest.raises(Exhausted, match="context"):
        work.request(run, step, {"read": BASE}, Script())
    assert not run.ledger.calls and dump_work(work) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["empty", "same_source", "invalid", "invalid_changed"])
async def test_changed_queries_still_stop_if_no_material_survives_recovery(case):
    calls = []

    async def query(args):
        calls.append(args.page)
        return (Item("known", "fixed source"),) if case == "same_source" else ()

    task = replace(PLAN, initial=(Item("known", "fixed source"),))
    tools = {"read": replace(BASE, invoke=query)}
    run, step = runner(task)
    work = WorkingMemory(task)
    for turn in range(1, 4):
        work = restore(work, tools)
        step.iteration += 1
        req, _, visible = work.request(run, step, tools, Script())
        assert bool(decode(req.data)["warning"]) == (turn > 2)
        if case == "invalid":
            # Same malformed page, different JSON spelling.
            raw = (
                '{"page": 0, "section":"secret"}'
                if turn == 1
                else '{"section":"secret","page":0}'
            )
            proposal = read(raw=raw)
        else:
            proposal = read(-turn if case == "invalid_changed" else turn)
        await ToolExecutor(run, step, work, tools, asyncio.Semaphore(1)).execute(
            [Call(**proposal)], visible, None
        )
        work = restore(work, tools)
        assert work.stalls == turn
        assert bool(work.stalled(3)) == (turn == 3)
    if case == "empty":
        assert work.stall_reason == "consecutive_empty" and work.empty_streak == 3
    elif case == "same_source":
        assert work.stall_reason == "same_source" and not work.empty_streak
    else:
        assert not calls and "secret" not in encode(dump_work(work))
        assert work.invalid_streak == (3 if case == "invalid" else 1)
        assert work.stall_reason == (
            "same_invalid_arguments" if case == "invalid" else "invalid_arguments"
        )


def test_shared_preparation_distinguishes_invalid_input_from_missing_tool():
    calls = [Call(**read(0)), Call(**read()), Call(**read())]
    batch = prepare_batch(PLAN, {"read": BASE}, calls, {"read": "static"}, [1, 2, 3])
    assert batch[0].status == "invalid_arguments"
    assert batch[1].key == batch[2].key and batch[2].status == "duplicate"
    no_tools = replace(PLAN, tools=())
    hidden = prepare_batch(no_tools, {"read": BASE}, calls, {"read": "static"}, [1, 2, 3])
    assert all(not r.name and r.status == "not_available" for r in hidden)


def sample():
    original = Item("rule", "Except on Sundays", version="v1")
    evidence = Item("new", "One-off allowance", "once-only sample", version="v2")

    async def recall(goal):
        return (replace(evidence, detail=""),)

    work = WorkingMemory(replace(PLAN, initial=(original,), recall=recall))
    work.grants[BASE.name] = (BASE, "static")
    work.feedback_for(
        [
            dict(
                call_id=5,
                name=BASE.name,
                status="ok",
                arguments={"page": 1},
                refs=["rule", "new"],
            )
        ],
        [replace(original, detail="new detail"), evidence],
        ("k",),
    )
    work.passive = {evidence.ref: replace(evidence, detail="")}
    work.human = [dict(question="Read which?", answer="Only v1.")]
    return work


def test_reference_from_two_paths_keeps_their_detail_levels_and_no_prompt():
    work = sample()
    saved = dump_work(work)
    assert "Except on Sundays" not in encode(saved)
    assert encode(saved).count("once-only sample") == 1
    reloaded = restore(work, {"read": BASE})
    assert reloaded.records == work.records
    assert reloaded.passive["new"].detail == ""
    assert reloaded.items()["new"].detail == "once-only sample"
    assert reloaded.items()["rule"].detail == "new detail"
    work.feedback[0]["arguments"]["page"] = 99
    assert reloaded.feedback[0]["arguments"]["page"] == 1
    assert saved["feedback"][0]["arguments"]["page"] == 1


@pytest.mark.parametrize(
    "corruption",
    [
        {"version": "work.v2"},
        {"unknown": 1},
        {"stalls": False},
        {"actions": [[]]},
        {"invalid_streak": 1},
        {"empty_streak": 1},
        {"stall_reason": "same_source"},
        {"grants": {}},
        {"grants": {"other": "private-payload"}},
        {"records": []},
        {"obtained": []},
        {"seen": []},
        {"fresh": ["not-visible"]},
        {"sent": ["future"]},
        {"human": [{"question": "?", "answer": "   "}]},
    ],
)
def test_incomplete_or_mismatched_state_stops_safely(corruption):
    work = sample()
    damaged = dump_work(work) | corruption
    with pytest.raises(InvalidCheckpoint, match="invalid working memory") as err:
        load_work(work.task, {"read": BASE}, damaged)
    assert "private-payload" not in repr(err.value)
    assert err.value.__context__ is None


def test_task_and_source_identity_cannot_be_rebound_on_restore():
    work = sample()
    for before in (
        replace(work.task, goal="future study"),
        replace(work.task, scope="other"),
        replace(work.task, verify=lambda _: None),
        replace(work.task, initial=(replace(work.task.initial[0], version="v2"),)),
    ):
        with pytest.raises(InvalidCheckpoint):
            load_work(before, {"read": BASE}, dump_work(work))
    with pytest.raises(InvalidCheckpoint):
        load_work(work.task, {}, dump_work(work))
    for key, bad in [
        ("name", "other"),
        ("call_id", True),
        ("status", "future"),
        ("refs", ["missing"]),
        ("arguments", None),
        ("refs", ["rule"]),
    ]:
        state = dump_work(work)
        state["feedback"][0][key] = bad
        with pytest.raises(InvalidCheckpoint):
            load_work(work.task, {"read": BASE}, state)


@pytest.mark.asyncio
async def test_restore_never_dispatches_and_cannot_supply_new_authority():
    work = sample()
    checks = []

    def revoked():
        checks.append("grant")
        return None

    run, _ = runner(work.task)
    denied = restore(work, {"read": replace(BASE, authorize=revoked)})
    assert not checks
    with pytest.raises(PermissionError):
        await denied.verify(run)
    assert checks == ["grant"]

    async def invalidated(rows):
        checks.append("source")
        return False

    work.task = replace(work.task, verify=invalidated)
    outdated = restore(work, {"read": BASE})
    with pytest.raises(PermissionError):
        await outdated.verify(run)
    assert checks == ["grant", "source"]
    assert not run.ledger.calls and not run.ledger.tools


@pytest.mark.asyncio
async def test_recovery_preserves_batch_streaks_but_new_material_resets_stalls():
    async def query(args):
        return (Item("new", "first finding"),) if args.page == 6 else ()

    tools = {"read": replace(BASE, invoke=query)}
    run, step = runner(PLAN)
    work = WorkingMemory(PLAN)
    for pages in ((1, 2), (3, 4, 5), (6,)):
        await ToolExecutor(run, step, work, tools, asyncio.Semaphore(3)).execute(
            [Call(**read(p)) for p in pages], {"read": "static"}, None
        )
        work = restore(work, tools)
        if pages == (3, 4, 5):
            assert work.empty_streak == 5 and work.stalls == 2
            assert work.stall_reason == "consecutive_empty"
    assert not work.stalls and not work.empty_streak and work.stall_reason == ""
    assert work.seen == {"new"}


@pytest.mark.asyncio
async def test_alternation_and_repeated_details_survive_restart():
    run, step = runner(PLAN)
    tools = {"read": BASE}
    work = WorkingMemory(PLAN)
    for page in (1, 2, 1, 2):
        work = restore(work, tools)
        _, _, visible = work.request(run, step, tools, Script())
        await ToolExecutor(run, step, work, tools, asyncio.Semaphore(1)).execute(
            [Call(**read(page))], visible, None
        )
    recovered = restore(work, tools)
    assert recovered.stalls == 2 and recovered.stall_reason == "repeated_detail"
    assert recovered.stalled(4) == "oscillation"
