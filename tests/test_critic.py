"""Semantic review cannot lend authority, materials, receipts or extra turns."""

import asyncio
from dataclasses import replace

import pytest
from test_reliable_runtime import ASK, BASE, FINISH, PAGE, READ, Local, Script, action

from agentx.llm import ModelError, Reply, decode, encode
from agentx.runtime import Item, Limits, Policy, Receipt, ReviewPolicy, Runtime, Task
from agentx.runtime.critic import (
    Claim,
    Draft,
    Issue,
    Verdict,
    candidate_action,
    decision_action,
)
from agentx.runtime.store import InvalidCheckpoint, StoreError

pytestmark = pytest.mark.asyncio

POLICY = ReviewPolicy(objective="Were all parcels received?", criteria=("Verify signed units",))
STEP = replace(BASE, review=POLICY, initial=(PAGE,))
EXTRA = Item("p2", "Four signed", version="r3")


async def verify(rows):
    return all(row in (PAGE, EXTRA) for row in rows)


TOTAL = Task(
    "all",
    "Combine findings",
    (),
    depends_on=(STEP.key,),
    verify=verify,
    review=replace(POLICY, level="global"),
)


def candidate(text="Four", refs=("p1",), kind="fact", complete=True, **kw):
    return candidate_action(
        Draft(claims=[Claim(kind=kind, text=text, refs=list(refs), covers=[1], **kw)]),
        complete=complete,
    )


def issue(**values):
    return Issue(
        **(
            dict(
                code="MISSING",
                criterion=1,
                claim=1,
                refs=["p1"],
                reason="The receipt covers one parcel only.",
                suggestion="Obtain signed quantities or narrow the conclusion.",
            )
            | values
        )
    )


def assess(result="NEED_REVISION", **kw):
    return decision_action(
        Verdict(
            verdict=result,
            basis="See delivery row",
            issues=[issue(**kw)] if result != "PASS" else [],
        )
    )


OK = assess("PASS")
DRAFT = candidate()
MORE = assess("NEED_MORE_EVIDENCE")


async def start(script, tasks=(STEP,), *, db=None, limits=None, **kw):
    store = db or Local()
    rt = script.host(store, resolve=lambda rid: tasks, **kw)
    rid = await rt.submit(tasks, limits=limits or Limits())
    return rt, rid


async def test_no_review_bypass_through_ephemeral_or_write_capability():
    script = Script()
    with pytest.raises(ValueError, match="durable"):
        Runtime(script, (script.tool(),)).submit((STEP,))
    with pytest.raises(ValueError, match="read only"):
        await start(script, tool=script.tool(read_only=False, policy=Policy.REQUIRE_APPROVAL))
    with pytest.raises(ValueError, match="invalid review"):
        replace(STEP, review=replace(POLICY, required_tools=("other",)))
    with pytest.raises(ValueError, match="resolver"):
        await script.host(Local()).submit(
            (replace(STEP, review=replace(POLICY, check=lambda view: ())),)
        )


async def test_revision_without_tool_independent_request_audit_and_privacy():
    s = Script(candidate("all parcels"), assess(code="SCOPE"), DRAFT, OK)
    db = Local()
    rt = s.host(db)
    rid = await rt.submit((STEP,))
    status = await rt.recover(rid)
    assert status["status"] == "completed"
    assert status["budget"]["calls"] == 4 and not s.hits
    assert "receipt covers" not in encode(status) and PAGE.detail not in encode(status)
    assert (await rt.get_result(rid))[0]["answer"] == DRAFT["answer"]
    a, b = await rt.get_reviews(rid)
    assert [a["disposition"], b["disposition"]] == ["NEED_REVISION", "PASS"]
    assert a["target"] != b["target"] and b["version"] == 2
    assert [s.inputs[i]["tools"] for i in (1, 3)] == [[], []]
    assert s.inputs[1]["review"]["candidate"]["claims"][0]["text"] == "all parcels"
    assert s.inputs[1]["items"][0]["detail"] == PAGE.detail
    assert s.inputs[2]["review"]["feedback"][0]["code"] == "SCOPE"
    assert s.inputs[2]["items"][0]["detail"] == ""
    assert s.inputs[3]["items"][0]["detail"] == PAGE.detail
    assert "all parcels" not in encode(s.inputs[3]["review"]["candidate"])
    assert not s.inputs[3]["review"]["feedback"] and not s.inputs[3]["review"]["instruction"]
    assert [c["review_target"] for c in status["calls"] if c.get("review_target")] == [
        a["target"],
        b["target"],
    ]
    assert not await rt.get_proposal(rid)  # no Global Critic
    assert (await rt.recover(rid)) == status and len(s.calls) == 4


@pytest.mark.parametrize(
    "bad,reason",
    [
        (ASK, "invalid_output"),
        (READ, "invalid_output"),
        (FINISH, "invalid_output"),
        (
            action(answer=encode(dict(verdict="PASS", basis="ok", issues=[], budget=900))),
            "invalid_output",
        ),
        (
            action(answer=encode(dict(verdict="NEED_REVISION", basis="again", issues=[]))),
            "invalid_output",
        ),
        (assess(claim=2), "invalid_issue"),
        (assess(criterion=2), "invalid_issue"),
        (assess(refs=["unknown"]), "invalid_issue"),
        (Reply("", "test", 5, 6, "refusal"), "refusal"),
    ],
)
async def test_malformed_or_unauthorized_decision_is_metered_not_executed(bad, reason):
    s = Script(DRAFT, bad)
    rt, rid = await start(s)
    result = await rt.recover(rid)
    assert result["status"] == "failed" and result["reason"] == reason
    assert result["calls"][-1]["metered"] and not s.hits and not result["humans"]
    assert not (await rt.get_result(rid))[0]["answer"]
    assert not await rt.get_proposal(rid)


@pytest.mark.parametrize(
    "limits,reason",
    [
        (Limits(max_calls=1), "calls"),
        (Limits(max_iterations=1), "iterations"),
        (Limits(max_cost_micros=65536, input_micros=1, output_micros=1), "cost"),
        (Limits(tokens=65536), "tokens"),
    ],
)
async def test_budget_insufficient_before_review(limits, reason):
    s = Script(DRAFT, OK)
    rt, rid = await start(s, limits=limits)
    status = await rt.recover(rid)
    assert status["status"] == "budget_exhausted" and status["reason"] == reason
    assert len(s.calls) == 1 and status["budget"]["calls"] == 1
    assert not (await rt.get_result(rid))[0]["answer"]
    assert (await rt.get_reviews(rid))[0]["disposition"] == "pending"


async def test_unknown_critic_dispatch_is_held_and_only_exact_receipt_released_once():
    s = Script(DRAFT, ModelError("transport"))
    rt, rid = await start(s)
    first = await rt.recover(rid)
    assert first["status"] == "waiting_receipt" and first["budget"]["held_tokens"] > 0
    ticket = s.calls[-1]
    s.receipts[ticket.call_id] = Receipt(
        replace(ticket, fingerprint=s.calls[0].fingerprint),
        reply=Reply(encode(OK), s.model, 11, 5),
    )
    assert (await rt.recover(rid))["status"] == "waiting_receipt"
    s.receipts[ticket.call_id] = replace(s.receipts[ticket.call_id], ticket=ticket)
    state = await rt.recover(rid)
    assert state["status"] == "completed" and state["budget"]["input_tokens"] == 111
    assert (await rt.recover(rid)) == state and len(s.calls) == 2
    assert len(await rt.get_reviews(rid)) == 1


@pytest.mark.parametrize(
    "field",
    [
        "target",
        "version",
        "decision",
        "candidate_call",
        "critic_call",
        "source_digest",
        "versions",
        "disposition",
        "draft",
        "answer",
    ],
)
async def test_old_feedback_or_answer_must_not_be_rebound_to_new_draft(field):
    db = Local()
    s = Script(candidate("all"), assess(), DRAFT, OK)
    rt, rid = await start(s, db=db)
    assert (await rt.recover(rid))["status"] == "completed"
    d = db.row()
    t = d["tasks"][0]
    first, last = t["reviews"]
    if field == "answer":
        t["answer"] = "not reviewed"
    elif field in ("source_digest", "versions"):
        last[field] = "changed" if field == "source_digest" else {"p1": "2"}
    else:
        last[field] = first[field]
    db.rows[next(iter(db.rows))] = encode(d)
    with pytest.raises(InvalidCheckpoint):
        await rt.get_result(rid)


async def test_cancellation_during_actual_supplement_does_not_publish():
    start_read = asyncio.Event()
    released = asyncio.Event()

    async def read(args):
        start_read.set()
        await released.wait()
        return (EXTRA,)

    s = Script(DRAFT, MORE, READ)
    rt, rid = await start(s, tool=s.tool(invoke=read))
    runner = asyncio.create_task(rt.recover(rid))
    await asyncio.wait_for(start_read.wait(), 3)
    assert await rt.cancel(rid)
    assert (await rt.get_status(rid))["status"] == "cancelled"
    released.set()  # An already sent read can return after cancellation.
    assert (await asyncio.wait_for(runner, 3))["status"] == "cancelled"
    assert len(s.calls) == 3 and not await rt.get_proposal(rid)
    assert not (await rt.get_result(rid))[0]["answer"]


async def test_revocation_between_receipt_commit_and_consumption_and_on_export():
    allowed = True

    async def grant(items):
        return allowed

    task = replace(STEP, verify=grant)
    db = Local()

    async def lost(d):
        if d["checkpoint"] == "model.received" and len(d["calls"]) == 2:
            raise StoreError("disconnect")

    db.after = lost
    s = Script(DRAFT, OK)
    rt, rid = await start(s, (task,), db=db)
    with pytest.raises(StoreError):
        await rt.recover(rid)
    allowed = False
    db.now += 50_000_000
    assert (await rt.recover(rid))["status"] == "failed"
    assert not db.row()["tasks"][0]["answer"]
    for read in (rt.get_reviews, rt.get_result, rt.get_proposal):
        with pytest.raises(PermissionError):
            await read(rid)
    allowed = True
    rt, rid = await start(Script(DRAFT, OK, DRAFT, OK), (task, TOTAL))
    assert (await rt.recover(rid))["status"] == "completed"
    assert (await rt.get_proposal(rid))["refs"] == ["p1"]
    allowed = False
    with pytest.raises(PermissionError):
        await rt.get_proposal(rid)


async def test_only_one_intervention_before_hard_stop_no_counter_reset():
    s = Script(READ, READ, assess("NEED_MORE_EVIDENCE", claim=0), READ, DRAFT)
    rt, rid = await start(s)
    status = await rt.recover(rid)
    assert (status["status"], status["reason"]) == ("no_progress", "no_new_material")
    assert len(s.hits) == 3 and len(s.calls) == 4
    assert [row["review"]["stalls"] for row in s.inputs] == [0, 1, 2, 2]
    assert s.inputs[2]["review"]["level"] == "stalled"
    assert not s.inputs[2]["review"]["candidate"]
    assert s.inputs[3]["review"]["instruction"] == "NEED_MORE_EVIDENCE"
    assert [r["level"] for r in await rt.get_reviews(rid)] == ["stalled"]


@pytest.mark.parametrize("outcome", ["PASS", "WAIT", "REJECT"])
async def test_no_candidate_no_false_pass(outcome):
    s = Script(READ, READ, assess(outcome, claim=0))
    rt, rid = await start(s)
    assert (await rt.recover(rid))["status"] == "no_progress"
    assert not (await rt.get_result(rid))[0]["answer"]


async def test_intervention_can_change_strategy_under_original_grant():
    read_two = action("tools", calls=[("read", {"page": 2})])
    seen = []

    async def read(args):
        seen.append(args.page)
        return (EXTRA,) if args.page == 2 else ()

    s = Script(
        READ,
        READ,
        assess("NEED_MORE_EVIDENCE", claim=0),
        read_two,
        candidate(refs=["p2"], reads=["read"]),
        OK,
    )
    rt, rid = await start(s, tool=s.tool(invoke=read))
    assert (await rt.recover(rid))["status"] == "completed"
    assert [r["level"] for r in await rt.get_reviews(rid)] == ["stalled", "step"]
    assert seen == [1, 1, 2]
    assert s.inputs[-1]["review"]["stalls"] == 0


@pytest.mark.parametrize(
    "responses,stop",
    [
        (
            [DRAFT, MORE, candidate("new text"), assess(reason="Changing prose only")],
            "REPEATED",
        ),
        (
            [
                DRAFT,
                MORE,
                candidate("first"),
                assess(code="MISREAD"),
                candidate("again"),
                assess(code="SCOPE"),
            ],
            "LIMIT",
        ),
        ([DRAFT, assess(code="PLAN")], "OUTSIDE_PLAN"),
        ([DRAFT, assess("WAIT")], "WAIT"),
        ([DRAFT, assess("REJECT")], "REJECT"),
    ],
)
async def test_repeated_or_unsatisfiable_demands_preserved_as_gaps(responses, stop):
    s = Script(*responses)
    rt, rid = await start(s)
    assert (await rt.recover(rid))["status"] == "failed"
    assert (await rt.get_reviews(rid))[-1]["disposition"] == stop
    assert len(s.calls) == len(responses) and not await rt.get_proposal(rid)


async def test_missing_criterion_read_claim_and_policy_failure_can_veto_model_pass():
    def check(view):
        assert not view.reads and view.items == (PAGE,) and view.expanded == {"p1"}
        return (issue(code="METHOD"),)

    task = replace(
        STEP,
        review=replace(POLICY, check=check, criteria=("one", "two"), required_tools=("read",)),
    )
    draft = candidate(reads=["read"])
    rt, rid = await start(Script(draft, OK, candidate("updated", reads=["read"]), OK), (task,))
    assert (await rt.recover(rid))["reason"] == "review_repeated"
    first, _ = await rt.get_reviews(rid)
    assert first["decision"]["verdict"] == "PASS"
    assert first["disposition"] == "NEED_REVISION"
    assert [(x["code"], x["criterion"]) for x in first["hard"]] == [
        ("CITATION", 1),
        ("MISSING", 2),
        ("MISSING", 1),
        ("METHOD", 1),
    ]
    assert not (await rt.get_result(rid))[0]["answer"]


@pytest.mark.parametrize(
    "draft,reason",
    [
        (candidate(refs=["not-sent"]), "invalid_refs"),
        (dict(DRAFT, refs=[]), "invalid_output"),
        (FINISH, "invalid_output"),
        (dict(DRAFT, answer='{"claims":[],"claims":[]}'), "invalid_output"),
        (
            dict(DRAFT, answer=encode(dict(**decode(DRAFT["answer"]), unreviewed="and more"))),
            "invalid_output",
        ),
    ],
)
async def test_unlinked_or_extra_prose_cannot_reach_critic(draft, reason):
    s = Script(draft, OK)
    rt, rid = await start(s)
    assert (await rt.recover(rid))["reason"] == reason
    assert not await rt.get_reviews(rid) and len(s.calls) == 1


async def test_passive_memory_alone_cannot_prove_a_fact_or_be_laundered_by_global():
    async def recall(goal):
        return (EXTRA,)

    task = replace(STEP, recall=recall, verify=verify)
    bad = candidate(refs=["p2"])
    s = Script(bad, OK, DRAFT, OK, bad, OK, DRAFT, OK)
    rt, rid = await start(s, (task, TOTAL))
    assert (await rt.recover(rid))["status"] == "completed"
    assert [[i["code"] for i in r["hard"]] for r in await rt.get_reviews(rid)] == [
        ["CITATION", "MISSING"],
        [],
        ["CITATION", "MISSING"],
        [],
    ]
    assert (await rt.get_proposal(rid))["versions"] == {"p1": "1"}


async def test_global_veto_and_partial_steps_cannot_publish():
    s = Script(DRAFT, OK, DRAFT, assess("NEED_MORE_EVIDENCE"))
    rt, rid = await start(s, (STEP, TOTAL))
    assert (await rt.recover(rid))["status"] == "partial"
    assert not await rt.get_proposal(rid)
    rows = await rt.get_reviews(rid)
    assert [r["disposition"] for r in rows] == ["PASS", "OUTSIDE_PLAN"]
    assert s.inputs[3]["review"]["steps"][0]["target"] == rows[0]["target"]
    assert s.inputs[3]["items"][0]["detail"] == PAGE.detail
    partial = candidate("Only one signed", complete=False)
    rt, rid = await start(Script(partial, OK, DRAFT, OK), (STEP, TOTAL))
    await rt.recover(rid)
    assert (await rt.get_reviews(rid))[-1]["hard"][0]["code"] == "PLAN"
    assert not await rt.get_proposal(rid)


async def test_global_is_a_verified_terminal_join_with_two_reviews_at_most():
    for bad in (
        replace(TOTAL, scope="other"),
        replace(TOTAL, verify=None),
        replace(TOTAL, tools=("read",)),
        replace(TOTAL, depends_on=()),
    ):
        with pytest.raises(ValueError, match="closed plan"):
            await start(Script(), (STEP, bad))
    s = Script(DRAFT, OK, DRAFT, assess(), candidate("new"), assess(code="METHOD"))
    rt, rid = await start(s, (STEP, TOTAL))
    assert (await rt.recover(rid))["status"] == "partial"
    assert (await rt.get_reviews(rid))[-1]["disposition"] == "LIMIT"
    assert not await rt.get_proposal(rid)


async def test_scope_join_fails_closed_on_global_denial_or_conflicting_version():
    async def deny(rows):
        return not rows

    s = Script(DRAFT, OK)
    rt, rid = await start(s, (STEP, replace(TOTAL, verify=deny)))
    assert (await rt.recover(rid))["reason"] == "permission"
    with pytest.raises(PermissionError):
        await rt.get_reviews(rid)
    s = Script(DRAFT, OK)

    async def accept(rows):
        return True

    rt, rid = await start(
        s, (STEP, replace(TOTAL, initial=(replace(PAGE, version="2"),), verify=accept))
    )
    assert (await rt.recover(rid))["reason"] == "permission"
    assert len(s.calls) == 2


@pytest.mark.parametrize("passive", [False, True])
async def test_guidance_source_reopened_by_tool_remains_guidance_after_join(passive):
    async def recall(goal):
        return (EXTRA,)

    async def guide(args):
        return (EXTRA,)

    task = replace(
        STEP,
        verify=verify,
        recall=recall if passive else None,
        review=replace(POLICY, context_tools=() if passive else ("read",)),
    )
    wrong = candidate(refs=["p2"])
    s = Script(READ, wrong, OK, DRAFT, OK, wrong, OK, DRAFT, OK)
    rt, rid = await start(
        s,
        (task, TOTAL),
        limits=Limits(max_calls=9, max_iterations=9),
        tool=s.tool(invoke=guide),
    )
    assert (await rt.recover(rid))["status"] == "completed"
    assert [x["disposition"] for x in await rt.get_reviews(rid)] == [
        "NEED_REVISION",
        "PASS",
        "NEED_REVISION",
        "PASS",
    ]
    assert (await rt.get_proposal(rid))["refs"] == ["p1"]


async def test_vague_feedback_cannot_start_a_revision():
    invalid = decode(assess()["answer"])
    invalid["issues"][0].update(reason="分析不够深入", suggestion="请继续研究")
    s = Script(DRAFT, action(answer=encode(invalid)))
    rt, rid = await start(s)
    assert (await rt.recover(rid))["reason"] == "invalid_output"
    assert len(s.calls) == 2


async def test_default_added_after_validation_cannot_commit_an_unreadable_receipt():
    claims = [dict(kind="fact", text="", refs=["p1"], covers=[1]) for _ in range(17)]
    draft = dict(claims=claims)
    length, extra = divmod(65525 - len(encode(draft)), len(claims))
    for i, c in enumerate(claims):
        c["text"] = "x" * (length + int(i < extra))
    assert len(encode(draft)) <= 65536 < len(encode(Draft.model_validate(draft).model_dump()))
    s = Script(action(answer=encode(draft), refs=["p1"]))
    db = Local()
    db.fail = "model.received"
    rt, rid = await start(s, db=db)
    with pytest.raises(StoreError):
        await rt.recover(rid)
    db.now += 40_000_000
    result = await s.host(db).recover(rid)
    assert result["reason"] == "invalid_output" and result["calls"][0]["metered"]
    assert (await rt.recover(rid)) == result and not result["active"]


@pytest.mark.parametrize("refs", [[], ["p1"]])
async def test_global_cannot_delete_all_findings_for_a_pass(refs):
    s = Script(
        DRAFT,
        OK,
        candidate("unknown", kind="uncertainty", refs=refs),
        OK,
        DRAFT,
        assess("WAIT"),
    )
    rt, rid = await start(s, (STEP, TOTAL))
    assert (await rt.recover(rid))["status"] == "partial"
    assert (await rt.get_reviews(rid))[1]["hard"][0]["code"] == "MISSING"
    assert not await rt.get_proposal(rid)


async def test_an_explicitly_bounded_question_can_remain_unknown_with_support():
    task = replace(TOTAL, review=replace(TOTAL.review, support=()))
    s = Script(DRAFT, OK, candidate("Not established from this page", kind="uncertainty"), OK)
    rt, rid = await start(s, (STEP, task))
    assert (await rt.recover(rid))["status"] == "completed"
    assert (await rt.get_proposal(rid))["uncertainty_only"]


async def test_issue_is_recorded_but_cannot_send_unanchored_instruction_back_to_executor():
    s = Script(
        DRAFT, assess(reason="当前分析不够深入。", suggestion="请你继续深入研究。", refs=[])
    )
    rt, rid = await start(s)
    assert (await rt.recover(rid))["reason"] == "review_unanchored"
    assert len(s.calls) == 2 and (await rt.get_reviews(rid))[0]["decision"]
    s = Script(DRAFT, assess(refs=[], anchor="signed units"), candidate("signed quantity"), OK)
    rt, rid = await start(s)
    assert (await rt.recover(rid))["status"] == "completed"


@pytest.mark.parametrize("global_review", [False, True])
async def test_identical_resubmission_cannot_resample_pass(global_review):
    prefix = (DRAFT, OK) if global_review else ()
    s = Script(*prefix, DRAFT, assess(), DRAFT, OK)
    rt, rid = await start(s, (STEP, TOTAL) if global_review else (STEP,))
    await rt.recover(rid)
    r = (await rt.get_reviews(rid))[-1]
    assert r["disposition"] == "UNCHANGED" and r["critic_call"] is None
    assert not await rt.get_proposal(rid)
    assert len(s.calls) == len(prefix) + 3


async def test_stall_preserves_unresolved_defect_and_draft_after_restart():
    db = Local()
    s = Script(
        DRAFT,
        MORE,
        READ,
        READ,
        assess("NEED_MORE_EVIDENCE", code="METHOD", claim=0),
        candidate("one delivery only"),
        OK,
    )

    async def cut(d):
        if d["checkpoint"] == "model.applied" and len(d["tasks"][0]["reviews"]) == 2:
            raise StoreError("lost confirmation")

    db.after = cut
    rt, rid = await start(s, db=db)
    with pytest.raises(StoreError):
        await rt.recover(rid)
    db.after = None
    db.now += 40_000_000
    restarted = s.host(db)
    assert (await restarted.recover(rid))["status"] == "completed"
    frame = s.inputs[5]["review"]
    assert frame["candidate"] == decode(DRAFT["answer"])
    assert [i["code"] for i in frame["feedback"]] == ["MISSING", "METHOD"]
    assert frame["stalls"] == 2 and frame["version"] == 1
    assert frame["prior_reads"][0]["call_id"] == s.hits[0][0].call_id
    assert s.inputs[4]["review"]["prior_reads"] == frame["prior_reads"]


@pytest.mark.parametrize("links", [{"refs": ["p1"]}, {"refs": [], "anchor": "Four"}])
async def test_stall_can_reference_the_draft_actually_in_view(links):
    advice = assess("NEED_MORE_EVIDENCE", claim=1, code="METHOD", **links)
    s = Script(DRAFT, MORE, READ, READ, advice, candidate("narrower"), OK)
    rt, rid = await start(s)
    assert (await rt.recover(rid))["status"] == "completed"
    assert s.inputs[4]["review"]["candidate"] == decode(DRAFT["answer"])
    assert (await rt.get_reviews(rid))[1]["version"] == 1

    s = Script(READ, READ, advice)
    rt, rid = await start(s)
    assert (await rt.recover(rid))["reason"] == "invalid_issue"
    assert s.inputs[2]["review"]["candidate"] is None


@pytest.mark.parametrize("allowed", [False, True])
async def test_tool_anchor_requires_an_available_capability(allowed):
    s = Script(
        DRAFT,
        assess("NEED_MORE_EVIDENCE", claim=0, refs=[], anchor="read"),
        candidate("narrower"),
        OK,
    )
    rt, rid = await start(s, tool=s.tool(policy=Policy.ALLOW if allowed else Policy.DENY))
    status = await rt.recover(rid)
    assert status["reason"] == ("review_passed" if allowed else "review_unanchored")
    assert len(s.calls) == (4 if allowed else 2)
    first = (await rt.get_reviews(rid))[0]
    assert first["available_tools"] == [x["name"] for x in s.inputs[1]["available_tools"]]


@pytest.mark.parametrize("guided", [False, True])
async def test_prompt_policy_survives_reopen_and_cannot_be_changed_by_resolver(guided):
    task = replace(STEP, review=replace(POLICY, guided=guided))
    with pytest.raises(ValueError, match="invalid review"):
        replace(POLICY, guided=1)
    s = Script(DRAFT, OK)
    db = Local()
    first = s.host(db)
    rid = await first.submit((task,))
    plan = db.row()["tasks"][0]["plan"]["review"]
    assert plan["version"] == ("critic/4" if guided else "critic/3")
    assert "guided" not in plan
    swapped = replace(task, review=replace(POLICY, guided=not guided))
    fork = Local()
    fork.rows = db.rows.copy()
    wrong = s.host(fork, resolve=lambda _: (swapped,))
    with pytest.raises(PermissionError):
        await wrong.get_reviews(rid)
    result = await wrong.recover(rid)
    assert (result["status"], result["reason"]) == ("failed", "permission")
    assert not s.hits and not s.calls
    back = s.host(db)
    assert (await back.recover(rid))["status"] == "completed"
    assert len(s.inputs) == 2
    assert all(i["review"].get("guided", False) is guided for i in s.inputs)


@pytest.mark.parametrize(
    "bad,reason",
    [
        (assess(refs=["line.43"]), "invalid_issue"),
        (assess(code="PLAN"), "review_outside_plan"),
        (assess(claim=2), "invalid_issue"),
        (
            action(
                answer=encode(
                    dict(verdict="PASS", basis="looks valid", issues=[issue().model_dump()])
                )
            ),
            "invalid_output",
        ),
        (
            action(
                answer=encode(dict(verdict="WAIT", basis="stop", issues=[issue().model_dump()]))
                + "}"
            ),
            "invalid_output",
        ),
    ],
)
async def test_schema_guidance_never_substitutes_for_runtime_checks(bad, reason):
    task = replace(STEP, review=replace(POLICY, guided=True))
    s = Script(DRAFT, bad)
    rt, rid = await start(s, tasks=(task,))
    result = await rt.recover(rid)
    assert result["status"] == "failed" and result["reason"] == reason
    assert len(s.calls) == 2 and result["calls"][-1]["metered"]
    assert not await rt.get_proposal(rid)


@pytest.mark.parametrize("guided", [False, True])
async def test_failed_branch_counts_without_body_are_not_evidence(guided):
    async def original(rows):
        return set(rows) <= {EXTRA}

    last = replace(
        TOTAL, initial=(EXTRA,), verify=original, review=replace(TOTAL.review, guided=guided)
    )
    s = Script(READ, DRAFT, assess("REJECT"), candidate("Another source", refs=["p2"]), OK)
    rt, rid = await start(s, (STEP, last))
    assert (await rt.recover(rid))["status"] == "failed"
    for prompt in s.inputs[-2:]:
        [other] = prompt["review"]["steps"]
        assert not other["draft"] and other["status"] == "failed" and not other["tools"]
        assert other.get("tool_receipts") == (1 if guided else None)
        assert other.get("nonempty_receipts") == (1 if guided else None)
        assert PAGE.summary not in encode(prompt) and "p1" not in encode(prompt)
    assert (await rt.get_reviews(rid))[-1]["disposition"] == "OUTSIDE_PLAN"
    assert not await rt.get_proposal(rid)
