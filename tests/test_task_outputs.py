"""Only explicit, verified edges carry reviewed results. No shared working memory."""

import asyncio
from dataclasses import asdict, replace

import pytest
from test_critic import DRAFT, EXTRA, OK, POLICY, STEP, TOTAL, assess, candidate, start, verify
from test_reliable_runtime import ASK, BASE, PAGE, READ, Local, Script
from test_routing import channel, pair, run

from agentx.llm import decode, encode, fingerprint
from agentx.runtime import Item, Limits, Runtime, Task
from agentx.runtime.outputs import lineage
from agentx.runtime.store import InvalidCheckpoint, StoreError
from agentx.runtime.work_state import definition

pytestmark = pytest.mark.asyncio

SUMMARY = replace(PAGE, detail="")
PRIVATE = Item("not_cited", "private-uncited-summary", detail="private-uncited-detail")


async def summaries(items):
    return all(i in (SUMMARY, EXTRA) for i in items)


NEXT = Task(
    "explain",
    "Examine discrepancy",
    (),
    depends_on=(STEP.key,),
    receives=(STEP.key,),
    verify=summaries,
    review=POLICY,
)
JOIN = replace(TOTAL, depends_on=(NEXT.key, STEP.key), receives=(STEP.key, NEXT.key))


async def audit(rt, rid):
    state, _ = await rt._read(rid)
    tasks = await rt._host.verify_all(state)
    return {row["task_key"]: row for row in lineage(state, tasks, rt._host.tools)}


async def test_contract_requires_explicit_same_scope_reviewed_sources():
    assert "receives" not in definition(STEP)
    assert definition(NEXT)["receives"] == [STEP.key]
    script = Script()
    with pytest.raises(ValueError, match="durable"):
        Runtime(script, (script.tool(),)).submit((STEP, NEXT))
    for change in (
        {"receives": [STEP.key]},
        {"receives": (STEP.key, STEP.key)},
        {"receives": ("unknown",)},
        {"receives": (NEXT.key,), "depends_on": (NEXT.key,)},
        {"verify": None},
        {"review": None},
    ):
        with pytest.raises(ValueError):
            replace(NEXT, **change)
    for source in (
        BASE,
        replace(STEP, scope="different"),
        replace(STEP, review=replace(POLICY, objective="different")),
    ):
        with pytest.raises(ValueError, match="matching reviewed step"):
            await start(Script(), (source, NEXT))
    for bad in (
        replace(JOIN, receives=(STEP.key,)),
        replace(JOIN, tools=("read",)),
        replace(JOIN, recall=lambda _: ()),
    ):
        with pytest.raises(ValueError, match="closed plan"):
            await start(Script(), (STEP, NEXT, bad))


async def test_reversed_graph_exposes_cited_summaries_only_to_step_and_critic():
    first = replace(STEP, initial=(PRIVATE,))
    report = candidate("Signed quantity differs", reads=["read"])
    db, s = Local(), Script(ASK, READ, report, OK, DRAFT, OK, DRAFT, OK)
    plan = (JOIN, NEXT, first)
    rt, rid = await start(s, plan, db=db)
    assert (await rt.recover(rid))["status"] == "waiting_human"
    (q,) = await rt.pending(rid)
    await rt.respond(rid, q["request_id"], answer="private-local-clarification")
    result = await rt.recover(rid)
    assert result["status"] == "completed"
    lineage_by_key = await audit(rt, rid)
    parent = lineage_by_key[first.key]
    child = lineage_by_key[NEXT.key]
    assert parent["definition_digest"] == fingerprint(definition(first))
    assert parent["tools"] == [
        {"name": "read", "version": "1", "call_ids": [s.hits[0][0].call_id]}
    ]
    assert parent["reviews"][-1]["critic_call"] == s.calls[3].call_id
    assert child["sent_call_ids"] == [ticket.call_id for ticket in s.calls[4:6]]
    assert parent["output_versions"] == child["inputs"] == {"p1": PAGE.version}
    assert child["dependencies"] == [
        dict(
            task_key=first.key,
            task_id=parent["task_id"],
            status="completed",
            result_ref=parent["result_ref"],
            authorized=True,
            received=True,
        )
    ]
    assert len({r["result_ref"] for r in lineage_by_key.values()}) == 3
    for request in s.inputs[4:6]:
        assert request["items"] == [asdict(SUMMARY)]
        assert not request["human"] and not request["feedback"] and not request["previous"]
        assert request["review"]["inputs"] == [
            dict(
                key=first.key,
                version=1,
                result_ref=parent["result_ref"],
                versions={"p1": PAGE.version},
                claims=[dict(kind="fact", text="Signed quantity differs", refs=["p1"])],
            )
        ]
        assert not request["review"]["steps"]
    for request in s.inputs[6:]:
        assert request["items"] == [asdict(PAGE)]
        assert not request["tools"] and "inputs" not in request["review"]
        for step in request["review"]["steps"]:
            assert step["result_ref"] == lineage_by_key[step["key"]]["result_ref"]
            assert "tools" not in step and "reads" not in step["draft"]["claims"][0]
    assert "private-" not in encode([s.inputs[4:], result, lineage_by_key])
    assert "Signed quantity differs" not in encode(result)
    assert len((await rt.get_proposal(rid))["refs"]) == 1
    # The checkpoint holds the original once. Derived input is reconstructed on restart.
    for t in db.row()["tasks"][:2]:
        assert not t["plan"]["initial"] and not t["work"]["additions"]
    restarted = s.host(db, resolve=lambda _: plan)
    assert await audit(restarted, rid) == lineage_by_key
    assert await restarted.recover(rid) == result and len(s.calls) == 8


async def test_order_only_is_private_and_result_identity_cannot_be_a_content_hash():
    independent = replace(STEP, key="peer", depends_on=(STEP.key,))
    recipient = replace(NEXT, depends_on=(STEP.key, independent.key))
    s = Script(DRAFT, OK, DRAFT, OK, DRAFT, OK)
    rt, rid = await start(s, (recipient, independent, STEP))
    assert (await rt.recover(rid))["status"] == "completed"
    assert "inputs" not in s.inputs[2]["review"]
    assert [i["key"] for i in s.inputs[4]["review"]["inputs"]] == [STEP.key]
    records = await audit(rt, rid)
    assert records[STEP.key]["result_ref"] != records[independent.key]["result_ref"]
    assert [r["received"] for r in records[NEXT.key]["dependencies"]] == [True, False]


async def test_revisions_publish_only_the_passed_claim_and_its_own_citations():
    fixed = candidate("Signed by the consignee", refs=["p2"])
    s = Script(candidate("discarded"), assess(), fixed, OK, fixed, OK)
    tasks = (replace(STEP, initial=(PAGE, EXTRA)), NEXT)
    rt, rid = await start(s, tasks)
    assert (await rt.recover(rid))["status"] == "completed"
    for request in s.inputs[4:]:
        (source,) = request["review"]["inputs"]
        assert source["version"] == 2 and source["versions"] == {"p2": EXTRA.version}
        assert request["items"] == [asdict(EXTRA)]
        assert "discarded" not in encode(request) and not request["review"]["feedback"]


async def test_combined_summaries_do_not_silently_drop_evidence_to_fit():
    one = replace(STEP, initial=(Item("p1", "x" * 6_000),))
    two = replace(STEP, key="peer", depends_on=(STEP.key,), initial=(Item("p2", "y" * 6_000),))
    deps = (one.key, two.key)
    downstream = replace(NEXT, depends_on=deps, receives=deps, verify=accept)
    s = Script(DRAFT, OK, candidate(refs=["p2"]), OK)
    rt, rid = await start(s, (one, two, downstream), limits=Limits(input_bytes=14_000))
    result = await rt.recover(rid)
    assert result["tasks"][-1]["reason"] == "context" and len(s.calls) == 4
    last = (await audit(rt, rid))[downstream.key]
    assert set(last["inputs"]) == {"p1", "p2"} and not last["sent_call_ids"]


async def test_permitted_received_and_dispatched_are_distinct_after_a_stop():
    db, s = Local(), Script(DRAFT, OK)
    db.fail = "task.completed"
    rt, rid = await start(s, (NEXT, STEP), db=db, limits=Limits(max_calls=2))
    with pytest.raises(StoreError):
        await rt.recover(rid)
    child = (await audit(rt, rid))[NEXT.key]
    assert child["dependencies"][0]["authorized"]
    assert not child["dependencies"][0]["received"] and not child["inputs"]
    db.now += 30_000_000
    assert (await rt.recover(rid))["tasks"][0]["status"] == "budget_exhausted"
    child = (await audit(rt, rid))[NEXT.key]
    assert child["dependencies"][0]["received"] and child["inputs"] == {"p1": PAGE.version}
    assert not child["sent_refs"] and not child["sent_call_ids"] and not child["result_ref"]


async def test_same_run_number_and_same_material_are_bound_to_separate_sessions():
    db = Local()
    plan = (NEXT, STEP)

    async def drive(scope):
        s = Script(DRAFT, OK, DRAFT, OK)
        rt = s.host(db, scope=scope, resolve=lambda _: plan)
        rid = await rt.submit(plan, run_id=1401)
        assert (await rt.recover(rid))["status"] == "completed"
        return rt, (await audit(rt, rid))[STEP.key]["result_ref"]

    (first, left), (second, right) = await asyncio.gather(drive("one"), drive("two"))
    assert left != right
    raw = decode(db.rows[second._scope, 1401])
    raw["tasks"][0]["work"]["input_results"][STEP.key] = left
    db.rows[second._scope, 1401] = encode(raw)
    with pytest.raises(InvalidCheckpoint):
        await second.get_result(1401)
    assert await first.get_result(1401)


@pytest.mark.parametrize("role", ["executor", "step"])
async def test_share_policy_checks_forwarded_claim_before_adapter_even_for_sizing(role):
    seen = []
    writer, judge = channel("writer", DRAFT, DRAFT), channel("judge", OK, OK)

    def share(current, name, model, request):
        return current != role or not decode(request.data)["review"].get("inputs")

    def size(request):
        seen.append(decode(request.data))
        return 1

    denied = writer if role == "executor" else judge
    denied.provider.input_size = size
    _, _, _, status = await run(
        pair(writer, judge, share=share),
        (STEP, NEXT),
        limits=Limits(max_cost_micros=1_000_000, input_micros=1, output_micros=1),
    )
    assert status["tasks"][1]["reason"] == "permission"
    assert len(denied.provider.calls) == 1
    assert seen and not any(row["review"].get("inputs") for row in seen)


@pytest.mark.parametrize("passive", [True, False])
async def test_memory_stays_guidance_across_two_hops_even_after_a_fresh_read(passive):
    async def recall(goal):
        return (PAGE,)

    a = replace(
        STEP,
        initial=(EXTRA,),
        verify=verify,
        recall=recall if passive else None,
        review=replace(POLICY, context_tools=() if passive else ("read",)),
    )
    b = replace(NEXT, tools=("read",), verify=accept)
    c = replace(NEXT, key="c", depends_on=(b.key,), receives=(b.key,))
    both = candidate(refs=["p1", "p2"])
    s = Script(READ, both, OK, READ, both, OK, DRAFT, assess("REJECT"))
    rt, rid = await start(s, (c, b, a))
    assert (await rt.recover(rid))["status"] == "partial"
    for request in s.inputs[3:]:
        assert request["review"]["memory_only"] == ["p1"]
    assert [i["key"] for i in s.inputs[6]["review"]["inputs"]] == [b.key]
    failed = next(row for row in await rt.get_reviews(rid) if row["disposition"] == "REJECT")
    assert [issue["code"] for issue in failed["hard"]] == ["CITATION", "MISSING"]
    assert (await audit(rt, rid))[c.key]["result_ref"] is None


async def accept(rows):
    return True


@pytest.mark.parametrize(
    "change", [{"version": "2"}, {"summary": "other"}, {"detail": "other"}]
)
async def test_two_sources_disagree_even_if_detail_would_be_omitted(change):
    second = replace(
        STEP, key="peer", depends_on=(STEP.key,), initial=(replace(PAGE, **change),)
    )
    deps = (STEP.key, second.key)
    recipient = replace(NEXT, depends_on=deps, receives=deps, verify=accept)
    s = Script(DRAFT, OK, DRAFT, OK)
    rt, rid = await start(s, (recipient, second, STEP))
    status = await rt.recover(rid)
    assert status["reason"] == "permission" and len(s.calls) == 4
    with pytest.raises(PermissionError):
        await rt.get_reviews(rid)


async def test_reopening_summary_cannot_change_original_detail_on_a_later_hop():
    async def wrong(args):
        return (replace(PAGE, detail="different-original"),)

    last = replace(
        NEXT,
        key="c",
        depends_on=(NEXT.key,),
        receives=(NEXT.key,),
        tools=("read",),
        verify=accept,
    )
    s = Script(DRAFT, OK, DRAFT, OK, READ)
    rt, rid = await start(s, (last, NEXT, STEP), tool=s.tool(invoke=wrong))
    status = await rt.recover(rid)
    assert status["tasks"][0]["reason"] == "permission"
    assert len(s.calls) == 5 and "different-original" not in encode(s.inputs)


@pytest.mark.parametrize("fail", [False, True])
async def test_failed_or_insufficient_result_only_contributes_its_status_to_global(fail):
    action = candidate("Do not forward", complete=fail)
    global_task = replace(JOIN, initial=(EXTRA,))
    s = Script(action, assess("REJECT") if fail else OK, candidate(refs=["p2"]), OK)
    rt, rid = await start(s, (global_task, NEXT, STEP))
    status = await rt.recover(rid)
    assert status["tasks"][1]["status"] == "blocked" and len(s.calls) == 4
    assert "Do not forward" not in encode(s.inputs[2:])
    assert s.inputs[-1]["items"] == [asdict(EXTRA)]
    assert all(x["draft"] is None for x in s.inputs[-1]["review"]["steps"])
    assert status["tasks"][0]["reason"] == "review_outside_plan"
    assert not await rt.get_proposal(rid)


@pytest.mark.parametrize("source_denied", [True, False])
async def test_revocation_after_acceptance_stops_exposure(source_denied):
    visible = True
    received = []

    async def source(items):
        return visible or not source_denied

    async def receiver(items):
        if items:
            received.append(items)
        return not items or source_denied or visible

    async def revoke(d):
        nonlocal visible
        if d["checkpoint"] == "task.completed":
            visible = False

    db, s = Local(), Script(DRAFT, OK)
    db.after = revoke
    plan = (replace(NEXT, verify=receiver), replace(STEP, verify=source))
    rt, rid = await start(s, plan, db=db)
    assert (await rt.recover(rid))["reason"] == "permission"
    assert len(s.calls) == 2
    assert bool(received) is not source_denied
    with pytest.raises(PermissionError):
        await rt.get_result(rid)


async def test_original_is_reverified_after_child_intent_before_sharing_with_provider():
    allowed = True

    async def verify_original(rows):
        return allowed

    async def revoke(d):
        nonlocal allowed
        if d["checkpoint"] == "model.sent" and len(d["calls"]) == 3:
            allowed = False

    db, s = Local(), Script(DRAFT, OK)
    db.after = revoke
    rt, rid = await start(s, (NEXT, replace(STEP, verify=verify_original)), db=db)
    result = await rt.recover(rid)
    assert not allowed and result["reason"] == "permission"
    assert len(s.calls) == 2 and len(result["calls"]) == 3
    assert result["unsettled"] and result["budget"]["held_tokens"]


async def test_recovery_consumes_child_receipt_once_and_rejects_rebinding():
    db, s = Local(), Script(DRAFT, OK, DRAFT, OK)

    async def lost(d):
        if d["checkpoint"] == "model.received" and len(d["calls"]) == 4:
            raise StoreError("commit confirmation lost")

    db.after = lost
    plan = (NEXT, STEP)
    rt, rid = await start(s, plan, db=db)
    with pytest.raises(StoreError):
        await rt.recover(rid)
    db.now += 30_000_000
    restarted = s.host(db, resolve=lambda _: plan)
    assert (await restarted.recover(rid))["status"] == "completed"
    assert len(s.calls) == 4 and len(await restarted.get_reviews(rid)) == 2
    denied = s.host(db, resolve=lambda _: (replace(NEXT, receives=()), STEP))
    with pytest.raises(PermissionError):
        await denied.get_result(rid)


@pytest.mark.parametrize("after_child_review", [True, False])
async def test_accepted_result_identity_is_pinned_before_first_recipient_call(
    after_child_review,
):
    db, s = Local(), Script(DRAFT, OK, DRAFT, OK)

    async def lost(d):
        if d["checkpoint"] == "task.started" and d["tasks"][0]["started_us"]:
            raise StoreError("commit confirmation lost")

    rt, rid = await start(s, (NEXT, STEP), db=db)
    if after_child_review:
        assert (await rt.recover(rid))["status"] == "completed"
    else:
        db.after = lost
        with pytest.raises(StoreError):
            await rt.recover(rid)
        assert len(s.calls) == 2
    assert db.row()["tasks"][0]["work"]["input_results"][STEP.key]
    # Replacing a valid PASS receipt with a different PASS on the very same draft
    # must invalidate the consumer even though material, text and refs still match.
    raw = db.row()
    upstream = raw["tasks"][1]["reviews"][-1]
    decision = decode(OK["answer"]) | {"basis": "another inspection"}
    upstream["decision"] = decision
    call = next(c for c in raw["calls"] if c["call_id"] == upstream["critic_call"])
    call["result_digest"] = fingerprint({"action": OK | {"answer": encode(decision)}})
    db.rows[next(iter(db.rows))] = encode(raw)
    with pytest.raises(InvalidCheckpoint, match="invalid working memory"):
        await rt.get_reviews(rid)
