"""Approved, run-local result edges. Rebuild projections from the original receipts."""

from dataclasses import replace
from graphlib import TopologicalSorter

from agentx.llm import fingerprint
from agentx.runtime.assessment import consistent
from agentx.runtime.checkpoint import OPEN, Checkpoint, TaskState
from agentx.runtime.context import _combine
from agentx.runtime.contracts import Item, Task, Tool, checked_items
from agentx.runtime.store import InvalidCheckpoint
from agentx.runtime.work_state import BoundInputs, load_work


def ordered(state: Checkpoint) -> list[TaskState]:
    """The host can declare a task before its sources. Keep the saved task IDs."""
    index = {t.plan["key"]: t for t in state.tasks}
    graph = {key: t.plan["depends_on"] for key, t in index.items()}
    return [index[key] for key in TopologicalSorter(graph).static_order()]


def result_ref(state: Checkpoint, t: TaskState) -> str | None:
    """Identify a passed result, not a task name, text hash or unreviewed draft."""
    if t.status != "completed" or not t.plan.get("review"):
        return None
    if not consistent(state, t):
        raise InvalidCheckpoint("invalid result identity")
    last = t.reviews[-1]
    return fingerprint(
        [
            "result/1",
            state.scope,
            state.run_id,
            state.authority,
            t.task_id,
            t.attempt_id,
            last.target,
            last.critic_call,
            state.invocation(last.critic_call).result_digest,
        ]
    )


def projected(state: Checkpoint, source: TaskState, *, aggregate: bool = False) -> dict:
    """Only accepted claims, original citations and the exact producing version."""
    ref = result_ref(state, source)
    if ref is None or source.plan["review"]["level"] != "step":
        raise InvalidCheckpoint("unapproved result input")
    last = source.reviews[-1]
    return result_fields(
        source.plan["key"],
        last.version,
        ref,
        {r: last.versions[r] for r in source.refs},
        last.draft.claims,
        aggregate=aggregate,
    )


def result_fields(key, version, ref, versions, claims, *, aggregate: bool) -> dict:
    """One public result shape for both delivery and size accounting."""
    fields = {"kind", "text", "refs"}
    if aggregate:
        fields.add("covers")
    return dict(
        key=key,
        version=version,
        result_ref=ref,
        versions=versions,
        claims=[claim.model_dump(include=fields) for claim in claims],
    )


def inputs(state: Checkpoint, t: TaskState) -> list[dict]:
    sources = {x.plan["key"]: x for x in state.tasks}
    return [projected(state, sources[key]) for key in t.plan["receives"]]


def guidance(state: Checkpoint, receiver: TaskState) -> set[str]:
    """A cited memory stays guidance through every *explicit* hop in the DAG."""
    exported: dict[str, set[str]] = {}
    for t in ordered(state):
        inherited = set()
        for key in t.plan.get("receives", ()):
            inherited.update(exported.get(key, ()))
        if t.task_id == receiver.task_id:
            return inherited
        if t.status != "completed" or not t.plan.get("review"):
            continue
        inherited.update(row["ref"] for row in t.work["passive"])
        for row in t.work["previous"] + t.work["feedback"]:
            if row["name"] in t.plan["review"]["context_tools"]:
                inherited.update(row["refs"])
        exported[t.plan["key"]] = inherited.intersection(t.refs)
    raise InvalidCheckpoint("unknown input recipient")


def _receiver(task: Task, originals: dict[str, Item], results: dict[str, str]) -> Task:
    # A Step gets summaries and can open originals with its *own* authorized tools.
    # A Global cannot call tools. Its independent verifier must approve the cited
    # originals. A same-ref conflict must be detected even when hiding the detail.
    initial = {i.ref: i for i in task.initial}
    for item in originals.values():
        _combine(initial, item if task.review.level == "global" else replace(item, detail=""))

    try:
        # Valid, unique items from multiple receipts can exceed a single Task's
        # input envelope. Refuse this transfer without losing the source run.
        checked_items(tuple(initial.values()), 1_048_576)
    except ValueError:
        return replace(task, verify=BoundInputs({}, {}, task.verify, over_capacity=True))
    details = {ref: fingerprint(i.detail) for ref, i in originals.items() if i.detail}
    return replace(
        task, initial=tuple(initial.values()), verify=BoundInputs(results, details, task.verify)
    )


def derive(state, tasks, tools, ensure_current):
    """Populate only approved edges. Never save a second copy of the source records."""
    index = {t.plan["key"]: t for t in state.tasks}
    needed = {key for task in tasks.values() for key in task.receives}
    produced: dict[str, tuple[Item, ...]] = {}
    accepted = {}
    for t in ordered(state):
        task = tasks[t.task_id]
        originals = {}
        if task.receives:
            # Even a ready input cannot be sent while another mandatory dependency
            # is unresolved. Only fixed graphs allow a Global to diagnose gaps.
            deps = [index[key] for key in task.depends_on]
            if any(d.status in OPEN for d in deps) or (
                (state.planning is not None or task.review.level == "step")
                and any(d.status != "completed" for d in deps)
            ):
                if t.started_us:
                    raise InvalidCheckpoint("unready input recipient")
                continue
            results = {k: accepted[k] for k in task.receives if index[k].status == "completed"}
            for key in results:
                for item in produced[key]:
                    _combine(originals, item)
            task = tasks[t.task_id] = _receiver(task, originals, results)
            if task.verify.over_capacity and t.started_us:
                raise InvalidCheckpoint("oversized input was dispatched")
        if task.key in needed and t.status == "completed":
            ref = result_ref(state, t)
            if ref is None:
                raise InvalidCheckpoint("unreviewed input")
            accepted[task.key] = ref
            work = load_work(task, tools, t.work)
            work.check_grants()
            ensure_current(state, t, work, t.reviews[-1])
            rows = work.items()
            for item in originals.values():
                _combine(rows, item)
            produced[task.key] = tuple(rows[ref] for ref in t.refs)


def lineage(state: Checkpoint, tasks: dict[int, Task], tools: dict[str, Tool]) -> list[dict]:
    """For an authorized content read after Binding.verify_all on the same snapshot."""
    index = {t.plan["key"]: t for t in state.tasks}
    results = {key: result_ref(state, t) for key, t in index.items()}
    rows = []
    for key, t in index.items():
        task = tasks[t.task_id]
        work = load_work(task, tools, t.work) if t.work is not None else None
        items = work.items() if work else {}
        received = t.work.get("input_results", {}) if t.work else {}
        calls = [c for c in state.calls if c.task_id == t.task_id and c.sent_us]
        rows.append(
            dict(
                task_key=key,
                task_id=t.task_id,
                attempt_id=t.attempt_id,
                status=t.status,
                sent_call_ids=[c.call_id for c in calls],
                definition_digest=fingerprint(t.plan),
                goal_digest=fingerprint(t.plan["goal"]),
                criteria=list(task.review.criteria) if task.review else [],
                inputs={ref: item.version for ref, item in items.items()},
                sent_refs=sorted(work.sent) if work else [],
                dependencies=[
                    dict(
                        task_key=k,
                        task_id=index[k].task_id,
                        status=index[k].status,
                        result_ref=results[k],
                        authorized=k in task.receives,
                        received=k in received,
                    )
                    for k in task.depends_on
                ],
                tools=[
                    dict(
                        name=name,
                        version=tools[name].version,
                        call_ids=[
                            c.call_id for c in calls if c.kind == "tool" and c.name == name
                        ],
                    )
                    for name in task.tools
                ],
                reviews=[
                    dict(
                        target=r.target,
                        version=r.version,
                        level=r.level,
                        candidate_call=r.candidate_call,
                        critic_call=r.critic_call,
                        disposition=r.disposition,
                        material_digest=r.material_digest,
                    )
                    for r in t.reviews
                ],
                result_ref=results[key],
                output_versions={ref: items[ref].version for ref in t.refs}
                if results[key]
                else {},
            )
        )
    return rows
