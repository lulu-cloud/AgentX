"""Review transitions for durable tasks. All facts come from the authorized projection."""

from dataclasses import replace

from agentx.llm import decode, fingerprint
from agentx.runtime import outputs
from agentx.runtime.assessment import Round, pending
from agentx.runtime.checkpoint import OPEN
from agentx.runtime.context import _combine
from agentx.runtime.critic import Draft, Inspection, Issue, Read, Verdict, candidate_action
from agentx.runtime.store import InvalidCheckpoint
from agentx.runtime.work_state import dump_work, load_work


def validate_plan(tasks, tools):
    index = {t.key: t for t in tasks}
    for task in tasks:
        policy = task.review
        if not policy:
            continue
        if any(not tools[k].read_only for k in task.tools):
            raise ValueError("reviewed investigations must be read only")
        for key in task.receives:
            source = index.get(key)
            if (
                source is None
                or not source.review
                or source.review.level != "step"
                or source.scope != task.scope
                or source.review.objective != policy.objective
            ):
                raise ValueError("result inputs require a matching reviewed step")
        if policy.level == "global":
            # The application's explicit join. Never import another run or expand
            # capabilities. An isolated global check can audit a supplied dossier.
            others = [t for t in tasks if t.key != task.key]
            if (
                task.tools
                or task.recall
                or not task.verify
                or set(task.depends_on) != {t.key for t in others}
                or (task.receives and set(task.receives) != set(task.depends_on))
                or any(
                    not t.review
                    or t.review.level != "step"
                    or t.scope != task.scope
                    or t.review.objective != policy.objective
                    for t in others
                )
            ):
                raise ValueError("global review requires a verified, closed plan")


def join(state, tasks, tools):
    """Rebuild explicit edges first. Preserve the original fixed Global protocol."""
    if any(task.receives for task in tasks.values()):
        outputs.derive(state, tasks, tools, ensure_current)
    for t in state.tasks:
        task = tasks[t.task_id]
        if task.receives or not task.review or task.review.level != "global":
            continue
        deps = [x for x in state.tasks if x.plan["key"] in task.depends_on]
        if any(x.status in OPEN for x in deps):
            continue
        rows = {i.ref: i for i in task.initial}
        for step in deps:
            if step.status in ("completed", "insufficient_information"):
                work = load_work(tasks[step.task_id], tools, step.work)
                for item in work.items().values():
                    _combine(rows, item)
        tasks[t.task_id] = replace(task, initial=tuple(rows.values()))
    return tasks


def _activity(state, t, step):
    if t.plan["review"]["version"] != "critic/4":
        return {}
    # A failed dependency did not deliver a usable answer. Only disclose the
    # number of applied read receipts, never its arguments, attempted draft or items.
    rows = [
        c
        for c in state.calls
        if c.task_id == step.task_id
        and c.kind == "tool"
        and c.stage == "applied"
        and c.received_us
        and not c.error
    ]
    return activity_counts(len(rows), sum(bool(c.result_refs) for c in rows))


def activity_counts(total, nonempty):
    return {"tool_receipts": total, "nonempty_receipts": nonempty}


def step_fields(key, status, criteria, activity, result):
    row = dict(key=key, status=status, criteria=criteria, draft=None, **activity)
    if result is not None:
        row.update(result)
        row["draft"] = {"claims": row.pop("claims")}
    return row


def steps(state, t):
    if t.plan["review"]["level"] != "global":
        return []
    if t.plan.get("receives"):
        # A failed or insufficient task contributes its status, never its drafts.
        index = {x.plan["key"]: x for x in state.tasks}
        rows = []
        for key in t.plan["receives"]:
            x = index[key]
            rows.append(
                step_fields(
                    key,
                    x.status,
                    x.plan["review"]["criteria"],
                    _activity(state, t, x),
                    outputs.projected(state, x, aggregate=True)
                    if x.status == "completed"
                    else None,
                )
            )
        return rows
    return [
        dict(
            key=x.plan["key"],
            status=x.status,
            criteria=x.plan["review"]["criteria"],
            draft=decode(x.answer) if x.answer else None,
            target=x.reviews[-1].target if x.reviews else None,
            tools=x.work["previous"]
            + [{k: r[k] for k in ("name", "status", "refs")} for r in x.work["feedback"]]
            if x.answer
            else [],
            **_activity(state, t, x),
        )
        for x in state.tasks
        if x.plan["key"] in t.plan["depends_on"]
    ]


def memory_only(state, t, work):
    # A second read through an active guidance tool cannot turn recalled guidance
    # into primary evidence. Preserve that distinction across the global join.
    refs = set(work.passive)
    refs.update(
        ref
        for r in work.completed
        if r["name"] in work.task.review.context_tools
        for ref in r["refs"]
    )
    if work.task.receives:
        refs.update(outputs.guidance(state, t))
    elif work.task.review.level == "global":
        for x in state.tasks:
            if x.answer and x.plan["key"] in work.task.depends_on:
                refs.update(r["ref"] for r in x.work["passive"])
                for row in x.work["previous"] + x.work["feedback"]:
                    if row["name"] in x.plan["review"]["context_tools"]:
                        refs.update(row["refs"])
    return refs


def _require_links(policy, draft, issues, available):
    for issue in issues:
        if (
            type(issue) is not Issue
            or issue.criterion > len(policy.criteria)
            or issue.claim > (len(draft.claims) if draft else 0)
            or not set(issue.refs) <= available
        ):
            raise ValueError("unbound issue")


def checks(state, t, work, draft, complete):
    """Only use reliable structure. A self-declared criterion link is not semantic proof."""
    policy = work.task.review
    items = work.items()
    issues = []
    covered = set()
    supported = set()
    reads = tuple(
        Read(row["name"], tuple(row["refs"])) for row in work.completed if row["status"] == "ok"
    )
    passive = memory_only(state, t, work)

    def missing(criterion, reason, suggestion):
        issues.append(
            Issue(
                code="MISSING",
                criterion=criterion,
                claim=0,
                refs=[],
                reason=reason,
                suggestion=suggestion,
            )
        )

    for i, claim in enumerate(draft.claims, 1):
        covered.update(claim.covers)
        if max(claim.covers) > len(policy.criteria):
            raise ValueError("unknown criterion")

        def citation(reason, claim=claim, i=i):
            issues.append(
                Issue(
                    code="CITATION",
                    criterion=claim.covers[0],
                    claim=i,
                    refs=claim.refs,
                    reason=reason,
                    suggestion="请核实对应材料，改正引用或明确欠缺的依据。",
                )
            )

        if claim.kind != "uncertainty" and not set(claim.refs) - passive:
            citation("该主张没有直接材料，记忆不能单独作为依据。")
        if (
            claim.kind in ("fact", "evidence", "inference", "counterevidence")
            and set(claim.refs) - passive
        ):
            supported.update(claim.covers)
        for tool in claim.reads:
            if not any(
                r.name == tool and (not claim.refs or set(r.refs) & set(claim.refs))
                for r in reads
            ):
                citation("本任务没有与所称读取对应的成功工具记录。")
                break
    for index in range(1, len(policy.criteria) + 1):
        if index not in covered:
            missing(index, "候选未覆盖该验收项。", "请逐项说明结论或尚缺依据。")
    if complete:
        required = policy.support
        if required is None and not supported:
            missing(
                1, "没有任何附带原始依据的实质判断。", "保留可核查的判断或明确提交信息不足。"
            )
        elif required is not None:
            for index in required:
                if index not in supported:
                    missing(
                        index,
                        "必答项只保留了假设、预测或未知。",
                        "核对可用原文或明确提交信息不足。",
                    )
            if not required and not set(draft.refs()) - passive:
                missing(1, "没有证据说明调查边界。", "注明调查依据或明确提交信息不足。")
    if complete and set(policy.required_tools) - {r.name for r in reads}:
        missing(1, "尚无必查工具的成功执行记录。", "请在原授权内核查必查项或报告信息不足。")
    if any(row["status"] != "completed" for row in steps(state, t)) and complete:
        issues.append(
            Issue(
                code="PLAN",
                criterion=1,
                claim=0,
                refs=[],
                reason="原计划有未完成的任务。",
                suggestion="交应用层处理未完成任务。",
            )
        )
    if policy.check:
        context = Inspection(
            draft.model_copy(deep=True),
            complete,
            tuple(items.values()),
            frozenset(work.detail_seen),
            reads,
        )
        try:
            extra = policy.check(context)
            if type(extra) is not tuple or len(extra) > 32:
                raise ValueError
            _require_links(policy, draft, extra, items.keys())
            issues.extend(i.model_copy(deep=True) for i in extra)
        except Exception:
            raise PermissionError("invalid application check") from None
    return issues


def _sources(state, t, work, previous):
    parents = steps(state, t)
    if work.task.receives and work.task.review.level == "step":
        parents = outputs.inputs(state, t)
    return fingerprint([dump_work(work), parents, [r.model_dump() for r in previous]])


def _material(work):
    return fingerprint(
        [
            sorted(
                (ref, item.version, item.summary, item.detail)
                for ref, item in work.items().items()
            ),
            sorted(work.detail_seen),
            work.human,
        ]
    )


def ensure_current(state, t, work, r):
    if (
        r.target != r.identify(state, t)
        or r.source_digest != _sources(state, t, work, t.reviews[:-1])
        or r.material_digest != _material(work)
        or r.versions != {k: v.version for k, v in work.items().items()}
    ):
        raise InvalidCheckpoint("stale review target")


def _open(state, t, work, *, draft=None, call=None, complete=False, issues=None):
    r = Round(
        level=work.task.review.level if draft else "stalled",
        version=sum(row.draft is not None for row in t.reviews) + int(bool(draft)),
        candidate_call=call,
        draft=draft,
        complete=complete,
        hard=issues or [],
        available_tools=sorted(t.visible),
        versions={k: v.version for k, v in work.items().items()},
        source_digest=_sources(state, t, work, t.reviews),
        material_digest=_material(work),
    )
    r.target = r.identify(state, t)
    t.reviews.append(r)


def intervene(state, t, work):
    """Never reset stalls. A further empty batch still hits the original hard stop."""
    if (
        work.task.review
        and work.stalls == state.limits["max_stalls"] - 1
        and work.stalls
        and not any(r.level == "stalled" for r in t.reviews)
    ):
        _open(state, t, work)


def submit(state, t, work, call, action, now):
    draft = Draft.model_validate(decode(action.answer))
    complete = action.action == "finish"
    try:
        issues = checks(state, t, work, draft, complete)
    except ValueError:
        t.finish("failed", "invalid_coverage", now)
        return
    _open(state, t, work, draft=draft, call=call.call_id, complete=complete, issues=issues)
    call.result_refs = draft.refs()
    if t.reviews[-1].unchanged(t.reviews[:-1]):
        t.reviews[-1].disposition = "UNCHANGED"
        t.finish("no_progress", "review_unchanged", now)


def decide(state, t, work, call, action, now):
    r = pending(t)
    if not r or call.review_target != r.target:
        raise InvalidCheckpoint("wrong review receipt")
    ensure_current(state, t, work, r)
    decision = Verdict.model_validate(decode(action.answer))
    try:
        _require_links(
            work.task.review,
            r.visible_draft(t.reviews[:-1]),
            decision.issues,
            work.items().keys(),
        )
    except ValueError:
        t.finish("failed", "invalid_issue", now)
        return
    r.critic_call = call.call_id
    r.decision = decision
    r.disposition = r.decide(t.reviews[:-1], t.plan)
    if r.disposition == "PASS":
        t.answer = candidate_action(r.draft, complete=r.complete)["answer"]
        t.refs, t.result_call = r.draft.refs(), r.candidate_call
        t.finish(
            "completed" if r.complete else "insufficient_information", "review_passed", now
        )
    elif r.disposition not in ("NEED_REVISION", "NEED_MORE_EVIDENCE"):
        t.finish(
            "no_progress" if r.level == "stalled" else "failed",
            "review_" + r.disposition.lower(),
            now,
        )


def validate_result(state, t, work):
    r = t.reviews[-1]
    ensure_current(state, t, work, r)
    if not work.sent.issuperset(t.refs) or checks(state, t, work, r.draft, r.complete):
        raise PermissionError("invalidated candidate")


def projection(state, t, work):
    """One independent question for the critic. Never replay the executor transcript."""
    policy = work.task.review
    current = pending(t)
    past = t.reviews[:-1] if current else t.reviews
    if current:
        ensure_current(state, t, work, current)
    last = next((r for r in reversed(t.reviews) if r.draft), None)
    # A stall is an additional hint, not a replacement for the original defect.
    active = past[-2:] if past and past[-1].level == "stalled" else past[-1:]
    if current and current.draft:
        # Prior claim numbers cannot be interpreted against the new draft.
        active = []
    return review_fields(
        work,
        state.limits["max_stalls"],
        steps(state, t),
        inputs=outputs.inputs(state, t)
        if work.task.receives and policy.level == "step"
        else (),
        background=memory_only(state, t, work),
        current=current,
        last=last,
        active=active,
        past=past,
    )


def review_fields(
    work,
    hard_stop,
    upstream,
    *,
    inputs=(),
    background=(),
    current=None,
    last=None,
    active=(),
    past=(),
):
    """The same required keys also occupy space before any evidence is known."""
    policy = work.task.review
    return dict(
        level=current.level if current else policy.level,
        objective=policy.objective,
        criteria=list(policy.criteria),
        required_tools=list(policy.required_tools),
        required_support=None if policy.support is None else list(policy.support),
        steps=upstream,
        **({"inputs": inputs} if work.task.receives and policy.level == "step" else {}),
        candidate=last.draft.model_dump() if last and last.draft else None,
        complete=last.complete if last and last.draft else None,
        version=last.version if last else 0,
        feedback=[i.model_dump() for row in active for i in row.feedback()],
        feedback_source=[
            dict(
                version=row.version,
                level=row.level,
                target=row.target,
                count=len(row.feedback()),
            )
            for row in active
        ],
        instruction=active[-1].disposition if active else "",
        revisions=sum(x.draft is not None for x in past),
        memory_only=sorted(background),
        observed_detail=sorted(work.detail_seen),
        prior_reads=work.prior_reads if work.stalls else [],
        stalls=work.stalls,
        stall_reason=work.stall_reason,
        hard_stop=hard_stop,
    )


def proposal(state):
    if state.status != "completed" or state.frozen or state.unsettled:
        return None
    for t in state.tasks:
        if not t.reviews or t.status != "completed" or t.reviews[-1].disposition != "PASS":
            return None
    for t in state.tasks:
        r = t.reviews[-1]
        if r.level == "global" and t.plan["depends_on"]:
            return dict(
                run_id=state.run_id,
                task_id=t.task_id,
                target=r.target,
                version=r.version,
                draft=r.draft.model_dump(),
                uncertainty_only=all(c.kind == "uncertainty" for c in r.draft.claims),
                refs=t.refs.copy(),
                versions={ref: r.versions[ref] for ref in t.refs},
            )
    return None
