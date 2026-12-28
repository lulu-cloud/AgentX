"""Render only a freshly revalidated history. Historical versions use their own prefix."""

from agentx.evidence.materials import Rejected
from agentx.evidence.records import History
from agentx.research.context import Context, events
from agentx.research.model import Snapshot

_STATUS = dict(
    pending="待验证",
    supported="获得支持",
    challenged="受到挑战",
    revised="已修订",
    closed="已关闭",
)
_ACTION = dict(
    initial="初次判断", maintain="保持原判", change="调整观点", insufficient="信息不足"
)
_DIRECTION = dict(support="支持", oppose="反对", unknown="未知", neutral="中性")


def report(history: History, states: tuple[Snapshot, ...], mode: str, duplicate=False) -> dict:
    if (
        not states
        or len(states) != len(history.batches)
        or (mode == "diff" and len(states) < 2)
    ):
        raise Rejected("version unavailable")
    requests = [b.receipt.request for b in history.batches]
    windows = [
        {"retrospective_only": True, **r.reconstruction.model_dump(mode="json")}
        if r.reconstruction
        else None
        for r in requests
    ]
    if mode == "history":
        return dict(
            history=[s.model_dump(mode="json") for s in states],
            reconstructions=windows,
            events=[events(r) for r in requests],
        )
    current = states[-1]
    prior = states[-2] if len(states) > 1 else None
    ctx = Context(current.dossier, history, prior)
    used = {*current.basis}
    for h in current.hypotheses:
        used.update(h.basis)
    for answer in current.resolved:
        used.update(answer.basis)
    rows = []
    for alias, a in ctx.assessments.items():
        (ref,) = ctx.resolve((alias,))
        rows.append(
            dict(
                alias=alias,
                cited=ref in used,
                fresh=alias in ctx.fresh,
                **a.model_dump(mode="json"),
            )
        )
    return dict(
        duplicate=duplicate,
        state=current.model_dump(mode="json"),
        digest=current.digest,
        previous=prior.model_dump(mode="json") if prior and mode == "diff" else None,
        reconstruction=windows[-1],
        previous_reconstruction=windows[-2] if prior and mode == "diff" else None,
        events=events(ctx.review),
        assessments=rows,
        sources={
            key: e.source.model_dump(
                mode="json",
                include={
                    "ref",
                    "subject",
                    "period",
                    "document",
                    "snapshot",
                    "page",
                    "paragraph",
                    "locator",
                    "section",
                    "quality",
                    "effective_on",
                    "disclosed_on",
                },
            )
            | {"quote": e.source.excerpt}
            for key, e in history.entries.items()
            if any(a.judgment.evidence == key for a in ctx.assessments.values())
        },
    )


def _time(state: dict, window: dict | None) -> str:
    label = f"事后重建 · 问题截止 {window['cutoff']} · " if window else ""
    return f"{label}材料可见时点 {state['as_of']}"


def _event_lines(records: list[dict]) -> list[str]:
    return [
        f"证据事件　{e['target']} · {e['action']}"
        + (f" · 关联 {e['related']}" if e["related"] else "")
        for e in records
    ]


def chinese(data: dict) -> str:
    if "history" in data:
        lines = []
        for state, window, changes in zip(
            data["history"], data["reconstructions"], data["events"], strict=True
        ):
            lines += [
                f"v{state['version']} · 运行 {state['run']} · 归档 {state['updated_at']} · "
                f"{_ACTION[state['decision']]}　{state['view']}",
                _time(state, window),
                *_event_lines(changes),
            ]
        return "\n".join(lines)
    state, prior = data["state"], data["previous"]
    case = state["dossier"]
    lines = [
        f"{'、'.join(case['subjects'])} · 研究档案 v{state['version']}",
        f"{case['topic']}　研究 {case['research']} · 运行 {state['run']}",
    ]
    lines.append(_time(state, data["reconstruction"]))
    lines.extend(_event_lines(data["events"]))
    if data["duplicate"]:
        lines.append("重复请求 · 复用原回执，未再次调用模型或写入版本")
    if prior:
        lines.append(f"上次观点 v{prior['version']}　{prior['view']}")
        lines.append(_time(prior, data["previous_reconstruction"]))
    lines += [
        f"当前观点 · {_ACTION[state['decision']]}　{state['view']}",
        f"判断理由　{state['reason']}",
        f"本次新增信息　{state['new_information']}",
        f"新增证据 {len(state['added'])} 条，复评旧证据 {len(state['reassessed'])} 条",
        "研究假设",
    ]
    old = {h["hypothesis"]["id"]: h for h in prior["hypotheses"]} if prior else {}
    for item in state["hypotheses"]:
        h = item["hypothesis"]
        hid = h["id"]
        before = _STATUS[old[hid]["status"]] + " → " if hid in old else ""
        note = f"（修订自 {item['replaces']}）" if item["replaces"] else ""
        lines.append(f"  {hid} {note}{h['statement']}　{before}{_STATUS[item['status']]}")
        lines.append("    " + item["reason"])
    for direction, title in (
        ("support", "支持证据"),
        ("oppose", "反面证据"),
        ("other", "其他引用或复评"),
    ):
        lines.append(title + "（★ 本次引用）")
        count = 0
        for row in data["assessments"]:
            j = row["judgment"]
            if direction == "other":
                if j["direction"] in ("support", "oppose") or (
                    not row["cited"] and not (row["fresh"] and row["version"] > 1)
                ):
                    continue
            elif j["direction"] != direction:
                continue
            count += 1
            source = data["sources"][j["evidence"]]
            lines.append(
                f"  {'★' if row['cited'] else ' '} {j['hypothesis']} · "
                f"{_DIRECTION[j['direction']]} v{row['version']} · {j['evidence']} "
                f"· {source['period']} · {source['locator']}　{j['rationale']}"
            )
        if not count:
            lines.append("  无")
    lines.append("本次提案移出待查清单的问题（需人工核对是否答全）")
    lines.extend(
        f"  {r['question']['id']} {r['question']['text']}　{r['explanation']}"
        for r in state["resolved"]
    )
    if not state["resolved"]:
        lines.append("  暂无")
    lines.append("未解决问题")
    lines.extend(f"  {q['id']} {q['text']}" for q in state["questions"])
    if not state["questions"]:
        lines.append("  暂无")
    lines.append("下次复查　" + "　".join(state["conditions"]))
    return "\n".join(lines)
