"""Versioned JSON projection for one attempt. No adapters, prompts or live run objects."""

from dataclasses import asdict, dataclass, field, replace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from agentx.llm import fingerprint
from agentx.runtime.context import WorkingMemory
from agentx.runtime.contracts import Item, Task, Tool, Verify, _text
from agentx.runtime.store import InvalidCheckpoint


class _Object(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", hide_input_in_errors=True, allow_inf_nan=False
    )


class _Link(_Object):
    ref: str
    detail: bool


class _Entry(_Object):
    name: str
    status: Literal[
        "ok",
        "not_available",
        "denied",
        "single_required",
        "invalid_arguments",
        "duplicate",
        "approval_declined",
        "stale_or_denied",
        "failed",
        "invalid_result",
        "retryable",
        "timeout",
    ]
    refs: list[str]


class _Feedback(_Entry):
    call_id: int = Field(gt=0, lt=1 << 63)
    arguments: dict[str, JsonValue] | None


class _Exchange(_Object):
    question: str
    answer: str


class _State(_Object):
    version: Literal["work.v1"]
    binding: str
    input_results: dict[str, str] = Field(default_factory=dict, exclude_if=lambda x: not x)
    additions: list[dict[str, str]]
    expanded: dict[str, str]
    records: list[_Link]
    passive: list[_Link]
    grants: dict[str, str]
    fresh: list[str]
    sent: list[str]
    seen: list[str]
    obtained: list[str]
    detail_seen: list[str]
    previous: list[_Entry]
    feedback: list[_Feedback]
    prior_reads: list[_Feedback] = Field(default_factory=list, exclude_if=lambda x: not x)
    human: list[_Exchange]
    actions: list[list[str]]
    stalls: int = Field(ge=0)
    empty_streak: int = Field(ge=0)
    invalid_streak: int = Field(ge=0)
    stall_reason: Literal[
        "",
        "empty",
        "consecutive_empty",
        "invalid_arguments",
        "same_invalid_arguments",
        "same_source",
        "repeated_detail",
        "no_reliable_change",
    ]


@dataclass(frozen=True, slots=True)
class BoundInputs:
    """Run-local verifier. Persist only the result IDs, never the source bodies."""

    results: dict[str, str]
    details: dict[str, str] = field(repr=False)
    verify: Verify = field(repr=False)
    over_capacity: bool = False

    async def __call__(self, rows: tuple[Item, ...]) -> bool:
        # Summary and version are checked by _combine. A later authorized read
        # of an omitted detail must still match the original if one existed.
        if any(
            item.detail
            and item.ref in self.details
            and fingerprint(item.detail) != self.details[item.ref]
            for item in rows
        ):
            return False
        return await self.verify(rows)


def definition(task: Task) -> dict:
    """The same task identity binds the run plan and its local working memory."""
    return dict(
        key=task.key,
        goal=task.goal,
        scope=task.scope,
        tools=list(task.tools),
        permissions=list(task.permissions),
        depends_on=list(task.depends_on),
        **({"receives": list(task.receives)} if task.receives else {}),
        require_refs=task.require_refs,
        initial=[asdict(i) for i in task.initial],
        verify=task.verify is not None,
        recall=task.recall is not None,
        **({"review": task.review.definition()} if task.review else {}),
    )


def _links(index: dict[str, Item]) -> list[dict]:
    # Dict key order can be lost in canonical JSON. Keep read order for trimming.
    return [dict(ref=item.ref, detail=bool(item.detail)) for item in index.values()]


def dump_work(work: WorkingMemory) -> dict:
    """Initial items stay in the plan. Active and passive hits share a single row."""
    inputs = {}
    if work.task.receives:
        if not isinstance(work.task.verify, BoundInputs):
            raise InvalidCheckpoint("missing verified input bindings")
        inputs = work.task.verify.results
    initial = {item.ref: item for item in work.task.initial}
    items = work.items()
    additions = [asdict(row) for ref, row in items.items() if ref not in initial]
    expanded = {
        ref: items[ref].detail
        for ref, row in initial.items()
        if not row.detail and items[ref].detail
    }
    return _State(
        version="work.v1",
        binding=fingerprint(definition(work.task)),
        input_results=inputs,
        additions=additions,
        expanded=expanded,
        records=_links(work.records),
        passive=_links(work.passive),
        grants={name: revision for name, (_, revision) in work.grants.items()},
        fresh=sorted(work.fresh),
        sent=sorted(work.sent),
        seen=sorted(work.seen),
        obtained=sorted(work.obtained),
        detail_seen=sorted(work.detail_seen),
        previous=work.completed[: len(work.completed) - len(work.feedback)],
        feedback=work.feedback,
        prior_reads=work.prior_reads,
        human=work.human,
        actions=[list(batch) for batch in work.actions],
        stalls=work.stalls,
        empty_streak=work.empty_streak,
        invalid_streak=work.invalid_streak,
        stall_reason=work.stall_reason,
    ).model_dump(mode="json")


def _index(links: list[_Link], items: dict[str, Item]) -> dict[str, Item]:
    # A passive hit can have more or less detail than a read with the same ref.
    # Do not silently grant that detail to the other path after a restart.
    return {
        link.ref: items[link.ref] if link.detail else replace(items[link.ref], detail="")
        for link in links
    }


def _restore(task: Task, tools: dict[str, Tool], data: _State) -> WorkingMemory:
    if data.binding != fingerprint(definition(task)):
        raise InvalidCheckpoint
    work = WorkingMemory(task)
    items = work.records.copy()
    for ref, detail in data.expanded.items():
        items[ref] = replace(items[ref], detail=detail)
    for value in data.additions:
        item = Item(**value)
        items[item.ref] = item
    work.records = _index(data.records, items)
    work.passive = _index(data.passive, items)
    for name, revision in data.grants.items():
        _text(revision, 4096)
        if name not in task.tools or tools[name].name != name:
            raise InvalidCheckpoint
        work.grants[name] = (tools[name], revision)
    work.fresh = set(data.fresh)
    work.sent = set(data.sent)
    work.seen = set(data.seen)
    work.obtained = set(data.obtained)
    work.detail_seen = set(data.detail_seen)
    work.completed = [row.model_dump() for row in data.previous]
    work.feedback = [row.model_dump() for row in data.feedback]
    work.prior_reads = [row.model_dump() for row in data.prior_reads]
    work.completed.extend(
        row.model_dump(exclude={"call_id", "arguments"}) for row in data.feedback
    )
    work.human = [row.model_dump() for row in data.human]
    work.actions = [tuple(batch) for batch in data.actions]
    work.stalls = data.stalls
    work.stall_reason = data.stall_reason

    _validate(work, data, items)
    return work


def _validate(work: WorkingMemory, data: _State, items: dict[str, Item]):
    # Each durable active item must have been admitted by the plan or a tool receipt.
    active = {item.ref for item in work.task.initial}
    active.update(ref for row in work.completed for ref in row["refs"])
    if (
        work.records.keys() != active
        or any(i.detail and work.records[i.ref] != i for i in work.task.initial)
        or (work.task.recall is None and (work.passive or work.seen != active))
        or not items.keys() <= work.seen
        or not (work.fresh | work.sent) <= work.seen
        or not work.detail_seen <= work.obtained <= work.seen
        or any(row.detail and row.ref not in work.obtained for row in items.values())
    ):
        raise InvalidCheckpoint
    if (
        work.stalls > len(work.actions)
        or bool(work.stalls) != bool(work.stall_reason)
        or not all(1 <= len(group) <= 8 and all(group) for group in work.actions)
        or sum(map(len, work.actions)) != len(work.completed)
        or len(work.feedback) != (len(work.actions[-1]) if work.actions else 0)
        or len({row.call_id for row in data.feedback}) != len(data.feedback)
        or (work.feedback and not work.stalls and not any(row.refs for row in data.feedback))
        or data.empty_streak != work.empty_streak
        or data.invalid_streak != work.invalid_streak
    ):
        raise InvalidCheckpoint
    if work.task.review and len(work.actions) > 1:
        prior = data.previous[-len(work.actions[-2]) :]
        if [r.model_dump(exclude={"call_id", "arguments"}) for r in data.prior_reads] != [
            r.model_dump() for r in prior if r.status == "ok"
        ]:
            raise InvalidCheckpoint
    elif work.prior_reads:
        raise InvalidCheckpoint
    for row in (*data.previous, *data.feedback, *data.prior_reads):
        if row.name and row.name not in work.task.tools:
            raise InvalidCheckpoint
        if (not row.name) != (row.status == "not_available"):
            raise InvalidCheckpoint
        if len(set(row.refs)) != len(row.refs):
            raise InvalidCheckpoint
        if isinstance(row, _Feedback) and (row.arguments is not None) != (row.status == "ok"):
            raise InvalidCheckpoint
        if row.status == "ok":
            if row.name not in work.grants or not set(row.refs) <= work.records.keys():
                raise InvalidCheckpoint
        elif row.refs:
            raise InvalidCheckpoint
    for pair in data.human:
        _text(pair.question, 4096)
        _text(pair.answer, 4096)


def load_work(task: Task, tools: dict[str, Tool], state: dict) -> WorkingMemory:
    """Bind trusted tools but never run them. The caller must reverify before use."""
    try:
        work = _restore(task, tools, _State.model_validate(state))
        # Also reject duplicated references, lost details and noncanonical indexes.
        if dump_work(work) == state:
            return work
    except Exception:
        pass
    raise InvalidCheckpoint("invalid working memory")
