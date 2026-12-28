"""Offline regression and teaching example. No credentials, file discovery or live models."""

import asyncio
from contextlib import asynccontextmanager
from io import StringIO

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from agentx.llm import FakeModel
from agentx.memory import Access, Command, Content, Memory, Query, Scope, Slot
from agentx.memory_schema_v1 import metadata
from agentx.memory_sources import Note, Sources
from agentx.memory_sql import SQLStore
from agentx.observability import Observability

CASE = Scope(user="demo", app="library", space="lab", grant="training", simulation=True)
OWNER = Access(scope=CASE, actor="trainer", role="owner", model=True, automate=True)
SLOT = Slot(kind="experience", topic="检索", scene="文档复核")
NOTES = (
    Note(key="guide", version=1, share=True, text="维修手册索引未列接口，附录列出了接口。"),
    Note(key="index", version=1, share=True, text="一份封闭清单规定正文只列清单内的接口。"),
)
LESSON = Content(
    text="索引未命中时补看附录。",
    background="维修手册索引漏列接口。",
    applies="文档可能分散记载时",
    limits="只核对获准阅读的部分。",
    support="另一章节记载了同一接口。",
    counterexamples=None,
)
REVISION = LESSON.model_copy(
    update={
        "text": "先核实目录覆盖范围。范围不明时再查附录。",
        "counterexamples": "封闭清单有明确收录规则。",
    }
)


def scripted(request):
    if request.name == "memory_extract":
        return dict(
            kind="experience",
            content=LESSON.data(),
            reason="可在别的文档上复用检索方法。",
            risk="未确认目录是否穷尽。",
        )
    if request.name == "memory_consolidate":
        return dict(
            relation="contradiction",
            content=REVISION.data(),
            reason="封闭清单构成反例。",
            risk="不能一概扩大检索。",
        )
    if request.name == "memory_forget":
        return dict(choice="archive", reason="练习集已封存，移出日常检索。")
    raise AssertionError("unexpected model operation")


@asynccontextmanager
async def disposable(url="sqlite+aiosqlite:///:memory:"):
    engine = create_async_engine(url, hide_parameters=True)
    try:
        async with engine.begin() as tx:
            await tx.run_sync(metadata.create_all)
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def demo():
    async with disposable() as sessions, Observability(stream=StringIO()) as obs:
        sources = Sources(CASE, notes=NOTES)
        memory = Memory(SQLStore(sessions), sources, obs, OWNER)
        provider = FakeModel(scripted)
        first, counter = [await sources.pin("note", n.key, 1) for n in NOTES]
        query = Query(scene="文档复核", subject="另一套手册", topics=("检索",))
        lines = ["合成资料 · Fake Model 预设回答 · 模拟审核 · 临时 SQLite"]

        async def show(expected, action, reason, *, model=False, **kwargs):
            command = Command(
                key=f"d{expected}",
                slot=SLOT,
                expected=expected,
                action=action,
                reason=reason,
                **kwargs,
            )
            result = await memory.write(command, provider if model else None)
            event = result.event
            recall = await memory.recall(query)
            text = recall.hits[0].content.text if recall.hits else "无"
            lines.append(f"v{event.version} {reason} · {event.status} · 默认召回 {text}")
            return command

        item = await show(0, "extract", "从维修手册提炼", refs=(first,), model=True)
        await show(1, "approve", "模拟批准")
        replay = await memory.write(item, provider)
        lines.append(f"重投原请求 · 复用 v{replay.event.version} · 无新调用")
        await show(2, "use", "在另一套手册上使用")
        await show(3, "consolidate", "发现封闭清单反例", refs=(counter,), model=True)
        await show(4, "approve", "模拟审核后收窄范围", content=REVISION)
        await show(5, "forget", "评估是否归档", model=True)
        events = await memory.history(SLOT)
        lines.append(f"复盘可读 {len(events)} 版，最后理由为「{events[-1].advice.reason}」")
        sources.revoked.add("guide")
        try:
            await memory.history(SLOT)
        except PermissionError:
            lines.append("撤回原始手册权限后，历史正文也不可读。")
        return "\n".join(lines)


if __name__ == "__main__":
    print(asyncio.run(demo()))
