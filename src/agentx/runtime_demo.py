"""Offline human handoff with a scripted decision maker and a read-only handbook."""

import argparse
import asyncio
import os
import sys
from typing import Literal

from pydantic import BaseModel, ConfigDict

from agentx.llm import FakeModel, Request, decode, encode
from agentx.runtime import Item, Policy, Runtime, Task, Tool


class Shift(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    shift: Literal["白班", "收尾班"]


def scripted(request: Request) -> dict:
    """A fixture, including an explicit branch for refused/stale proposals."""
    ctx = decode(request.data)
    action = dict(
        action="insufficient", calls=[], answer="", refs=[], question="", options=[], reason=""
    )
    if not ctx["human"]:
        return dict(
            action,
            action="ask_human",
            question="本次要核对哪个班次？",
            options=["白班", "收尾班"],
            reason="合成手册按班次列出返程政策。",
        )
    if not ctx["feedback"]:
        shift = ctx["human"][-1]["answer"]
        if shift not in ("白班", "收尾班"):
            return dict(action, answer="这个班次不在合成手册的范围内。")
        call = dict(name="read_rule", arguments=encode({"shift": shift}))
        return dict(action, action="tools", calls=[call])
    receipt = ctx["feedback"][0]
    if receipt["status"] != "ok":
        return dict(action, answer="没有取得有效原文，尚不能判断。")
    (item,) = ctx["items"]
    return dict(action, action="finish", refs=[item["ref"]], answer=item["summary"])


async def _line() -> str:
    """Terminal or pipe. Remove the reader on cancellation, including a human timeout."""
    fd = sys.stdin.fileno()
    loop = asyncio.get_running_loop()
    done = loop.create_future()
    data = bytearray()

    def ready():
        if done.done():
            return
        char = os.read(fd, 1)
        if char in (b"", b"\n") or len(data) >= 128:
            done.set_result(
                data.decode("utf-8", errors="replace").strip() if char == b"\n" else ""
            )
        else:
            data.extend(char)

    loop.add_reader(fd, ready)
    try:
        return await done
    finally:
        loop.remove_reader(fd)


async def demo(mode="approve"):
    revision = "rules-1"

    async def read_rule(args: Shift):
        return (
            Item(
                "manual.9" if args.shift == "收尾班" else "manual.2",
                "收尾班 22 时后签退，经领队确认，可凭当日出租车票报销返程费用。"
                if args.shift == "收尾班"
                else "白班条目只列工作餐。仅凭这条无法判断返程费用。",
                version=revision,
            ),
        )

    rule = Tool(
        "read_rule",
        "读取指定班次的合成手册条目",
        Shift,
        read_rule,
        policy=Policy.REQUIRE_APPROVAL,
        authorize=lambda: revision,
    )
    runtime = Runtime(FakeModel(scripted), (rule,))
    task = Task(
        "policy", "本次可以报销出租车费吗？", (rule.name,), require_refs=True, scope="training"
    )
    rid = runtime.submit((task,), operator="trainer")
    print("离线合成任务 · FakeModel · 无写入 · 输入留空取消")
    async for event in runtime.watch(rid):
        if event.kind != "human.requested":
            continue
        for q in runtime.pending(rid, operator="trainer"):
            print("等待人工", q.kind, q.question)
            if q.kind == "clarification":
                print(q.reason, " / ".join(q.options), flush=True)
                reply = {"answer": "收尾班"}
            else:
                print(
                    "仅此一次",
                    q.scope,
                    q.tool,
                    q.arguments,
                    q.version,
                    q.grant,
                    "批准请输入 y",
                    flush=True,
                )
                reply = {"approved": mode != "decline"}
                if mode == "change":
                    revision = "rules-2"
                    print("模拟等待期间手册换版，旧审批不再适用。")
            if mode == "interactive":
                line = asyncio.create_task(_line())
                finished = asyncio.create_task(runtime.wait(rid))
                try:
                    await asyncio.wait((line, finished), return_when=asyncio.FIRST_COMPLETED)
                    if finished.done() or not runtime.pending(rid, operator="trainer"):
                        continue
                    if not (text := line.result()):
                        runtime.cancel(rid)
                        continue
                    reply = (
                        {"approved": text == "y"} if q.kind == "approval" else {"answer": text}
                    )
                finally:
                    for future in (line, finished):
                        future.cancel()
                    await asyncio.gather(line, finished, return_exceptions=True)
            runtime.respond(rid, q.request_id, operator="trainer", **reply)
    result = await runtime.wait(rid)
    print(
        " → ".join(
            e.kind + ("(" + e.reason + ")" if e.reason else "")
            for e in result.events
            if e.kind.startswith(("human.", "tool."))
        )
    )
    print(
        result.status.value,
        "模型",
        result.budget.calls,
        "工具",
        result.budget.tools,
        "人工请求",
        result.budget.questions,
    )
    print(result.tasks[0].answer, *result.tasks[0].refs)
    runtime.forget(rid)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", choices=("approve", "decline", "change", "interactive"), default="approve"
    )
    asyncio.run(demo(p.parse_args().mode))
