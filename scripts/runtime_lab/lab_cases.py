"""Each scenario asserts an observable business invariant, not a count of log lines."""

import asyncio
import os
import signal
import threading

from lab_worker import TTL

BOUNDARIES = {
    "F01": "run.created",
    "F02": "model.prepared",
    "F04": "http.received",
    "F05": "model.received",
    "F06": "tool.received",
    "F09": "commit.unknown",
    "F12": "tool.received",
    "F13": "run.created",
    "F14": "tool.received",
    "F15": "model.received",
}


async def resume(x, **kwargs):
    report = await x.run(**kwargs)
    assert report["discovered"]
    return report


async def checkpoint(x):
    case = x.data["case"]
    control = x.data["variant"] == "rollback"
    before = await x.crash(BOUNDARIES[case], new=True)
    if case == "F02":
        assert before["calls"][0]["stage"] == "prepared"
        assert before["budget"]["held_tokens"] == 10000
        assert not x.executions(x.run_id)
    if case == "F04":
        assert before["calls"][0]["stage"] == "sent"
        assert len(x.executions(x.run_id)) == 1
    if case == "F09":
        assert x.data["hosts"][0]["surfaced"] == "StoreError"
        assert before["checkpoint"] == ("model.sent" if control else "model.received")
        assert before["calls"][0]["metered"] is not control
    if case == "F15":
        await x.crash("tool.received")
    if x.interactive:
        await asyncio.to_thread(input, "回车后启动新进程，从 MySQL 恢复。")
    if case == "F12":
        await resume(x, sheet="v2")
        await x.verify("failed", 1, 1)
        return
    report = await resume(x)
    if case == "F13":
        assert report["contenders"] == 2
        final = await x.verify("partial", 1, 0)
        assert {t["status"] for t in final["tasks"]} == {"completed", "budget_exhausted"}
        return
    if case == "F14":
        assert report["diagnostics"]["export_errors"] > 0
    final = await x.verify()
    if case == "F02":
        first = final["calls"][0]
        assert first["stage"] == "released"
        assert first["operation"] == final["calls"][1]["operation"]
    if case == "F04" or control:
        assert any(e["event"] == "lookup" and e["found"] for e in x.journal.events)
    elif case in {"F05", "F06", "F09", "F15"}:
        assert not any(e["event"] == "lookup" for e in x.journal.events)


async def approval(x):
    variant = x.data["variant"]
    if variant == "expired":
        waiting = await x.crash("human.requested", new=True, expiry=True)
        await asyncio.sleep(TTL + 0.05)
        reply = await resume(x, expired_id=waiting["humans"][0]["request_id"])
        assert reply["expired_rejected"]
        print("过期待办已拒绝。")
        await x.verify("budget_exhausted", 1, 0)
        return
    waiting = await x.crash("A.waiting_B.completed", new=True, another=True)
    [q] = waiting["humans"]
    assert q["status"] == "pending"
    other = x.data["hosts"][0]["other"]
    assert other["status"] == "completed" and len(x.executions(other["run_id"])) == 1
    print("最大活跃运行数 1。A 仍在等待，B 已在同一 Runtime 完成。")
    if variant == "issued":
        issued = await x.crash("tool.http.received", answer=True)
        assert issued["humans"][0]["status"] == "consumed"
        assert issued["calls"][-1]["stage"] == "sent"
        assert issued["humans"][0]["call_id"] == issued["calls"][-1]["call_id"]
        assert len(x.executions(x.run_id)) == 2
        report = await resume(x)
        assert any(
            e["event"] == "lookup" and e["found"] and e["ticket"]["kind"] == "tool"
            for e in x.journal.events
        )
    elif x.data["case"] == "F08":
        answered = await x.crash("human.responded", answer=True)
        assert answered["humans"][0]["status"] == "answered"
        assert not answered["budget"]["tools"]
        report = await resume(x)
    else:
        report = await resume(x, answer=True)
        assert report["duplicate_rejected"]
        print("第二次批准已拒绝。")
    final = (
        await x.verify()
        if x.data["approved"]
        else await x.verify("insufficient_information", 2, 0)
    )
    [consumed] = final["humans"]
    assert consumed["request_id"] == q["request_id"] and consumed["status"] == "consumed"
    assert final["budget"]["questions"] == 1


async def pending_http(x):
    if x.data["variant"] == "intent":
        # The lab knows we have not issued the HTTP request. Recovery has only
        # a committed intent and cannot distinguish this gap from a lost reply.
        sent = await x.crash("model.sent", new=True)
        cutoff = sent["calls"][0]["review_us"]
        now = x.data["samples"][-1]["row"]["observed_us"]
        await asyncio.sleep(max(0, (cutoff - now) / 1e6) + 0.05)
        await resume(x)
        final = await x.sample("超过核对期限")
        assert final["status"] == "manual_review" and final["unsettled"]
        assert final["calls"][0]["reconciliation"] == "manual"
        assert final["deadline_us"] == sent["deadline_us"]
        assert not final["active"] and not x.executions(x.run_id)
        assert final["budget"] == sent["budget"]
        assert final["budget"]["held_tokens"] == 10000
        assert final["budget"]["held_micros"] == 22000
        assert x.run_id in await x.rt.list_unsettled_runs()
        assert x.run_id not in await x.rt.list_recoverable_runs()
        return
    # Real HTTP request reached the server and was charged. Not even the
    # response headers may be sent until the parent explicitly releases them.
    x.journal.hold = True
    x.journal.visible = False
    async with x.child(new=True) as child:
        assert await asyncio.to_thread(x.journal.executed.wait, 20)
        sent = await x.kill(child)
    x.journal.release.set()
    await x.expire_lease()
    await resume(x)
    held = await x.sample("暂时查不到回执")
    assert held["status"] == "waiting_receipt"
    assert held["unsettled"] and held["calls"][0]["stage"] == "unknown"
    assert held["budget"]["held_micros"] == sent["budget"]["held_micros"] == 22000
    assert len(x.executions(x.run_id)) == 1
    print("结果未知，重发可能重复扣费。保留原预占，按原调用号核对。")
    if x.interactive:
        await asyncio.to_thread(input, "回车后让本地替身提供迟到回执并核销。")
    x.journal.visible = True
    x.journal.pair = threading.Barrier(2)
    call = held["calls"][0]["call_id"]
    replies = await asyncio.gather(x.run(meter=call), x.run(meter=call))
    x.journal.pair = None
    assert sorted(r["metered"] for r in replies) == [False, True]
    paid = await x.sample("两个进程同时核销后")
    assert paid["budget"]["cost_micros"] == 280 and not paid["budget"]["held_tokens"]
    assert len(x.executions(x.run_id)) == 1
    await resume(x)
    await x.verify()


async def ownership(x):
    if x.data["variant"] == "race":
        await x.crash("run.created", new=True)
        x.journal.hold = True
        async with x.child(meet=True) as a, x.child(meet=True) as b:
            for ready in await asyncio.gather(a.message(), b.message()):
                assert ready["ready"]
            await asyncio.gather(a.send(), b.send())
            # Hold the first dispatch open until the other process has lost.
            async with asyncio.TaskGroup() as group:
                jobs = [group.create_task(host.finish()) for host in (a, b)]
                done, pending = await asyncio.wait(
                    jobs, timeout=20, return_when=asyncio.FIRST_COMPLETED
                )
                assert len(done) == len(pending) == 1 and done.pop().result()["busy"]
                assert await asyncio.to_thread(x.journal.executed.wait, 10)
                held = await x.sample("两进程同时申请，一个 Busy")
                assert held["epoch"] == 1 and len(x.executions(x.run_id)) == 1
                x.journal.release.set()
            assert pending.pop().result()["status"] == "completed"
        assert (await x.verify())["epoch"] == 1
        return
    if x.data["variant"] == "takeover":
        # Freeze the process itself, including its heartbeats. The HTTP result
        # is in worker memory and has not reached the runtime yet.
        async with x.child(new=True, stop="http.received") as old:
            assert (await old.message())["stopped"] == "http.received"
            old.process.send_signal(signal.SIGSTOP)
            async with asyncio.timeout(5):
                while True:
                    pid, status = await asyncio.to_thread(
                        os.waitpid, old.process.pid, os.WUNTRACED | os.WNOHANG
                    )
                    if pid:
                        assert os.WIFSTOPPED(status) and os.WSTOPSIG(status) == signal.SIGSTOP
                        break
                    await asyncio.sleep(0.01)
            old.record["signals"] = ["SIGSTOP"]
            before = await x.sample("旧进程挂起")
            await x.expire_lease()
            await resume(x)
            newer = await x.sample("新进程完成")
            assert newer["epoch"] > before["epoch"] and newer["status"] == "completed"
            old.process.send_signal(signal.SIGCONT)
            old.record["signals"].append("SIGCONT")
            await old.send()
            stale = await old.finish()
            assert stale.get("busy") or stale["status"] == "completed"
        assert await x.verify() == newer
        return
    x.journal.hold = True
    async with x.child(new=True) as owner:
        assert await asyncio.to_thread(x.journal.executed.wait, 20)
        before = await x.sample("执行者 A 在等待 HTTP")
        assert (await resume(x))["busy"]
        x.journal.release.set()
        assert (await owner.finish())["status"] == "completed"
    after = await x.verify()
    assert before["epoch"] == after["epoch"]


async def cancel(x):
    race = x.data["variant"] == "race"
    boundary = "task.completed" if race else "http.received"
    async with x.child(new=True, stop=boundary) as old:
        assert (await old.message())["stopped"] == boundary
        before = await x.sample("取消前")
        if race:
            _, won = await asyncio.gather(old.send(), x.rt.cancel(x.run_id))
            x.data["cancel_won"] = won
        else:
            assert await x.rt.cancel(x.run_id)
            await x.sample("取消已提交")
            await old.send()
        await old.finish()
    if race:
        await x.verify("cancelled" if won else "completed")
        return
    await x.sample("旧执行器返回后")
    await x.run(meter=before["calls"][0]["call_id"])
    await x.verify("cancelled", 1, 0)
    assert x.run_id not in await x.rt.list_recoverable_runs()


CASES = {case: checkpoint for case in BOUNDARIES}
CASES.update(F03=pending_http, F07=approval, F08=approval, F10=ownership, F11=cancel)
EXTRAS = {
    "F03": ("intent",),
    "F07": ("decline", "expired"),
    "F08": ("issued",),
    "F09": ("rollback",),
    "F10": ("takeover", "race"),
    "F11": ("race",),
}
