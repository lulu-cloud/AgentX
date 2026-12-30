"""Two program proposals for a single Evidence batch. Synthetic, isolated MySQL only.

A and B are independent application jobs. The run in research_versions identifies
the shared Evidence review, not a chat session or either application's job.
"""

import argparse
import asyncio
import json
import os
from contextlib import nullcontext
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from time import monotonic_ns

import sqlalchemy as sa

from agentx._evidence_example import FIRST, HYPOTHESES, SECOND, TOPIC, example_reader, fake
from agentx.evidence.materials import Rejected
from agentx.evidence.records import Review
from agentx.evidence.schema_v1 import batches
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Conflict, Journal
from agentx.observability import Observability
from agentx.persistence import DatabaseSettings, open_database
from agentx.research.context import Context, Inputs
from agentx.research.model import Dossier, Position, Proposal, Snapshot
from agentx.research.reduce import apply
from agentx.research.schema_v1 import calls, versions
from agentx.research.service import Research

STUDY = 11501
BOTH = ("orders", "inventory", "margin", "revenue", "cash", "receivables")
MATERIAL = (
    (("orders", "inventory"), ()),
    (("cost",), ()),
    (("margin",), ("orders",)),
    (("management",), ("orders", "margin")),
    (("revenue", "cash", "receivables"), ("orders", "inventory", "margin")),
    ((), BOTH + ("management",)),  # Review again. No new underlying observations.
)
SEED = (
    "渠道补库伴随让利，需求持续性待查。",
    "采购成本尚未转嫁，盈利仍有压力。",
    "毛利率回升，促销影响是否持续仍待核实。",
    "扩产审慎，补库能否转为终端需求尚不确定。",
)
FOCUS = {
    "A": "财务角度。收入增长但回款走弱，需核查应收账龄。",
    "B": "行业角度。库存下降和补库支持需求改善，折价仍是反例。",
}


def _plan(reader, n):
    reviews = tuple(
        Review(
            research=STUDY,
            run=500 + i,
            as_of=FIRST if i < 3 else SECOND,
            topic=TOPIC,
            hypotheses=HYPOTHESES,
            incoming=incoming,
            recall=recall,
        )
        for i, (incoming, recall) in enumerate(MATERIAL[:n], 1)
    )
    return Inputs(
        Dossier(research=STUDY, topic=TOPIC, subjects=("青岚包装", "包装行业")),
        reviews,
        (reader,) * n,
    )


def _proposal(ctx, writer=None):
    """Use only the actual assessment aliases from the reader's own context."""
    if writer:
        reason = FOCUS[writer]
    elif ctx.version == 6:
        reason = "复核回款和库存后暂保留原判断，欠缺独立动销和账龄资料。"
    else:
        reason = SEED[ctx.version - 1]
    positions = tuple(
        Position(
            hypothesis=hid,
            status="pending",
            reason="缺少终端动销。" if hid == "H1" else "需跟踪回款及成本。",
            cites=tuple(
                k
                for k, a in ctx.assessments.items()
                if k in ctx.fresh and a.judgment.hypothesis == hid
            ),
            replacement=None,
        )
        for hid in ctx.active
    )
    return ctx.bind(
        Proposal(
            decision={1: "initial", 6: "maintain"}.get(ctx.version, "change"),
            view=None if ctx.version == 6 else reason,
            reason=reason,
            new_information=reason,
            cites=tuple(k for k in ctx.assessments if k in ctx.fresh),
            positions=positions,
            ideas=(),
            resolved=(),
            questions=("终端动销是否改善？",) if ctx.version == 1 else (),
            conditions=("核对渠道动销与期后回款。",),
        )
    )


async def _context(app, plan):
    evidence, states = await app.read(plan)
    assert len(states) + 1 == len(plan.reviews)
    return Context(plan.dossier, evidence, states[-1] if states else None)


async def _rows(sessions, table, *order):
    async with sessions.begin() as tx:
        result = await tx.execute(
            table.select().where(table.c.research == STUDY).order_by(*order)
        )
        return [dict(row) for row in result.mappings()]


async def _cancel(app, plan, log):
    """Cancel a separate control before reservation, when non-submission is provable."""
    ready = asyncio.Event()

    class Waiting(Research):
        async def _record(self, ctx, stages):
            ready.set()
            await asyncio.Event().wait()

    ctx = await _context(app, plan)
    before = await _rows(app.sessions, calls, calls.c.run, calls.c.stage)
    async with asyncio.TaskGroup() as group:
        job = group.create_task(
            Waiting(app.sessions, app.obs).update(plan, _proposal(ctx, "A"))
        )
        await ready.wait()
        job.cancel()
    assert job.cancelled()
    assert await _rows(app.sessions, calls, calls.c.run, calls.c.stage) == before
    log("control", "cancelled", "占位前取消，没有新增请求记录。")


async def _race(app, plan, log):
    barrier = asyncio.Barrier(2)
    workers = {}
    attempts = {}

    class Competitor(Research):
        async def _record(self, ctx, stages):
            # No checked-out connection while stopped at this gate. Both transactions
            # must observe that the same (research, review.run) is still unreserved.
            who = workers[asyncio.current_task()]
            log(who, "ready", "已过提案检查，等待另一个任务。", base=ctx.previous.digest)
            await barrier.wait()
            log(who, "reserving", "尝试插入同一批的 reserve 和 ready。")
            await super()._record(ctx, stages)

    def observe(conn, clause, *args):
        who = workers.get(asyncio.current_task())
        if (
            who
            and getattr(clause, "table", None) is calls
            and getattr(clause, "is_insert", False)
        ):
            connection = conn.connection.driver_connection.thread_id()
            log(who, "insert", "即将执行占位语句。", connection_id=connection)

    async def writer(who):
        workers[asyncio.current_task()] = who
        service = Competitor(app.sessions, app.obs)
        ctx = await _context(service, plan)
        command = _proposal(ctx, who)
        assert ctx.previous.version == 4
        attempts[who] = (ctx, command)
        log(
            who,
            "read",
            f"读到 v4。{command.reason}",
            base=ctx.previous.digest,
            key=command.request_digest,
        )
        try:
            state, duplicate = await service.update(plan, command)
        except Conflict as error:
            if str(error) != "concurrent request, reconcile original key":
                raise
            log(who, "key_conflict", "请求键已占用，尚不能判定新版本是否已提交。")
            return None
        assert not duplicate and state.version == 5
        log(who, "committed", "已提交并重读 v5。", digest=state.digest)
        return state

    engine = app.sessions.kw["bind"].sync_engine
    sa.event.listen(engine, "before_execute", observe)
    try:
        async with asyncio.TaskGroup() as group:
            jobs = {name: group.create_task(writer(name)) for name in FOCUS}
    finally:
        sa.event.remove(engine, "before_execute", observe)

    (winner,) = [key for key, job in jobs.items() if job.result() is not None]
    (loser,) = [key for key in jobs if key != winner]
    saved = jobs[winner].result()
    ctx, stale = attempts[loser]
    accepted = attempts[winner][1]
    assert ctx.previous.digest == saved.previous_digest
    assert accepted.context_digest == stale.context_digest
    assert saved.request_digest == accepted.request_digest != stale.request_digest

    # A request-key collision alone could also have been a duplicate or a pending
    # commit. Only now can the losing job report an actual version conflict.
    _, history = await Research(app.sessions, app.obs).read(plan)
    assert history[-2:] == (ctx.previous, saved)
    log(loser, "version_conflict", "重读确认已有另一份 v5，放弃旧提案。", digest=saved.digest)
    assert await app.update(plan, accepted) == (saved, True)
    log(winner, "duplicate", "相同请求复用 v5 回执。")
    try:
        await app.update(plan, stale)
    except Conflict as error:
        if str(error) != "key reused with different content":
            raise
        log("control", "rejected_overwrite", "同一证据批次重交失败提案，写入被拒。")
    else:
        raise AssertionError("v5 overwritten")

    # Separate lower-level control. Retain the original previous digest. A stale
    # append must fail before INSERT, even without admission at research_calls.
    old = apply(ctx, stale.suggestion, stale.request_digest, datetime.now(UTC))
    try:
        await app._append(ctx, old, lambda: plan.authorize(ctx.history))
    except Conflict as error:
        if str(error) != "stale version":
            raise
        log("control", "stale_version", "底层追加重验前版摘要，拒绝旧 v4 提案。")
    else:
        raise AssertionError("stale append")
    return winner, loser, stale, saved


class _MissingReply(TimeoutError):
    pass


async def _next(app, plan, stale, saved, loser, log):
    """Start a different evidence review. Never mutate the rejected proposal."""
    try:
        await app.update(plan, stale)
    except Rejected as error:
        if str(error) != "program context mismatch":
            raise
        assert not await app._stages(STUDY, plan.reviews[-1].run)
        log(loser, "invalid_rebase", "更换批次号不能复用旧提案，未占用新请求键。")
    else:
        raise AssertionError("stale proposal accepted")

    ctx = await _context(app, plan)
    assert ctx.previous == saved
    new = _proposal(ctx)
    assert new.context_digest != stale.context_digest
    log(loser, "revalidated", "按 v5 及重新评估的证据另行提案。", key=new.request_digest)

    class LostReply(Research):
        async def _append(self, ctx, state, authorize):
            await super()._append(ctx, state, authorize)
            raise _MissingReply  # hide a real successful COMMIT from this caller

    try:
        await LostReply(app.sessions, app.obs).update(plan, new)
    except _MissingReply:
        log(loser, "commit_unknown", "实验隐藏提交确认。先查原回执，不重发写入。")
    else:
        raise AssertionError("fault injection not reached")

    reader = Research(app.sessions, app.obs)
    _, rows = await reader.read(plan)
    result = rows[-1]
    assert result.version == 6 and result.request_digest == new.request_digest
    assert result.previous_digest == saved.digest and result.view == saved.view
    log(loser, "commit_confirmed", "独立事务读回 v6，与原请求完全匹配。", digest=result.digest)
    assert await reader.update(plan, new) == (result, True)
    return rows


async def experiment(sessions) -> dict:
    """The CLI provisions the same disposable application pool as the MySQL suite."""
    if not __debug__:
        raise RuntimeError("assertions required")
    url = sessions.kw["bind"].url
    if (url.drivername, url.host, url.database, url.username) != (
        "mysql+asyncmy",
        "127.0.0.1",
        "agentx",
        "ax_app",
    ):
        raise ValueError("expected isolated MySQL application pool")
    async with sessions.begin() as tx:
        for table in (batches, calls, versions):
            if await tx.scalar(
                sa.select(table.c.run).where(table.c.research == STUDY).limit(1)
            ):
                raise ValueError("expected a new synthetic study")
    timeline = []
    start = monotonic_ns()
    started_at = datetime.now(UTC).isoformat()

    def log(who, stage, detail, **fields):
        timeline.append(
            dict(
                us=(monotonic_ns() - start) // 1000,
                job=who,
                stage=stage,
                detail=detail,
                **fields,
            )
        )

    reader = example_reader()
    reader.research = STUDY
    async with asyncio.timeout(60), Observability(stream=StringIO()) as obs:
        app = Research(sessions, obs)
        evidence = EvidenceService(reader, Journal(sessions), fake(), obs)
        for n in range(1, 5):
            plan = _plan(reader, n)
            await evidence.register(plan.reviews[-1])
            state, duplicate = await app.update(plan, _proposal(await _context(app, plan)))
            assert state.version == n and not duplicate
            log("seed", "seeded", f"v{n}  {state.view}", version=n, digest=state.digest)
        four, five, six = plan, _plan(reader, 5), _plan(reader, 6)
        before = await _rows(sessions, versions, versions.c.version)
        await evidence.register(five.reviews[-1])
        await _cancel(app, five, log)
        winner, loser, stale, saved = await _race(app, five, log)
        after_race = await _rows(sessions, versions, versions.c.version)
        assert len(after_race) == 5 and after_race[:-1] == before
        assert (await app.read(four))[1][-1] == state
        await evidence.register(six.reviews[-1])
        history = await _next(app, six, stale, saved, loser, log)
        rows = await _rows(sessions, versions, versions.c.version)
        assert len(rows) == len(history) == 6 and rows[:-1] == after_race
        assert all(
            Snapshot.model_validate_json(row["payload"]) == snapshot
            for row, snapshot in zip(rows, history, strict=True)
        )
        records = await _rows(sessions, calls, calls.c.run, calls.c.stage)
        assert len(records) == 12
        inserts = [row for row in timeline if row["stage"] == "insert"]
        assert len(inserts) == len({row["connection_id"] for row in inserts}) == 2
        assert (await app.read(four))[1][-1] == state
        log("control", "verified", "重读 v4 与全部版本，旧行完整，v5 只有一个。")
    return dict(
        schema="agentx.conflict/1",
        verified=True,
        study=STUDY,
        topic=TOPIC,
        synthetic=True,
        started_at=started_at,
        winner=winner,
        loser=loser,
        shared_review=saved.run,
        stale_request=stale.request_digest,
        v4_before=state.digest,
        v5_committed=saved.digest,
        v6_reconciled=history[-1].digest,
        timeline=timeline,
        research_versions=rows,
        research_calls=records,
    )


def print_report(result):
    print(f"合成课题 {result['study']} · {result['topic']} · MySQL 实测")
    print("A、B 是并发程序任务。数据库 run 代表共同申请的证据批次。")
    for row in result["timeline"]:
        tag = row["job"]
        if "connection_id" in row:
            tag += f" 连接 {row['connection_id']}"
        print(f"{row['us'] / 1000:8.2f} ms  {tag}  {row['detail']}")
    print(f"{result['winner']} 提交 v5，{result['loser']} 重读后确认版本冲突。")
    print("research_calls   批次   已登记的请求摘要")
    for row in result["research_calls"]:
        if row["stage"] == "reserve":
            print(f"reserve    {row['run']}    {row['payload'][:20]}")
    print("research_versions   证据批次   上版摘要 → 本版摘要  观点")
    for row in result["research_versions"]:
        item = Snapshot.model_validate_json(row["payload"])
        prior = (item.previous_digest or "—")[:12]
        print(
            f"v{row['version']}    {row['run']}    {prior} → {row['digest'][:12]}  {item.view}"
        )
    print("v6 来自另行复评和新请求，只核对提交回执，没有自动合并旧提案。")


async def _run():
    db = DatabaseSettings(
        host="127.0.0.1",
        port=int(os.environ["AGENTX_TEST_PORT"]),
        database="agentx",
        username="ax_app",
        password=os.environ["AGENTX_TEST_APP_KEY"],
    )
    async with open_database(db, pool_size=2) as pool:
        return await experiment(pool)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, help="new JSON archive, never overwritten")
    args = parser.parse_args()
    if not all(os.environ.get(k) for k in ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")):
        parser.error("requires isolated test fixture")
    with args.output.open("x", encoding="utf-8") if args.output else nullcontext() as file:
        report = dict(schema="agentx.conflict/1", verified=False)
        try:
            report = asyncio.run(_run())
        finally:
            if file:
                json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
                file.write("\n")
    print_report(report)


if __name__ == "__main__":
    main()
