# 同一用户可以开几个对话

[Phase 7A 初始规划](PLANNING.md)允许同步工厂在空任务元组上返回 `Plan(..., planning=...)`。`get_plan(sid, rid)` 是重新验权的内容查询。路由、澄清、审批和执行都发生在同一个 Run 内，只有 `drive` 推进模型调用。

Phase 6 增加受控的 `get_reviews` 和 `get_proposal`。历史中的局部答案不能直接用作全局更新提案。见[固定计划审查](CRITIC.md)。

每个窗口有自己的普通消息队列。一次业务请求对应一个 Run，Run 下是 Task、Attempt 和每笔模型或工具调用。[架构取舍](adr/0014-sessions.md)及[可靠执行](RECOVERY.md)解释了各自的事务范围。

## 接入已经认证的宿主

下例是异步宿主中的接线片段。由宿主提供已认证的身份、权限代次、版本、对话允许使用的固定任务、已配置的模型及工具。普通测试无需模型账号。所有入口共用下面的池和资源对象。应用应在请求入口限制等待总数，许可限制的是同时执行的工作。

```python
pool_limits = Resources(max_runs=8, max_tasks=12, max_models=4, max_tools=6, per_user=4)
async with open_database(settings, pool_size=4) as factory:
    host = Sessions(
        Principal(user, app, partition),
        authorize=grant_generation,
        revision=release,
        store=SQLSessionStore(factory),
        resources=pool_limits,
        plan=build_plan,
    )
    x, y = await host.create(constraints="只看本周"), await host.create()
    first = await host.submit(x.id, "查甲厂", key="p1", sequence=1, subject="甲厂")
    await host.submit(x.id, "它的回款呢", key="p2", sequence=2)
    await host.submit(y.id, "查乙厂", key="p1", sequence=1, subject="乙厂")
    parked = await asyncio.gather(host.drive(x.id), host.drive(y.id), return_exceptions=True)
    # 分别处理异常、待答状态或已排空的 None。
    turns = await host.get_history(x.id)
```

完整运行入口见 [checks.py](../scripts/session_lab/checks.py)。可直接在项目根目录执行 `uv sync --locked` 和 `uv run --locked pytest -q tests/test_sessions.py tests/test_resources.py`。MySQL 使用 [README 的隔离测试入口](../README.md)，不能把实验脚本指向现有数据库。

- `authorize()` 同步返回非空授权代次字符串，拒绝时返回 None。宿主必须在可见材料范围、用户权限或授权版本改变时更换代次。身份与代次来自可信认证层。运行分区再加入 session_id 和操作者。会话、运行、审批号均不能替代权限。
- `build_plan(ctx) -> Plan` 同步组装 provider、tools、tasks、limits、可选 lookup。禁止在组装时访问网络、生成变化的计划或放宽权限。按原版本重建宿主。需要查询资料的动作放到授权工具或 recall 中。动态输入要提供 `Task.verify`。历史查询可能重新调用构造器和复验器。调用者也要对导出与日志负责。
- `submit` 只登记请求，序号从 1 开始。同键重试必须完全一致。乱序、重复占号、会话已满或关闭抛 `OrderConflict`。按数据库时间计算的业务等待默认 900 秒，排到队首已过期会登记 `queue_timeout`，不会发出模型请求。未派发前的配置错误会保留队首供宿主修复、取消或等候过期。
- `drive` 逐个处理本会话直到无待处理消息或挂起。宿主应在提交、回复或取消后安排一次推进，并处理 `Busy`、超时与失败。并发抢占以队首事务与 Run 租约为准，竞争者可以稍后重试。需要时在新宿主分页调用 `list_active(after=...)` 再逐一推进。没有后台常驻调度器。恢复未结账时另用 `list_sessions(after=...)` 分页扫描所有仍获授权的会话，含已关闭记录。逐个 `list_runs`、`get_status`，对 unsettled 的调用核对原票据。空闲会话仍可能有待确认用量。授权更替后不能用旧会话号绕过限制，需由原受信管理方处理遗留记录。初次申请 Run 许可可传 `wait_s`，等待超时不重置运行的绝对时限。审批期限先到时，任务会唤醒并按数据库时间确认是否过期。续租出错也会唤醒该次执行的等待者并传播存储错误，已发出的调用保留核销路径。排队未派发、终态待同步和挂起均可能使会话 active，不能按该字段统计在跑数量。
- `pending(sid,rid)` 读取本会话待办。`respond(sid,rid,qid,approved=True)` 与 `respond(sid,rid,qid,answer="蓝色")` 分别回复一次审批和澄清。`cancel(sid,rid)` 取消排队或运行中的请求，存在在途操作时检查最终账本。`close(sid)` 要求队列已清空，关闭后仍可查询和 `reconcile(sid,rid,call_id)`。提交确认丢失要重查原请求及原回执。不要根据客户端异常推断事务回滚。
- `get_history` 仅返回该会话的提问、解析主体、状态及复验后可读的候选。失败、取消和未完成的提问不用于解析指代。用户或应用显式确认 `subject`，同话题可省略，切换时必须明确传新主体。没有搭建通用实体识别。被动召回的输入限当前问题前 2,048 字符，完整问题仍送入本轮上下文。长提问末尾的关键词可能遗漏。宿主应按当前主体装配 `Preferences(..., subject=ctx.subject or None)`，业务标识必须符合 Memory 字段约束。主体存在不可分享的专属偏好时，不以相反的通用偏好代替。合成声明保留模拟标签。每一轮按当前目标重新取证。候选答案、工作记忆、操作授权与未核销用量不作为下一轮的输入。

## 谁看得到什么

|对象|读取条件|写入规则|
|---|---|---|
|用户偏好|同一用户的授权 Memory 分区，允许分享的当前声明，应用指定的主题与场景|显式治理命令，局部要求不升级|
|经验|原分区、场景、可分享的当前版本，按原始材料复核|沿用治理流程，使用不等于采纳|
|事实记忆、研究、证据、DataX 快照|限定业务身份、时点、版本、授权和原始引用|通过各自服务，运行只形成候选|
|历史、临时约束、审批和澄清|认证范围、授权代次、会话及原运行匹配|消息按序，控制回复独立处理|
|工作记忆、工具结果、临时判断|限当前 Run 的对应任务及尝试，按固定依赖传递|不跨 Run 复制|
|预算与并发|每个运行单独记账，同一宿主共享执行名额|真实实验另有全局请求及费用硬上限|

## 连接、排队与恢复

数据库池的 `max_overflow=0`。计划组装、模型请求及工具执行不包在运行状态事务内。工具可以自行短暂借连接。不要在事务内等待另一个事务或许可。模型排队出队后重读运行所有权和账本。可见余额只是这一时刻的快照，最后额度仍靠行内事务裁决。`Resources.snapshot()` 区分 active、waiting、peak、queued 和成功等待时间。模型与工具的许可包含调用前后检查，测远程压力需同时记录实际 I/O。5B 在同一任务内顺序执行工具，多个任务和多个会话可以重叠。5A 的并发工具批保留。后台 5A、5B 也应传同一个 `resources=` 和可信 `resource_user=`，不能同时传单实例并发参数。多个事件循环、进程或遗漏注入都会破坏全局上限，部署前必须另做配额切分。

`interaction_sessions` 按 `(scope, session_id)` 定位，保存 active、内容摘要与有界 JSON。入队最多 1 MiB，存储上限 2 MiB，为状态变化留空间。应用账号只增加 SELECT、INSERT 和三列 UPDATE。迁移 [0006](../migrations/versions/0006_sessions.py) 只建新表。成功派发时运行记录与队首状态同时提交。终态要以 `runtime_runs` 为准，服务在下一次推进时补齐会话索引。只有一个已确认的调用回执可以贡献一次已知用量，迟到结果不会让已取消任务重新运行。运行快照、会话及私有实验记录含正文，需要独立的保留、访问和删除策略。现阶段没有自动清理、跨进程配额与远端对账服务。
