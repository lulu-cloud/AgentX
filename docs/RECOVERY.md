# 可靠执行与对账

[初始规划](PLANNING.md)为新请求增加 `agentx.run/2` 行格式。预算责任在调用 Router 前建立。恢复重读已批准的提议和原回执，无需再次请求模型。原固定任务继续使用第一版格式。

Phase 6 在原有检查点可选地记录受审候选、原始意见、程序处理和审查目标摘要。只有启用审查的新任务才使用这些字段。见[固定计划审查](CRITIC.md)。

一张盘点表，台账 27 件，实盘 24 件。工具读完，进程被杀。下一进程看见 `tool.received`，先把已提交的三件差额所依据的两项记录交给下一轮。模型只作下一次决定。若只看见 `tool.sent`，下一进程要先向受信服务核对。没有回执就挂起。这里的模型、盘点记录和费用都来自本地替身。

## 最小接入

保留[进程内 Runtime](RUNTIME.md)。要跨进程，宿主显式注入已认证的分区和操作人、固定能力、可用版本和存储。下例是组装片段，假设应用已经在同一事件循环持有 `sessions`、`obs`、`provider`、`tools` 和认证上下文。可运行的装配见[实验宿主](../scripts/runtime_lab/lab_worker.py)。

```python
from agentx.runtime import ReliableRuntime, Task
from agentx.runtime_sql import SQLRunStore

rt = ReliableRuntime(
    provider,
    tools,
    obs=obs,
    store=SQLRunStore(sessions),
    scope=partition,
    operator=actor,
    revision=adapter_revision,
    authorize=current_permission_revision,
    lookup=lookup_receipt,
)
task = Task("count", "核对盘点，保留在途限制", ("read_sheet",), require_refs=True)
await rt.submit((task,), limits=limits, run_id=stable_run_id)
view = await rt.recover(stable_run_id)
if view["status"] == "waiting_human":
    questions = await rt.pending(stable_run_id)
```

- `run_id` 用宿主预先保存的唯一正整数，小于 2⁶³。同一分区、同一编号只能创建一行。省略时由入口生成。要处理创建提交确认丢失，请提前分配编号。遇到 `RunExists` 或 `StoreError`，先查同一分区的原号和原命令。不能换号自动重建，查不到记录也不能证明外部没有执行。
- `submit` 只创建，`recover` 执行到待办、待核对或结束，返回 `get_status` 同形的快照。`list_recoverable_runs(after=..., limit=...)` 按号列活动项，可能包括他人正在执行的运行。遇到 `Busy` 等待原持有者结束或租约到期，按原号检查。分页不是一致性快照，新到的小编号可能要下一次完整扫描才能看到。`cancel` 提交后不再接受业务推进，不承诺撤回已发出的请求。
- `pending` 只向同一可信宿主返回尚未答复的有效问题。`await rt.respond(rid, qid, approved=True)` 批准本次具体操作，传 `False` 拒绝，澄清用 `answer="…"`。接口同时核对运行号与随机待办号。调用端应使用同一条待办返回的 `run_id` 和 `request_id`，跨进程传输用无损整数或十进制文本。应答本身不执行工具。之后调用 `recover`，重复、过期或已取消的答复均不生效。`get_result` 对未结束运行返回 `None`，结束后重新验权并返回任务候选、引用、状态与原因。`completed` 只通过程序可检验的条件。
- `authorize()` 是受信、快速、无副作用的同步检查，返回当前授权代次或 `None`。分区应含租户、任务用途和已认证主体。`revision` 要覆盖代码、模型配置、账单归属与数据约束。工具版本和 `Tool.authorize` 要覆盖实际权限及快照。版本变化会阻断旧任务。运行编号、摘要和回执编号都不能用于登录或批准。
- 静态任务由保存的参数重建。使用 `Task.verify` 或 `recall` 时，必须提供同步 `resolve(run_id) -> tuple[Task, ...]`，只重装原计划及回调，不做 I/O。被动召回和标为 `Tool.requires_verify=True` 的工具必须配 `Task.verify`。内置记忆、数据文档和既有研究工具均带此标志。自定义动态工具须显式声明，宿主还须为初始动态材料配置复验。`verify` 复查原版本、时间、撤权和分享权限，工具也要在服务端复查。适配器需要可重新定位的引用。新实例使用 [Experiences.verify_pinned](../src/agentx/runtime_memory.py) 时由宿主绑定允许的主题，禁止从摘要推测主题并扩大查询。没有可验证的旧版就停止。测试见[现有应用接入](../tests/test_reliable_app.py)。
- 一个宿主在一个 asyncio 循环复用实例。第十一轮起，跨实例并发应注入[共享 Resources 和同一个数据库池](SESSIONS.md)。不传共享对象时，`max_runs`、`max_tasks`、`max_tools` 限制实例内的同时执行数。独立任务可并发，每个任务轮次内的工具依次执行。所有者默认租约 15 秒，每三分之一租期续期。跨进程的约束按同一运行生效。没有全服务限流、自动唤醒或可跨机器的外部锁。

创建前先验证动态初始材料。已读、尚未合并的工具批次和本次返回的材料均在事务外异步复验。创建、首次召回落库、消费审批、写发送意图及接收回执等短事务中，再同步核对授权代次。最后一次异步复验的前后都检查取消与持有权。撤权后不能接纳新正文，已产生的可信计量仍要入账。宿主同步授权与工具授权必须仅查本地状态、及时反映代次变化。最终放行点是最后一次锁内确认。异步来源的变化必须反映在同步授权代次中，不能只在加载内容时检查。授权服务、MySQL 与 HTTP 不能原子提交。取消或撤权发生在最终放行之后时，请求仍可能到达服务端。适配器必须独立检查，已合法保存的旧内容不会随撤权自动物理删除。

## 回执怎样使用

[上下文](../src/agentx/runtime/receipts.py)在发送期间向受信适配器提供 `current_ticket()`。适配器把 `operation` 传给支持幂等的接收端，把完整 Ticket 用于查询。调用编号只在一次 Run 内唯一。按运行、任务、尝试、调用、类型、能力名、业务键和请求指纹逐项核对。查询函数应检查来源身份、原始参数、操作和原回执的一致性，不能把任意模型文本或用户输入包装成回执。

|数据库看到什么|下一步|账本|
|---|---|---|
|`prepared`|恢复或取消时标 `released`。如继续执行，为同一操作建立新调用|退还本笔预占|
|`sent` 或 `unknown`|按原号查询，未知则 `waiting_receipt`。再次 `recover` 才再次查|保留未知用量，固定工具费按发送意图计|
|`received`|使用已落库的动作或明细继续，冲销结果暂存|有可靠计量时已核销|
|`applied`|沿工作记忆、下一步、待办或候选继续|未知费用单独核对|
|确认可重试的只读失败|只允许 `ALLOW` 且受工具与总重试额度约束|原次照计，新调用另计|
|过账超额|据实记录并冻结后续消费|已结束运行不重新启动|

`lookup(ticket)` 是异步受信读取。返回 `None` 表示暂时无法确认，`Receipt(ticket, reply=...)` 返回原模型输出，`items=...` 返回原工具结果。仅有独立计量时用 `usage=(input_tokens, output_tokens)`。只有确定的失败才使用 `error="failed"` 或 `"retryable"`。没有提交外部证明的通用管理员写入口。有效动作与可信计量独立。查询成本在替身中为零，若查询本身收费，必须另行设计限额后才能接入。

计量回执携带业务结果时，模型身份须符合固定配置，按已校验的规范动作或结果计算摘要并与已有记录匹配。只有可核验的原始内容或独立可信计量可冲回预占。先核销后恢复的业务结果也要与计量所附的摘要一致，包括已失去租约的旧执行者返回的结果。`receipt_digest` 标识外部规范结果，`result_digest` 标识本地接纳的动作或受控错误。丢弃超时、失去授权或过大的内容时，原回执仍可用于对账。没有返回的超时沿未知路径处理。已返回但逾时的直接调用只接纳可信计量，停止该任务。协作式取消不能强行打断阻塞住事件循环的代码，超时补检只能阻止迟到内容继续推进。

`list_unsettled_runs` 包括已结束但还有待核对记录的运行。调用 `reconcile(run_id, call_id)` 只通过已装配的适配器核对。返回 `True` 表示新增可信摘要或计量，仍需查询 `unsettled` 和具体预留。原始摘要与用量可以分两次任意顺序到达。即使工具派发费或模型用量已结，也要登记第一份可信结果摘要。终态只补计量或迟到摘要。任务关闭时，先前已经核对的摘要同样计入终态核对记录 `late_digest`，不要求再交一遍。缺用量的模型仍保留预占。服务不支持查询时保留责任，联系有权限核对原服务账单的人。计量可以独立补齐，只有活跃运行中的 `recover` 才能消费迟到业务结果。默认对账线为发送意图后 300 秒与运行绝对截止时间的较早者，重启不能延长。在下一次受控检查时，对逾期未确认的外部结果转 `manual_review`，对缺用量的已知结果显示 `reconciliation=manual`。没有独立计时服务。定价由宿主给出可信的上下界，未配置价格时数值不能当作真实账单。Runtime 不接管各厂商总额度，旧实验仍关闭。

## 存储与迁移

[0005](../migrations/versions/0005_runtime.py) 仅追加 [runtime_runs](../src/agentx/runtime_schema_v1.py)。一个 Run 的规范 UTF-8 JSON 限 8 MiB，创建时最多一半，为回执、终止和计量留空间。保存结构化动作、一次尝试内去重的材料与必要的可用明细。不要传入整份大报告。授权必须覆盖这些字段的留存。普通日志、Trace 和状态摘要不暴露提问、回答、候选或原文。业务数据库中的材料和参数仍需控制访问与留存，当前没有自动归档或删除服务。

应用按表授予 `SELECT, INSERT, UPDATE(active, unsettled, digest, payload)`，不能更新 `scope`、`run_id` 或删除行。事务通过 `sessions.begin()` 管理。提交结果不明时回到独立事务按原编号查当前记录。只在隔离库验证迁移。退回 0004 前先停止写入并确认运行表为空。遇到非空、DDL 部分完成或版本不一致时停止并人工检查，禁止跳过版本或直接删行。

<a id="faults"></a>

## 隔离故障实验

Python 3.12，在仓库根目录。第一组完全离线，无需数据库服务。

```sh
uv sync --locked
uv run --no-sync pytest -q tests/test_reliable_runtime.py tests/test_reliable_review.py tests/test_reliable_app.py tests/test_runtime_context_recovery.py tests/test_runtime_admission.py
```

第二组使用仓库的[隔离 Docker 检查](../README.md)。仅在已经核实默认 Unix socket 属于本机一次性测试 daemon 时执行，首次可能需要获取 MySQL 镜像。每次命令创建一个独立数据库，结束即清理。单独运行 F06 时回车继续，F07 输入 `y` 或 `n`，F03 回车开放原号回执。非交互 F07 还检查拒绝和过期。省略 `--case` 运行完整迁移、事务和故障集。默认不会请求任何真实模型。

```sh
uv run --no-sync python scripts/test_mysql.py --confirm-local-docker --case F06 --interactive
uv run --no-sync python scripts/test_mysql.py --confirm-local-docker --case F07 --interactive
uv run --no-sync python scripts/test_mysql.py --confirm-local-docker --case F03 --interactive
uv run --no-sync python scripts/test_mysql.py --confirm-local-docker
```

[实验代码](../scripts/runtime_lab/lab_cases.py)用运行在宿主进程外的回环 HTTP 服务记录每次执行和模拟费用。F03 还验证发送意图已提交但请求未触达替身，过期转人工且不退款。F08 还覆盖审批已经消费、工具已执行且本地尚无回执。F09 在 SQLAlchemy 方言边界隐去 MySQL 已提交或已回滚的返回。F10 包含同步放行两个恢复进程和暂停旧进程至新持有者接管。F11 包含终态与取消竞争。故障注入只在实验进程中生效。外部账本自身损坏、机房故障、数据库主从切换和第三方收费语义均未验证。
