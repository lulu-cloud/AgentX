# Phase 5A · 从一次澄清到一次获准的工具调用

[初始规划](PLANNING.md)仅在可靠执行入口启用，原进程内入口继续使用固定任务。

Phase 6 仅支持在持久入口启用审查。当前临时入口会拒绝携带审查策略的任务。见[固定计划审查](CRITIC.md)。

本页保留进程内入口和第九轮实验约束。需要跨进程恢复请从[可靠执行与对账](RECOVERY.md)开始。第十轮同步修正两处排队行为。最后一个活跃任务开始等待人工时释放 Run 名额，回复后重新申请 Run 和 Task 名额。轮到工具时还要复核原批准的期限。

## 先跑离线示例

在 AgentX 仓库根目录，使用 Python 3.12 和 uv。

```bash
uv sync --locked
uv run --no-sync python -m agentx.runtime_demo
uv run --no-sync python -m agentx.runtime_demo --mode decline
uv run --no-sync python -m agentx.runtime_demo --mode change
uv run --no-sync python -m agentx.runtime_demo --mode interactive
```

[示例](../src/agentx/runtime_demo.py)使用合成手册、脚本模型和只读工具，不访问真实模型或数据库。默认先问班次，再对本次参数申请审批。自动演示中的人也由程序模拟。三个非交互分支的实际工具次数依次为 1、0、0。第三个分支模拟批准前手册已换版。终端交互版适合 macOS/Linux，输入“收尾班”后回车，再输入 `y` 确认，空行取消。终态示例会调用 `forget` 清理内存。

## 最小组装

下例在已有的异步函数内运行。应用提供已经认证的 operator、provider、tools、goal、obs、limits 和人工界面。工具参数必须能将全部实际字段无损表达为普通 JSON，含嵌套值和默认值。成功回执只回显模型提交的参数，失败时不回显参数。每个权限边界单独组装实例。只向可信宿主提供 Runtime 对象。运行编号不具备认证能力。

```python
from agentx.runtime import Runtime, Task

runtime = Runtime(provider, tools, obs=obs, max_runs=2, max_tasks=3, max_tools=2)
task = Task("check", goal, tuple(t.name for t in tools), require_refs=True)
run_id = runtime.submit((task,), limits=limits, operator=operator)
async for event in runtime.watch(run_id):
    if event.kind == "human.requested":
        for q in runtime.pending(run_id, operator=operator):
            # Host UI must handle expiry and cancellation while a person is responding.
            reply = await ui(q)
            if q in runtime.pending(run_id, operator=operator):
                runtime.respond(run_id, q.request_id, operator=operator, **reply)
result = await runtime.wait(run_id)
```

- `get_status` 随时返回快照。`get_result` 在结束前返回 `None`。监听者取消不等同于 `cancel(run_id)`，后者由宿主主动触发。`wait` 等待子任务退出。`forget` 只清除已结束的记录。宿主同时负责清理自己保留的候选和调试副本。
- 工具与模型适配器应可协作取消。超时与用户取消交错时只转发一次取消，待适配器清理完成才释放槽位。冻结文件的有界读取会等待原线程结束并丢弃迟到结果，实际退出可晚于时限。这里无法强停永不返回的插件。
- 任务只有当前置集合全部成功时才可运行。失败的前置会阻断下游，独立分支可以有结果。检查 `result.tasks`、状态、原因和预算，区分部分完成、缺信息、无进展、预算耗尽、取消和失败。`completed` 只表示得到通过结构和引用检查的候选。
- 宿主界面显示问题、理由、建议选项或具体工具、范围、版本、参数与费用。批准传 `{"approved": True}`，拒绝传 `{"approved": False}`，澄清传 `{"answer": "…"}`。拒绝后工具零执行，模型可以据回执另作判断。等待继续消耗墙钟时间。请求过期、重复响应、串用编号或答非所问都不授权。动态资源应在 `Tool.authorize` 返回包含权限及数据版本的稳定标记，撤回时返回 `None`。同一份批准不能跨版本使用。
- [Experiences](../src/agentx/runtime_memory.py) 在每个任务单独创建，`Task.recall` 可注入被动检索，`tool()` 注册主动检索。授权复验使用 `verify`。始终传 `share=True`，分区与场景由应用锁定。摘要带适用条件和反例，检索不计作采用。模型不能写入 Memory。
- [Documents 与 PriorResearch](../src/agentx/study_tools.py) 属于应用装配。仅展开原计划明确授权、版本相符且在时点内的来源。旧档案使用受控前缀和指定摘要。应用把多类 `Item` 分给各自的 `verify`，没有匹配来源必须拒绝。查到多少段都不能代表全文检索覆盖率。

## 怎样读一次调用

每轮先重建快照。`initial` 是最初资料，`items` 是仍可访问的内容，`feedback` 关联最近一次工具批的参数、结果、编号与引用，`previous` 保留早先动作索引，`human` 存放澄清。`selection` 给出输入字节、原始候选字节、召回项、收起明细和重新展开项。信息密度因语言、工具协议、模型而异，字节预算与真实 token 回执分列。可在受控测试中包裹 Provider 查看 Request，生产日志禁止记录请求内容。

三个支持报告期过滤的研究工具与 [ReportHeader](../src/agentx/study/materials.py) 共用 `ReportPeriod`。可省略 `period` 查获准的所有期间，也可以传 `all` 或完整期间。只给年份会在执行前收到 `invalid_arguments`。Schema 列出的是数据契约能表达的值，实际可读范围由授权材料决定。用 `list_reports` 核对当前目录，缺记录不代表公司未披露。

模型每轮只提交一个 [Action](../src/agentx/runtime/contracts.py)。`tools` 携带一个或多个名称和 JSON 参数字符串。`ask_human` 携带问题、理由和候选选项。`finish` 与 `insufficient` 携带候选回答和具体来源。未使用字段必须为空。模型没有批准、提升权限或增加预算的动作。

推荐用 `async with Observability(...) as obs` 传入同一个实例。受控 Span 名称包含 `runtime.run`、`runtime.task`、`runtime.context`、`runtime.model`、`runtime.human` 和 `runtime.tool`。通过 run、task、attempt、call 编号与内存事件关联。事件记录工具名和指纹，不保存参数原文、问题、回答或异常正文。导出失败不参与业务控制。

## 对接外部模型

[适配器](../src/agentx/runtime_adapters.py)不会自动读取文件、登录、替换模型或发起探测。仅在获准的宿主显式组装。所有实验实例共用同一私有绝对路径。严禁换目录重置名额。调用前按当前官方资料核对授权、价格、模型和已用额度。普通 CI 不传凭据。

- DeepSeek 需四个显式环境变量 `DEEPSEEK_API_KEY`、`AGENTX_DEEPSEEK_MODEL`、`AGENTX_DEEPSEEK_ENABLED`、`AGENTX_DEEPSEEK_MAX_CNY`。仅接受 `deepseek-flash`、开启值 `1`、不超过 10 元的正上限。按[价格说明](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)的峰时输入未命中和输出单价，每 token 分别预留 2 和 8 微元，整窗预留 1,048,576 个输入 token 再加指定输出上限。实际用量按同一保守费率核销。已知用量的上界不等于账单。[非思考原生函数](https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/)禁止自动使用服务端搜索，单独一次调用不保留跨轮厂商消息。共享目录最多 30 次。
- Codex 复用已有订阅与隔离参数，最多 20 次进程启动，拒收非预期工具事件。只能在可接受 CLI 内部请求与计量不透明的授权下使用。审批前看不到外部业务工具的执行结果，业务材料由 AgentX 选择。CLI 的运行选项与事件检查不能证明底层操作系统完全隔离。调用方应对敏感材料另行评估可分享范围。
- 单次运行的预算不能替代累计调用限制。单实例可设置三层并发上限。第十一轮的多会话宿主统一注入[共享资源](SESSIONS.md)，另行限制模型和单用户。宿主在 `Limits` 设置输入与输出预留、调用总额、时限和重试额度。未知用量占账。使用 [ADR 0012](adr/0012-runtime.md) 中的限制判断何时停止。需要持久化时显式使用 [Phase 5B 入口](RECOVERY.md)，它不会继承或重新开放旧实验权限。
