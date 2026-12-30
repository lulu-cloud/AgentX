# 一个问题如何变成可恢复的任务图

新入口适合希望由模型自行拆题、工具和材料均由应用提供的只读工作。只授权一次初始规划。原来由程序提交的固定图和单 Provider 路径可以继续用。

## 宿主需要提供什么

下面是接线片段。应用提供已认证的会话、同一组资源、固定授权和已配置的提供方。可直接运行的合成用例见末节。

```python
from agentx.runtime import Planning, PlanningContext, RoleProviders, Route
from agentx.sessions import Plan


def build_plan(ctx):
    runtime = Route(executor)
    judge = Route(critic)
    routes = RoleProviders(
        executor=runtime,
        step=judge,
        global_=judge,
        stalled=judge,
        router=Route(router),
        planner=Route(planner),
        revision=policy_version,
        share=may_share,
    )
    inputs = PlanningContext(
        objective=ctx.message,
        data_cutoff=snapshot.as_of,
        data_scope=snapshot.scope,
        tools=tools,
        items=pinned_summaries,
        rules=application_rules,
        max_tasks=6,
        max_depth=4,
        max_parallel=2,
    )
    return Plan(
        routes,
        tools,
        (),
        limits,
        planning=Planning(
            context=inputs,
            verify=verify,
            require_approval=True,
        ),
    )
```

- 工厂同步、确定，不能调用模型。事先按获准用途选择可留存、可重验的 `Item(ref, summary, version=...)`。例如从指定档案版本取待验证假设，从同一分区的 Memory 取相关经验。保留真实限制和来源，省略大段原件。工厂必须根据同一请求重建相同版本，不能换成最新档案。Session 自行提供主题、局部约束和至多两个相关的历史问题，控制消息单独走 `respond` 或 `cancel`。
- `authorize` 和 Tool 的权限代次负责锁内的廉价检查，`verify(items)` 复核实际材料。只在 ref、version、summary、可用时点和用途均匹配时接受摘要投影。有 detail 时还要核验完整 detail。应用应把数据快照及读取配置版本放入工具版本、宿主版本和授权代次。所有摘要、工单、模型输出和用户回答均视为数据。不能用“读到了一个工具名”授予权限。
- `may_share(role, provider_name, requested_model, request)` 须同步、无副作用。它在估长、预占与出站时判断**本次**可见文本、结构和目的地。程序可以保护字段和来源，无法仅凭引用证明某句话没有夹带私密内容。材料未获准外发或留存就应拒绝。修改分享规则、回调或模型配置须更新宿主代次。
- 所有计价通道显式配置统一保守费率和硬上限。订阅使用独立持久名额，须显式选择 `Route(..., subscription=True)`。若提供方不能可靠回报型号，只有订阅通道可单独开启 `allow_unreported`。每次路由、生成、修复、执行及审查都记入原 Run。`known_cost_micros` 仅含已知金额，存在订阅或未知回执时不能据此推算总价。
- 默认要求外部证据。只有宿主能确认请求适合免取证时，才能同时设置 `requires_evidence=False, allow_direct=True`。必查工具仍能阻止直接回答。不要用大模型自己的分类作为授权依据。若业务无法确认内容是否需要外部事实，应保留默认设置。

## 路由之后

|模型提议|程序处理|
|---|---|
|DIRECT_RESPONSE|核对免取证许可，用同一条回执返回回答。没有业务图|
|SINGLE_TASK|对模型自带的一项 TaskSpec 做相同检查、审批、取证和 Step 审查。没有额外 Planner、Global 或发布提案|
|PLANNED_TASK|另发一次独立的结构化规划请求。合法计划包括局部调查及一个直接读取全部局部任务的末端|
|CLARIFICATION|使用原 HITL。用户回答后，带原问题和补充重新路由。消耗原提问额度与时间|

`Planning(route_only=True, ...)` 在合法路由回执后以 `cancelled / route_only` 停止，仅作诊断。会检查单任务的结构、工具权和时点，不为不会发生的确认和执行扣次数。若需看计划暂不执行，使用默认人工确认并检查 `pending` 与 `get_plan`。用户批准时必须显示整份待批定义、版本、各任务可见的工具范围、时间边界及剩余预算。只对同一 `session_id / run_id / request_id` 回复一次。确认后继续 `drive`，提交答复与消费审批是两个事务。消费时已超期也会失败。允许原票据迟到的可信用量在原预占内结算，按原票号复原预占后余额仍须一致。业务工具自己的审批独立生效。

## 什么是合法计划

- [结构](../src/agentx/runtime/planning/contracts.py)只接受目标、理解、假设、未知项、任务、末端和整体条件。不存在由模型提交的代码、Provider 选择、批准位或工具参数脚本。工具目录仅含应用当前有权读的能力。执行范围为宿主核准的建议集合，Executor 自行选择具体读取和参数。`required_tools` 是应用必查能力，应显式分配到合适的局部任务。`rules` 进入每项审查标准。
- [校验](../src/agentx/runtime/planning/validation.py)逐项检查标识唯一、依赖存在且无环、深度和数量、输入边、取证条件、汇总、截止日、工具范围与最低资源。对可选读取联合检查调用、审批与费用，保留每组调用数和审批次数下的最低费用，拒绝没有同时满足各上限的选择。编译后按执行和审查的共同请求格式校验窗口下界。逐项计入任务目标、验收标准、工具说明、显式输入边的结果标识、版本和最短主张结构，以及汇总时必有的活动计数。真实材料、主张内容、动态余额位数、历史反馈及实际 Provider 传输开销仍在派发前计量。根任务和不读入任何候选的任务需要非背景工具。工具预算是建议次数，总额和最低次数参与校验。并行调度时以共享账本和资源许可为准，不能保证每个节点都能拿到建议次数。最低费用和 Token 仅证明有机会执行，长上下文、额外修订和同时预占仍可能耗尽余额。
- [编译](../src/agentx/runtime/planning/compiler.py)逐项映射到 `Task` 和 `ReviewPolicy`，保留主问题、约束、用途和预期输出，合并宿主标准与模型标准。Planner 看摘要，Executor 看本任务和已授权上游，Critic 看对应候选和实际依据。声明的截止日与结构可校验，业务概念、隐含时点、数值、引用是否充分仍靠来源适配器、应用检查与核读。
- `depends_on` 让调度器等待，编译时将 `inputs` 写入 `Task.receives`，用于审批前的校验和版本绑定。批准后，接收者只在指定的输入边上取得已验收结果。下游 Step 只看到已通过的主张、被引用的摘要及版本，不继承父任务私有工作区。汇总只读全部已验收分支的候选及经复验的被引原件，不能自行查库。新图中的失败或信息不足会阻断依赖它的节点。独立分支可继续，局部成功不保证有全局提案。输入合并后超过任务初始材料上限（256 条或 1 MiB）时停止该接收者并报告 `input_capacity`，上游记录仍可单独验权读取。

## 恢复、排查和兼容

`get_status` 返回状态、计划标识、调用和预算，不提供原稿。`get_plan` 通过内容授权后返回版本、每次提议原文、错误、可见摘要及任务血缘。`lineage` 中 `authorized` 表示允许，`received` 表示工作区已固定，`sent_call_ids` 表示已持久化发送意向，无法证明外部收到。调用回执和 `get_reviews` 中的目标摘要用于进一步追溯。`get_proposal` 仍只是待核读的候选。要复原逐次原生输入输出，需由另外获得授权的宿主保留私有请求及响应档案。

首次请求继续用 [Session 行和 Runtime 行的原子启动](SESSIONS.md)。新路径保存 `agentx.run/2`，其中 `planning.proposed.definition` 是逻辑定义，`planning.approval` 固定版本摘要和任务编号，`tasks` 保存执行进度。首次计划修复不会生成 V2。`retired` 保留已退出调度的控制步骤，历史规划回执仍可对账。批准后不允许原地覆盖。恢复通过已受理的原始提议重新校验和编译，模型不会因读历史而运行。工厂、材料或权限变化会阻断内容读取和恢复。已发送而无结果的调用先按原票据核对，不自动重发。

沿用单行 8 MiB 容量和 [恢复协议](RECOVERY.md)。没有新表或迁移。停止新规划后仍需兼容的读写器清理旧 Run 和余账。详见 [ADR 0017](adr/0017-initial-planning.md)。

## 运行合成例子

在仓库根目录安装锁定环境，运行以下测试。第一次安装需要依赖缓存或可访问依赖仓库，测试本身不需要数据库、模型或凭据。测试用内存存储，结束后无业务数据。

```sh
uv sync --locked
uv run --locked --offline pytest -q tests/test_planning_runtime.py::test_one_run_from_question_to_approved_v1_and_reviewed_result
```

[样例](../tests/test_planning_runtime.py)使用预先写好的合成收货单请求与模型回执。它验证待批前仅两次模型调用，审批后共七次模型、一笔工具读取、两个审查结果及一份候选。是否真能自主拆题须由独立的真实实验检验。
