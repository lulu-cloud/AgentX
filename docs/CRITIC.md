# 在固定计划里核对研究候选

假设发货单列了 30 箱。模型写“已签收 30 箱”，并正确引用了发货单。程序能确认它见过这张单，无法据此认定对方收到了货。Step Critic 指出缺的是签收记录。Executor 在原权限内读取回单，发现对方签收 24 箱。可以说明还有 6 箱差额，原因需要另查。Global Critic 回到原问题，检查差额、范围、原因和仍然未知的部分是否交代清楚。

## 接入

- 使用 [Sessions](SESSIONS.md) 或 [ReliableRuntime](RECOVERY.md)，在 `Task.review` 传入 [ReviewPolicy](../src/agentx/runtime/critic.py)。`objective` 是原问题，`criteria` 按顺序编号，`required_tools` 是完成时必须有成功记录的工具，`context_tools` 标识只能给方法或背景的工具。成功查空仍是执行记录，不能证明某事不存在。
- `check(Inspection)` 是应用提供的短小、同步、无副作用函数。输入包含主张、是否声称完成、原始 Item、曾展示详情的引用和已成功读取记录。返回 `tuple[Issue, ...]`。可用可靠元数据核对主体、时点、单位和比较窗口。不能用关键词冒充语义判断。规则变更必须更新 `revision`，动态数据要同时提供 `verify`、可信解析器及随撤权变化的宿主授权代次。
- 每个受审调查只能使用只读工具。允许另加一个 `level="global"` 的终点，其依赖必须正好等于所有 Step，范围与原目标相同，无工具、无召回，必须提供聚合材料的独立 `verify`。只检查一份外部候选也可用单独的 Global，但它不能产生完整计划的提案。
- Provider 的 `runtime_candidate` 返回原有动作协议。终结动作使用 `candidate_action(Draft(...), complete=...)`。`runtime_review` 仅能返回 `decision_action(Verdict(...))`。两者均为字典，用 `agentx.llm.encode` 作为 `Reply.text`。原生适配器将候选和意见转为不同的函数定义。默认 DeepSeek 账本上限仍为 30 次。只有宿主显式设置 `max_requests` 且使用独立获准的新账本时，才可在 1 至 100 内另定上限。第一笔预留固定上限，已用账本不能换上限重开。仍须在宿主管理整个实验的所有请求、并行数和费用。

`Claim.kind` 分为原始事实、已授权证据、推断、假设、预测、不确定性和反证。`refs` 精确对应本条，`covers` 是完成标准的编号列表，`reads` 可声明成功读取的工具。正文中自由描述的工具行为仍需语义核查。必须核实的动作应配置为必查，或由应用核验实际调用。未显示的详情不能靠模型自述证明读过。

`support` 决定明确声称完成时的最低证据要求。缺省至少一项有原始依据的事实、研究证据、推断或反证。`(1, 2)` 分别要求第一项和第二项满足。只有任务明确允许“全部未知”时设为空元组，仍须提供实际材料。不能达到门槛时可以报告 `insufficient`，保留资料不足状态。合成档案的最后一版允许完成“能否更新”的复核并得出不足判断。领域状态记为 `insufficient`，Runtime 记录的是复核动作完成。

问题的 `criterion` 定位第几项标准，`claim` 定位本版第几条主张，遗漏用零。要求改写或补证且没有引文时，`anchor` 必须指向一段标准或主张的原文，或计划内的工具名。锚点存在仍不能证明建议有帮助。新一版语义审查不沿用旧主张编号的意见。查空时保留上次缺口及最近两批成功读取的参数，较早批次只有名称、结果和引用。

## 哪些状态会改变

`WorkingMemory.request → Dispatcher._send → inspect_receipt → apply_result → review.submit / decide`。每个模型请求都走同一组资源、预留、计量、租约和回执。模型回执先持久化，应用后消费一次。任务、尝试、候选、材料版本、实际工作区和前置结果一起确定 `Round.target`。只有当前目标能接收该调用的意见。反馈写入当前检查点，重启按原调用核实，不能根据 Trace 决定重发。

|模型意见|程序处理|
|---|---|
|PASS|通过全部硬检查才受理，原候选声明资料不足时依然保留不足状态。无进展时没有可批准的候选|
|NEED_REVISION|把问题、理由和修改建议交回 Executor，可直接重写|
|NEED_MORE_EVIDENCE|局部可申请已有工具。汇总层不发工具请求，转交应用缺口|
|WAIT、REJECT|保留待补条件或拒绝依据，结束本次任务，不自动唤醒|

`Round.disposition` 另记 `REPEATED`、`LIMIT`、`OUTSIDE_PLAN` 或 `NO_PROGRESS`。`UNANCHORED` 表示意见缺少可定位依据。`UNCHANGED` 表示原样重交且没有新材料或硬检查变化，拒绝再次抽取模型意见。无进展时最多一次介入，默认第二轮连续没有新材料时触发。第三次仍无进展会停止。振荡等硬停止优先。每任务最多两次局部修订，汇总最多两次审查。同一标准和同类反馈只给一次尝试，换措辞不能续期。跨类改写仍受总量约束。

`get_status` 和固定名称的 `runtime.step_review`、`runtime.stalled_review`、`runtime.global_review` Span 只提供操作信息。授权的 `get_reviews` 重验后返回分任务的审查历史，包括失败前的意见。`get_history` 中局部通过可见，不代表可发布。`get_proposal` 仅返回全局完成的版本化候选、引用及版本。应用仍须绑定原档案、生成 [ProgramProposal](RESEARCH.md)、执行人工审批和乐观版本检查。凭证、原文和意见不得抄入普通日志。

查空审查若展示旧稿，主张编号和原文锚点都指向该稿。没有旧稿时只能填写零。工具名锚点按作答时实际可用的能力核实。审查记录随原检查点保存，正式接入的策略标识为 `critic/3`。未启用策略的 Phase 5C 旧检查点可按原入口恢复。未发布的 `critic/1`、`critic/2` 开发快照没有迁移，若运行过这两个工程草案，应在各自归档结清回执。

## 可验证的边界

在仓库根目录使用 Python 3.12 和 uv。以下两行仅用替身与进程内存储。

```sh
uv sync --locked
uv run --locked pytest -q tests/test_critic.py tests/test_runtime_adapters.py
```

[双会话强杀](../tests/mysql_critic_recovery.py)与[合成研究四版回读](../tests/mysql_critic_loop.py)由现有隔离 MySQL 入口执行，包含真实子进程退出、竞争写与回执核对。合成应用用目标假设的新评估决定支持或削弱，有新增反证时禁止调高评价。相同文字只修改主张类型不能改变假设方向。该判断限此夹具，通用层没有研究立场。模型与人类点击为脚本模拟。见[实现决策](adr/0015-critic.md)。这不验证真实模型的判断正确率、跨主机调度或生产写入。
