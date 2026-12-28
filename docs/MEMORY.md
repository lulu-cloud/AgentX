# 下一份手册还值得翻附录吗？

[第七轮状态](STATUS.md) · [阶段边界](ROADMAP.md) · [ADR 0010](adr/0010-memory.md)

检索程序没在索引里找到接口，工程师后来在附录中找到了。处理另一份手册时，读者希望得到一条带条件的提醒。第一份手册的接口值只对那一版文档负责。可以跨任务复用的是查找方法。

## 亲自跑一次

在 AgentX 仓库根目录用 Python 3.12 和 uv。首次执行 `uv sync --locked` 安装锁定依赖。下面的命令只用虚构手册、预设 Fake Model 和临时 SQLite。模拟审核使用独立的 `simulation=True` 分区。无需模型登录、外部数据库或其他项目，退出自动释放内存库。

```sh
uv run --locked --offline python -m agentx.memory_demo
uv run --locked --offline pytest -qs tests/test_memory_retrieval.py
```

[示例输入](../src/agentx/memory_demo.py)中，第一份材料说附录有遗漏接口，第二份是有完整收录规则的封闭清单。观察以下变化。

|事件|数据库里能还原什么|同一任务默认看到什么|
|---|---|---|
|v1 提炼|建议、风险、适用条件和手册版本，状态 pending|无|
|v2 模拟批准|审核人、时间和已生效正文|索引未命中时补看附录|
|重投第一次提炼|返回原 v1 回执，未增加版本或模型调用|仍是 v2|
|v3 实际使用登记|使用次数和时间|还是原提醒|
|v4 反例|保留原手册和封闭清单两个版本引用，状态 conflict|无|
|v5 模拟修改后批准|新内容与反例，指向上版摘要|先核实目录覆盖范围，范围不明时再查附录|
|v6 手动评估|模型建议归档，程序检查允许自动执行|无。仍可获准查看 6 版历史|

最后撤回第一份手册授权，再查历史会拒绝。示例里的语义结论由替身预设，不能据此判断真实模型表现。检索测试逐次比较完整的期望结果集合和实际版本，漏召和多召都会失败。用时随机器变化。检索本身不调用模型。

## 把自己的应用接进来

受信入口根据当前已认证主体签发 `Access`，提供受限读者和逐次权限判断。禁止把客户端自报的角色、长期声明、材料授权或分区直接当作可信参数。应用应持有存储和来源适配器，只对外提供所需的操作。这里的程序接口不提供登录服务或数据库行级权限。

```python
# 组装片段。sessions 由 open_database 提供，obs 是本次事件循环的 Observability。
from agentx.memory import Access, Command, Memory, Query, Scope, Slot
from agentx.memory_sources import Note, Sources
from agentx.memory_sql import SQLStore

scope = Scope(user="example", app="chat", space="lab", grant="local", simulation=True)
access = Access(scope=scope, actor="example", role="owner")
note = Note(key="style", version=1, kind="declaration", text="日常回答请简明。")
sources = Sources(scope, notes=(note,))
memory = Memory(SQLStore(sessions), sources, obs, access)
slot = Slot(kind="identity", topic="详略")
ref = await sources.pin("note", "style", 1)
result = await memory.write(
    Command(
        key="confirm-1",
        expected=0,
        slot=slot,
        action="declare",
        refs=(ref,),
        reason="模拟用户明确要求保存",
    )
)
answer = await memory.recall(Query(scene="聊天", max_bytes=2048))
assert answer.hits[0].content.text == note.text
```

第二次声明改用新的材料键和请求键，场景写成 `Slot(kind="identity", topic="详略", scene="学习")`，该位置初始版本仍为 0。学习时专用偏好覆盖通用偏好，聊天时仍能取回简明要求。如果学习偏好不许外发，学习任务向模型请求这一主题时返回空，不会退回相反的通用偏好。同一位置更正要按现有版本提交新声明，撤销用 `invalidate`。临时要求标为 `temporary`，不能取得长期引用。历史修订见[完整聊天测试](../tests/test_memory_retrieval.py)。

`Scope` 的用户、应用、工作空间、授权和模拟标记共同组成分区。任何一项不同都不共享。动态撤权可用 `Sources(..., allowed=授权函数)`，函数收到 `Access`，必须明确返回 True。未提供时只适用于受信应用已核准的静态范围。显式提供的 `Note` 在每次重开时仍要按获准版本提供。未提供、改文、到期、撤回或不许外发都不能靠旧记录绕过。它适合授权复盘或虚构输入，不扫描聊天目录。

|角色或授权|可以决定什么|
|---|---|
|reader|只查可用知识|
|editor|另可提交提案、登记权威引用和确认使用|
|reviewer|另可看待审与历史、处理非保护经验，不能确认用户身份|
|owner|另可明确声明、更正和撤销身份、批准保护项。清除还需要专门数据库账号|
|model、automate|分别允许使用获授权的模型输入和执行低风险遗忘，默认均关。后者仅适用于未保护经验的降权或归档|

## 一次提炼如何提交

`Memory.write` 接收一份严格的 `Command`，请求键在一个分区内唯一。更新时给出读到的 `expected`。程序先校验角色、位置、版本和原始引用，再决定能否调用模型。普通提案用 `propose`，附上 `Content` 和 `refs`。模型操作另传 Provider。语义不确定时可以不提案。

|调用|模型可以提交什么|程序怎么处理|
|---|---|---|
|`extract`|类别、理由、风险，最多一条候选|只接受目标类别一致的经验或身份候选。无可保留内容时记 skip，不产生当前知识。旧主题重开不发送已归档正文|
|`consolidate`|比较生效经验与此次材料，区分完全重复、相近、补充、修正、矛盾、范围不同、取代、独立|重复、范围不同、独立保留原内容。其余修订保留新旧依据，暂停旧版召回，等人审核。不同范围可在新位置单独提案|
|`forget`|保持、降权、合并、修订、失效或归档及理由|检查保护标记与自动治理授权。不能执行的仅保存建议。没有后台调度或按年龄删除|

用 `await memory.pending()` 查待审和冲突。按当前版本提交 `approve` 或 `reject`，前者可带修改后的完整 `content`。明确冲突必须写出取舍后的内容。批准时所有者可设 `protect=True`。拒绝修订会恢复原有已审内容，拒绝首条候选则不产生可用知识。相同请求重复投递复用旧回执。不同请求的等价建议会追加审计版本，不会多召回一条。模型无法确认偏好、执行物理删除或把经验升级成事实。

[三个 Prompt 及校验](../src/agentx/memory/governance.py)和[输出结构](../src/agentx/memory/model.py)可直接阅读。提示词要求写明依据、反例、局限和误用风险。程序能核查引用身份与字段，不能证明语义正确。用户主动审核或模拟审核仍要看内容。模拟标记贯穿存储和结果，不可转成真实确认。

## 研究任务怎样用同一接口

应用用 `Sources(scope, Research(sessions, obs), studies=(inputs,))` 注入完整的按批授权读取器。`Inputs` 的构造与[第六轮](RESEARCH.md)一致。应用明确选择要复用的对象。以下为合成档案 74 的接口对照，[完整测试](../tests/memory_checks.py)还检查了单连接模型等待和旧授权撤回。

|调用 `await sources.pin(...)` 的实参|版本含义与输出|
|---|---|
|`"factual", "74:inventory", 1`|第 1 批登记的结构化事实。展开时看原值、单位、来源修订和定位。未核验段落不接受为事实|
|`"research", "74", 2`|档案 v2 的观点、变化理由、已答与待查问题、条件和关联依据|
|`"hypothesis", "74:H2", 1`|档案 v1 当时的假设、状态和引用版本。被替代、已关闭或旧档案中的假设只能在授权历史中查看|
|`"hypothesis", "74:H2", 1, retrospective=True`|用于历史复盘的来源，同时绑定最新档案头。可用于提炼经验，禁止用作权威引用登记|

前三种引用由 `action="register"` 登记，槽位的类型必须匹配。指定主体必须是原件或档案中的确切对象。新证据更正或假设修订换了对象编号时，还须有原业务模块记录的取代关系。三类权威正文只在查询或模型输入中临时展开。假设仍为待验证判断，受挑战时保留状态与反例。原档案未分别记录的逐条验证或失效条件不能由 Memory 补造。

[应用适配器](../src/agentx/memory_sources.py)调用 `Research.read` 重新验批次、原件、质量、已有事件、引用和重建窗口。仅传一份旧计划时，不能知道数据库是否已有下一批撤回事件。因此再核对完整的证据及档案摘要序列，并在写入与读取返回前共享锁复核。遇到缺版或失效停止。只有记忆表可写。事后重建的价格、观点和假设依然带有原来的解释限制。

## 查询给未来调用方什么

`await memory.recall(Query(...))` 从当前分区重建一次请求内的最新版索引。按 `kinds`、`topics`、`scene`、`subject`、时间和来源筛选。主题精确匹配，问题用英文词或相邻两个汉字匹配。条件更具体、匹配词更多的条目优先，降权项靠后。同一身份偏好有多个同等优先级的适用范围时全部保留在排除清单。没有跨主题自动搜索同义词的能力，改写问题可能漏召。

- `hits` 给出内容或现场展开的引用、版本、来源、模拟标记和召回理由。`excluded` 说明权限、过期、状态、范围或预算原因。来源无权时只返回原因，不给原标识或正文。
- `limit`、`per_kind`、`max_bytes` 约束整条结果。`context` 是所选条目的紧凑 JSON 数组，`bytes` 包含括号、逗号、理由和引用的 UTF-8 长度。放不下就跳过整条。要给模型用，单独指定 `share=True`，外发前仍须复核授权。使用后按召回版本显式提交 `use`。仅命中不算实际使用。
- 默认不把旧版本当作当前知识，指定过去时间也不会恢复今天已过期的条目。授权复盘可设 `historical=True` 和 `as_of`，显式标记历史结果，不允许在这个模式下请求模型分享。完整审核沿 `history(slot)` 核对。
- 本版只给预算内候选。未来 Runtime 通过应用层使用上述接口。完整上下文、工作记忆、检查点、工具循环和执行策略不在本轮。任务结束后可提案，禁止整批复制运行记录。

<a id="retention"></a>

## 故障和留存如何处理

`memory_events` 的主键为分区、位置和版本，分区内请求键唯一。每条存入原因、动作、发起人、建议者、决策者、版本、前版摘要、输入来源、生效依据及状态。三类业务引用不存原文。每次重读校验摘要和版本连续性，索引不另外保存。代价是读和审核会反复校验一个小分区。无权读取某版输入时，整个历史接口拒绝展示。

`memory_calls` 以分区、操作和阶段作为主键，保存位置标记、调用意图和回执。程序提交也争用同一意图键。模型只调用一次 `Session.complete`，先提交意图，释放连接，再等待回答。单次输入上限 96,000 字节，输出预算 6,000 Token，超时 180 秒。请求绑定原提案、前版、主体授权、真实输入投影、模型配置、Prompt 和 Schema。模型用量或实际模型名缺失时保持未知。受控 Trace 只记操作、编号、耗时与用量。模型原话和业务内容禁止进入 Trace。

断线后先从独立连接按原键检查 `await memory.call(key)` 和 `await memory.history(slot)`。已提交的请求用相同命令取回原回执，检查 `duplicate`，当前知识仍须重新查询。只有意图或未知回执时暂停核对。已有通过校验的模型建议且已确认业务事务回滚，才可对原请求和原 Provider 显式传 `confirmed_rollback=True`，复验并复用建议。没有自动重试。过期版本、身份变化、换材料或混用请求键均拒绝。程序路径只有一次本地事务。

应用库账号对两张新表只需 SELECT、INSERT。认知归档仍保留获准历史。权限撤回立即阻止通过本接口继续展示。若授权要求清除，用受信入口、明确的所有者身份和专门留存凭据，在同一分区调用 `await memory.erase(slot, confirmed=True)`。留存账号仅对事件表有 SELECT、DELETE，对调用表另有 INSERT。事务清掉指定位置所有内容和调用，保留无正文的摘要标记拒绝迟到提交。此位置不得复写。其他位置、外部留档和备份需分别按授权处理。该入口不会修改 Evidence 或 Research State。

本轮专用 `MemoryCLI` 继承原 Codex 隔离策略，同一过程所有实验共用单个受控私有目录，最多 16 个调用名额。失败也占用，不能换目录绕过。CLI 自身归档须另获保留与外发许可。示例和 CI 不实例化真实 CLI。生产接入、权限服务、全局预算和长期留存调度均未启用。
