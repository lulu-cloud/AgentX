# 从“盈利承压”到“毛利改善但回款存疑”

## 先运行

在 AgentX 根目录使用 Python 3.12 和 uv。命令只使用虚构的青岚包装、预设回答和内存 SQLite。退出自动清理。首次同步依赖以后可以断网运行。

```sh
uv sync --locked
uv run --locked --offline python -m agentx.research demo
```

先看 `orders`。经销商在补库，订单有折价。这条证据可以支持需求复苏的 H1，同时反对盈利改善的 H2。程序把这些关系写成可回查的评估，档案 v1 留下“毛利率是否改善”和“终端动销如何”两个问题。

下一期有四条新材料。毛利改善削弱了让利一直拖累盈利的说法，经营现金流走弱又带来疑点。打开 v2 能看到 H2 从“受到挑战”改为“待验证”，旧订单与 H2 的评估由反对 v1 变成未知 v2。提案把毛利问题移出待查清单，终端动销问题原样保留，新增了期后回款问题。最后重投同一请求，仍是两版、八条证据。这里的语义答案是可复现的离线样例，真实模型需要另行实测。

读到“本次提案移出待查清单的问题”时，请对照原题和解释逐项核实。档案的 `resolved` 记录提案移出了哪些问题。程序能核对问题身份和新增依据，复合问题的每个部分是否都已回答，仍需人工判断。

## 旧引用如何保住原意

```mermaid
flowchart LR
    P[按序授权原计划] --> H[核对 Evidence 历史前缀]
    H --> C[上一版与有效评估]
    C --> M[一次模型提案]
    C --> B[普通程序提案]
    M --> V[核验引用与变化]
    B --> V
    V --> S[短事务追加快照]
    S --> R[新事务读回]
```

[Research.update](../src/agentx/research/service.py) 调用 `read → Inputs.load → Journal.history`。查询 v1 时只读取第一批。每批使用自己的原计划，不能把后来的有限召回清单当作先前全部材料的授权。更新时 `Context.data` 把旧观点、未解问题、待验证假设和可用评估交给 [UPDATE](../src/agentx/research/model.py)。`Session.complete` 只接收符合 Schema 的单个对象。

[Context.resolve](../src/agentx/research/context.py) 对评估按历史顺序编号，后续复评占用新号，失效号留空。下面是实际判断的删节。

```python
if (
    len(ids) != len(set(ids))
    or not set(ids) <= self.assessments.keys()
    or (new and self.fresh.isdisjoint(ids))
):
    raise Rejected("missing or stale assessment")
```

旧版本引用在原档案中仍可查，不能借旧编号选择最新判断。要求新依据时，至少一个引用必须属于本批。[apply](../src/agentx/research/reduce.py) 再检查各假设的方向、问题身份和修订关系。模型不能提供研究号、归档版本或外部写入动作。信息不足时保留旧观点并要求未解问题。依据存在不等于语义成立，仍需人工复核模型解释。

`research_calls` 先记录调用意图，返回后保存回执与通过验证的提案。业务提交只追加 `research_versions` 一行。它类似带唯一索引的版本快照，旧行始终保留。每次回读用当时的证据前缀再算一次，核对快照和前任摘要。取舍、冲突与回退规则见 [ADR 0009](adr/0009-research-state.md)。

### 为什么程序提案要绑定原上下文

首审复现了一个编号碰撞。青岚包装的库存与秋月物流的研发费用在不同档案中都可能叫 A1。仅检查提交处存在 A1，会把原来写给青岚包装的观点挂到另一家公司的数据上。现在普通程序在生成提案时就调用 `ctx.bind(proposal)`，把档案、批次、上版和实际输入的摘要放入 `ProgramProposal`。其中包含别名到具体评估的映射。提交前先重验，异档案、错版本或裸提案均不会占用请求。绑定检测错配，原件授权仍须单独复验。

模型调用始终由服务持有当次上下文，输出 Schema 不含程序绑定字段。若某批只有撤回或待复查事件，模型和展示只收到经过授权的目标、动作和关联 ID，内部备注及撤回原句不随事件发出。旧观点可以保留，依据变化必须可见。参见[定向反例](../tests/test_research.py)。

## 获准后操作隔离档案

真实路径要求本机 `127.0.0.1` 的 `agentx_round06`，环境变量见[配置模板](../.env.example)。迁移账号在隔离库运行 `uv run --locked python -m alembic upgrade head`。应用使用独立非 root 账号，旧四张 Evidence 表只需 SELECT，新两张表按表 SELECT 和 INSERT。禁止迁移账号进入模型进程。命令不会自动导入证据、找材料或读取其他数据库。

以下参数来自已获授权的本机操作环境。P1、P2 是各批原始计划绝对路径，ROOT 是本轮唯一的私有绝对目录，CODEX 为受信执行文件绝对路径，MODEL 为已批准模型。计划引用的原包和所有摘要必须与原件一致。只有 create 和 update 可能调用订阅模型，须单独获得授权。普通查看直接从 show、history、diff 开始。

```sh
agentx_round06_research() { uv run --locked --offline python -m agentx.research "$@" --confirm-local-mysql; }
# 首批已单独装入后
agentx_round06_research preview --plan "$P1"
agentx_round06_research create --plan "$P1" --root "$ROOT" --codex "$CODEX" --model "$MODEL" --confirm-codex
agentx_round06_research show --plan "$P1"
# 验证 v1 后再装入下一批
agentx_round06_research preview --plan "$P1" --plan "$P2"
agentx_round06_research update --plan "$P1" --plan "$P2" --root "$ROOT" --codex "$CODEX" --model "$MODEL" --confirm-codex
agentx_round06_research show --plan "$P1" --plan "$P2" --version 1
agentx_round06_research history --plan "$P1" --plan "$P2"
agentx_round06_research diff --plan "$P1" --plan "$P2"
agentx_round06_research show --plan "$P1" --plan "$P2" --json
```

preview 核对材料、可用评估及待发输入指纹，无模型和业务写入。show 显示给定计划前缀对应的版本，history 列出该前缀中的历次判断，diff 比较末两版。history 在原数组旁按版本顺序给出 `reconstructions`，与各版 `as_of` 对读。diff 同时给出上版 `previous_reconstruction` 和当前 `reconstruction`。星号表示被本次提案引用。JSON 的 `state`、`assessments`、`sources` 可一路回查假设、评估版本、原句或观测、页位、快照及质量。输出仅供有权查看原材料的人使用。事后重建的截止日与读包时点分开，不能用作严格历史回测。

### 丢了响应时看什么

- 使用独立连接按原研究号、运行号、版本核对 `research_versions`。相同命令命中原提交时只复用回执。没有回执且已有占位时必须停下核对。只有权威确认事务未提交并保有 `ready` 时，才允许在原命令加 `--confirm-rollback` 重验原提案。该开关表达人工确认，程序不会自行推断。调用代码只接受布尔值，字符串 `"false"` 会被拒绝。恢复时程序提案还须与原始提案逐项相同，重读时从原上下文和暂存内容重新计算请求摘要。
- 每个命令至多发一次请求。只有上一条回执明确计量且终态为结构错误或业务拒绝，才允许在原命令显式指定下个序号，如 `--attempt 2`。若请求、权限、预算或提交状态不明，保持暂停。所有真实尝试共用同一目录的八个名额，失败也占用。操作人不能通过换目录重置名额。无法据此核算服务内部重试或定价。
- `calls/NNN/request.json` 保存实际指令、输入和 Schema，成功解析后 `response.json` 保存最终文本与可得用量。`runs/NNN` 下保存状态、受控日志和 Trace。私有归档和数据库不进入 Git。Trace 无权代表提交、计费或恢复结论。
- [离线状态测试](../tests/test_research.py)、[模拟 CLI 测试](../tests/test_research_cli.py)和[隔离 MySQL 测试](../tests/mysql_integration.py)分别覆盖重读、撤权、历史冲突、失败恢复、进程输入、迁移与最小权限。离线通过不代表真实模型或数据库通过。

## 阅读顺序

1. [demo.py](../src/agentx/research/demo.py) 的 `demo`，分清哪一段在预置合成材料。
2. [context.py](../src/agentx/research/context.py) 的 `authorize` 和 `resolve`，看各版许可和评估如何绑定。
3. [model.py](../src/agentx/research/model.py) 的 `Proposal` 与 `Snapshot`，比较模型可以建议什么、哪些字段只能由程序生成。
4. [reduce.py](../src/agentx/research/reduce.py) 的 `apply`，跟随问题和假设跨版本变化。
5. [service.py](../src/agentx/research/service.py) 的 `update`、`_append` 和 `read`，找出模型等待的事务边界、唯一键冲突和读回校验。
