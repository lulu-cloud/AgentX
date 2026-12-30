# AgentX

AgentX 是独立的智能体平台，首个应用是股票研究。它要能接着上一次研究继续工作，说明今天多了什么证据、哪些观点需要修改、哪些问题还没有答案。

举个例子。上次研究认为某公司利润增长可能来自一次性收益。新财报发布后，AgentX 应当找回这个疑问，核对利润构成，给出支持或反驳它的原文依据。缺少资料时，保留问题和下一次检查条件。

**Phase 2 已接入证据提取和评估。** 一条材料可以同时支持一种假设、反对另一种假设。下一季可以重新评估，保留旧判断及原始依据。[当前进度与评审状态](docs/STATUS.md)单列。第四轮增加[本机 Codex 与 DataX 冻结材料实验](docs/STUDY.md)。[独立评审与实测记录](docs/reviews/phase-02-study.md)说明 13 批研究的来源核对和模型解释限制。默认演示和 CI 仅用替身。Codex 实验与单独计费的 HTTP 适配器权限分开。

第五轮在 Phase 2 中增加[邻段、有限补读和历史证据选择](docs/READING.md)。[第五轮工程评审](docs/reviews/round-05.md)区分已提交结果、离线重验和仍保留的失败。运行 `uv run --locked --offline python tests/reading_walkthrough.py` 可以看到四段输入如何只产生一条证据。合成演示不会调用真实服务。

## 第十四轮 · 从用户问题到第一份任务图

[初始规划](docs/PLANNING.md)让路由模型处理普通对话、澄清、单任务或多任务请求。需要拆题时，规划模型提出调查目标、依赖和验收条件，宿主校验后自动或经人工批准。执行器沿用同一份预算，恢复时读取已批准的 V1。可运行[合成收货单测试](tests/test_planning_runtime.py)，参阅[版本设计](docs/adr/0017-initial-planning.md)和[两条独立评审线的反例与复验](docs/reviews/round-14.md)。旧固定图入口保留，执行中不能改图。合法计划仍可能耗尽工具额度，执行结果和建议次数要分开核对。

## 第十三轮 · 同一个草稿换一位审查者

[静态角色路由](docs/adr/0016-role-providers.md)固定每个角色的提供方，让执行、局部审查、全局审查和停滞处理沿用同一份运行预算。参阅[接入与受限传输](docs/CRITIC.md)和[工程复审与验证边界](docs/reviews/round-13.md)。默认演示和 CI 不启动外部模型，也不需要真实实验档案。

## 第十二轮 · 如何判断引用能否支持结论

[Phase 6 分层审查](docs/CRITIC.md)让固定计划里的任务提交有引用的主张。局部审查可建议补读或改写，汇总审查独立核对原始目标。资料不足和全局未通过的结果都能追查。参阅 [ADR 0015](docs/adr/0015-critic.md) 与[合成研究闭环](scripts/critic_lab/)。普通演示与 CI 只用替身，不读取真实模型配置。[工程复审和实测限制](docs/reviews/round-12.md)记录了一个风险，审查模型也可能要求把正确公式改错。

## 第十一轮 · 多会话与并发研究

[Phase 5C 接入](docs/SESSIONS.md)在应用层按会话排队。两段对话可以并行，每个普通问题分配独立的运行和预算。后台任务仍可绕过聊天入口。先运行 `uv sync --locked` 和 `uv run --locked pytest -q tests/test_sessions.py tests/test_resources.py`，再读[架构决策](docs/adr/0014-sessions.md)与[隔离冲突及恢复实验](scripts/session_lab/)。见[独立复审、真实并发与测量限制](docs/reviews/round-11.md)。两组真实实验已按单独授权完成，普通 CI 和示例不读取外部模型配置。

## 第十轮 · 进程被强制终止后，任务从哪一步继续

[Phase 5B 可靠入口](docs/RECOVERY.md)通过宿主注入的存储重新发现运行，接着处理已登记的调用、澄清与审批。同一份预留一直保留到能够核销。对外部执行结果没有把握时会停下来。先用 `uv sync --locked` 和 `uv run --no-sync pytest -q tests/test_reliable_runtime.py` 离线检查，再看[隔离 MySQL 与强杀实验](docs/RECOVERY.md#faults)。[架构取舍](docs/adr/0013-reliable-runtime.md)、[独立复审与故障实验范围](docs/reviews/round-10.md)和[当前进度](docs/STATUS.md)单列。没有新增真实模型或生产访问。

## 第九轮 · 谁来决定下一步，谁可以批准

[Phase 5A](docs/RUNTIME.md) 的进程内执行循环已接入模型、受控工具、共享预算和人机协同。先在仓库根目录执行 `uv sync --locked` 和 `uv run --no-sync python -m agentx.runtime_demo --mode interactive`。依次填写“收尾班”和 `y`，可观察澄清、单次确认、工具调用和引用。换成 `--mode change` 可以看到批准期间资料换版为何会拒绝执行。示例完全离线。

[架构取舍](docs/adr/0012-runtime.md) · [双模型实测与独立复审](docs/reviews/round-09.md) · [验收状态](docs/STATUS.md) · [可靠性分期](docs/ROADMAP.md#phase-5b)

## 第八轮 · 没写主题时，哪条记忆该排在前面

默认调用 `Memory.recall` 时，程序先检查范围、版本和来源，再用本地 BM25 为合规材料打分。只在两份材料中都出现的词，区分能力通常弱于指向其中一份的词。默认下限为 0.6，明确指定的主题和身份偏好另有规则。没有新增依赖、模型下载、常驻索引或后台服务。

读[检索实操](docs/MEMORY.md#ranking)可以亲自核对逐词得分、恢复原版排序。见[选型依据与损失](docs/adr/0011-memory-retrieval.md)和[评审记录](docs/reviews/round-08.md)。本机对照中混合方案能减少无关项，BM25 在研究类问题上落后。选择轻量默认值尚不能证明回答会改善。

在仓库根目录使用 Python 3.12，首次执行 `uv sync --locked` 后运行合成测试。测试只用进程内数据和临时 SQLite。

```sh
uv run --locked --offline pytest -qs tests/test_memory_retrieval.py tests/test_memory_ranking.py
```

## 第七轮 · 一次失误如何帮助下一次任务

[长期记忆](docs/MEMORY.md)可以从获准材料提炼经验，经审核按场景复用。看一份索引不完整的手册如何产生提醒，后来的一条反例又怎样改变它。用户偏好、经验与已有事实、研究和假设的版本引用共用检索入口。模型可建议遗忘，程序负责权限、版本和保护规则。

[第七轮工程评审与真实模型实验](docs/reviews/round-07.md)记录了八个反例及修复。三组对照确认经验送达，尚无证据证明回答因此改善。

在仓库根目录使用 Python 3.12，首次运行 `uv sync --locked` 后执行以下命令。输入是虚构手册与合成偏好，使用预设 Fake Model、模拟审核和临时 SQLite，不调用真实模型。

```sh
uv run --locked --offline python -m agentx.memory_demo
uv run --locked --offline pytest -qs tests/test_memory_retrieval.py
```

第一条展示 v1 候选到 v6 归档。撤权之前可查看 6 版历史，撤权后连旧正文也不可读。第二条核对不同用户、场景、版本和预算下的完整命中集合。[ADR 0010](docs/adr/0010-memory.md)解释为何提前接入一次模型提案。第九轮已接入任务内 Working Memory。后台治理、完整聊天与生产部署尚未实现。

## 第六轮 · 同一个研究问题如何继续

**Evidence 第一版完成，Phase 3A 轻量档案通过工程验证。** 在仓库根目录使用 Python 3.12。首次运行 `uv sync --locked` 后试试下面的合成示例，退出即清理。

```sh
uv run --locked --offline python -m agentx.research demo
```

观察旧订单对盈利改善的判断从反对变成未知，旧问题如何解决或保留。最后一次重复提交复用原回执。[研究档案操作与源码](docs/RESEARCH.md)说明怎样按权限重读原版、比较两版、检查未提交的请求。[第六轮独立评审与实测](docs/reviews/round-06.md)说明真实提案怎样延续上版，哪些判断仍需人工复核。

## 两次研究如何共用一套证据

在 AgentX 仓库根目录使用 Python 3.12 和 uv 0.11.32。安装锁定依赖后运行以下命令。默认 Fake Model 只读合成输入，使用临时 SQLite 内存库，不连接网络、Docker 或外部数据库。

```sh
uv sync --locked
uv run --locked --offline python -m agentx.evidence_demo
uv run --locked --offline python -m agentx.evidence_demo --wrong-quote --trace
```

先看青岚包装的 `orders`。一季报第 7 页第 3 段既有补库又有折价促销，模拟评估支持 H1 需求复苏、反对 H2 盈利改善。次季毛利率回升，H2 对应的判断追加 v2，改为无法确定。收入增长和经营现金流下降的冲突仍在。第二次请求重投后仍有 8 条证据、20 份历史评估。退出即清空内存库。

加 `--wrong-quote` 可以看到错误引用在首次校验时被拒绝，第二次核对通过后才登记。`--trace` 在标准错误输出受控 JSON，校验可以同时出现 `result=ok` 和 `business_decision=rejected`。修正后仍有一段缺少上文，首次有效提取和入档都标为 `mixed`。终端标准输出展示获准的虚构材料。

- [跟着一次业务执行读源码](docs/EVIDENCE.md)包含输入、实际 Prompt、JSON Schema、失败修正、数据库和另获付费授权后才可使用的 HTTP 入口。
- [DataX 四份合成样例回归](tests/test_datax_sample.py)使用固定提供方版本，单独验证旧价 20 与新指标输入 21。运行 `uv run --locked --offline pytest -q tests/test_datax_sample.py`，无需安装 DataX。
- [持续研究与按需阅读](docs/adr/0007-continuous-research.md)是后续架构。第一版档案见 [ADR 0009](docs/adr/0009-research-state.md)。当前支持受约束的初始规划和任务内按需读工具，未实现实时接入、监测、执行中重规划或交易能力。

## 一次模拟研究的日志和 Trace

在仓库根目录使用 Python 3.12 和 uv 0.11.32，首次运行需要安装锁定依赖。演示本身只使用内存、终端和合成输入，无需数据库、账户或其他项目。

```sh
uv run --locked python -m agentx.demo
```

默认将两个合成数字 8 和 12 交给两个并发的 Fake Tool，取得两个结果后求和、模拟模型调用并核验 20。每一步结束打印一行 JSON。随后按实际 Span 的父编号重建树，包含每步耗时。技术 ID 和耗时每次变化，业务编号固定。按以下顺序核对默认输出。

1. 找到 research.run 下的 load_context、query_data、calculate_metric、fake_model_call 和 validate_result。主树的 trace_id 相同，各步 span_id 独立。
2. query_data 下任务 11 的尝试 111 失败，尝试 112 的 retry_of 为 111。任务 12 的尝试 121 保持独立。可选探针 13 超时、14 被取消。五个子 Span 的 parent 均为 query_data 的 span_id。
3. 共 12 行 JSON，主树导出 11 个 Span。独立的 export_probe 业务结果为 ok，但导出器按设计抛错一次，末行 export_errors=1。不会自动重试导出。合成校验仍通过。程序退出后内存释放，没有样本库、日志文件或待清理服务。

```sh
uv run --locked python -m agentx.demo --left 15 --right 9 --timeout-ms 20 --healthy-export
AGENTX_LOG_LEVEL=ERROR uv run --locked python -m agentx.demo
AGENTX_OBSERVABILITY_ENABLED=false uv run --locked python -m agentx.demo
```

第一条应得到 24，超时等待约 20 毫秒，第二棵树可见，exported=12、export_errors=0。第二条只输出失败和超时两行 JSON，Trace 不受日志阈值影响。第三条保留合成校验与零值诊断摘要，不生成日志或 Trace。

## 最小接入

```python
import asyncio
from agentx.observability import MemoryExporter, Observability


async def example():
    sink = MemoryExporter()
    async with Observability(exporter=sink) as obs:
        with obs.span("research.run", research_id=7, run_id=21):
            with obs.span("query_data", task_id=2):
                await asyncio.sleep(0)
    print([span.name for span in sink.spans])


asyncio.run(example())
```

用 `uv run --locked python` 运行，在默认配置下按完成顺序打印 `['query_data', 'research.run']`。标准 JSON 日志默认写入 stderr，旧观测 Demo 显式改为 stdout。**由应用入口在每个事件循环中创建并复用一个长生命周期实例，不要每个任务新建。** 在支持 register_at_fork 的平台，当前 OTel SDK 1.46.2 每建一个 TracerProvider 都会注册一个进程级回调，关闭实例不会撤销该回调。先等业务任务结束，再关闭实例。重入使用相同实例，并发关闭共享同一次清理，关闭后新作用域无操作。超时控制应放在要观察的作用域内部，在作用域外处理异常。

[配置模板](.env.example)列出允许的环境变量。默认级别 INFO，队列 64 项，单次导出 250 毫秒，关闭总预算 1000 毫秒。未传 Exporter 时没有导出队列或后台任务。只有显式传入的非阻塞、可取消异步适配器可接收 Span。当前不含远程传输。禁止传入私密数据作为编号、操作或用量，新增操作需在代码白名单登记。详细约束见 [ADR 0005](docs/adr/0005-observability.md)。

按调用顺序读 [simulate](src/agentx/demo.py)、[Observability.span](src/agentx/observability.py)、[Tracing.start 与 finish](src/agentx/_tracing.py)、[Delivery.offer 与 close](src/agentx/_export.py)，再用[故障测试](tests/test_delivery.py)核对失败与清理。

## 本地验证

使用 Python 3.12 和 uv 0.11.32。在仓库根目录运行以下命令，单元测试无需 MySQL。

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

**MySQL 集成测试单独运行。** 仅当已确认受信主机的默认 Docker 套接字通向本机隔离测试 daemon 时，才可传入确认参数。无法确认、存在代理或远程转发时禁止运行。该命令与上面的 Demo 和单元测试无关。

```sh
uv run --locked python scripts/test_mysql.py --confirm-local-docker
```

针对 [P2-09](docs/reviews/phase-01.md)，脚本拒绝 Docker Context、Host、Config、证书路径和 TLS Verify 环境覆盖。只检查当前 Context 元数据，要求 default 和 unix:///var/run/docker.sock，拒绝末端软链接或非套接字。所有容器操作固定使用该端点。CI 在 GitHub 托管的一次性 Ubuntu 虚拟机上执行相同检查。自定义 Context 和 Docker Desktop 的链接端点可能被拒绝。

通过检查后，脚本新建一次性 `mysql:8.4` 容器，使用随机密码和本机回环端口，不读取现有数据库目标。一次性业务库升级到 0006。迁移账号另在空的 migration_trial 库验证升级、回退、再升级及拒绝非空回退。应用账号对 `runtime_runs` 有读、插入和指定的四列更新权。对 `interaction_sessions` 有读、插入和 active、digest、payload 三列更新权。原表只允许按表读取和追加四张证据表、两张研究表、两张记忆表及 `scratch.probe`，不能操作迁移元数据、改写历史或执行 DDL。另设隔离留存账号，只能在两张记忆表上执行指定清除所需的操作。脚本结束时删除容器及匿名卷。缺少 Docker 或 MySQL 启动失败会报错。

## 配置与事务

[配置模板](.env.example) 列出进程环境变量。默认日志级别为 `INFO`，不会自动加载 .env。数据库地址和凭据没有回退值。应用进程只给 `AGENTX_APP_*` 凭据，Alembic 进程只给 `AGENTX_MIGRATION_*` 凭据。数据库权限由 MySQL 授权控制，应用启动不会执行迁移。

[持久化模块](src/agentx/persistence.py) 中，`open_database(DatabaseSettings.from_env("app"))` 在异步上下文中提供 Session 工厂。每个并发任务单独使用 `async with sessions.begin()`，正常退出时提交，事务体抛错时回滚。**在事务外捕获超时和异常**，避免提交已失效的事务。先结束任务并归还 Session，再退出外层上下文关闭连接池。

发送 COMMIT 后断连不能推断为回滚。Evidence 用原研究号和运行号核对业务回执，已有调用但结果未确认时停止，见 [ADR 0006](docs/adr/0006-evidence.md)。轻量档案的处理方式见[恢复示例](docs/RESEARCH.md)。完整 Runtime 恢复仍按 [P2-08](docs/reviews/phase-01.md) 在后续阶段验收。

## 从哪里继续

1. 先看 [当前状态](docs/STATUS.md) 和 [协作约定](AGENTS.md)，确认当前阶段和 Review 结论。
2. 用 [架构设计](docs/ARCHITECTURE.md) 理解模块边界，用 [路线图](docs/ROADMAP.md) 确认验收条件。
3. 重要取舍记录在 [架构决策](docs/adr/README.md)。一次对话只处理一个约定阶段或模块，提交后交独立 Reviewer 检查。

AgentX 有自己的存储与运行环境。股票研究应用将优先通过只读适配器消费 DataX。V2 独立运行，历史数据仅可经授权作为源资产。两个应用的效果比较交给外部评估程序。本地安装和单元测试无需 DataX、V2 或 XWorkspace。
