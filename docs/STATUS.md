# AgentX 当前进度 · 2026-12-26

**两轮成果均已由负责人验收。当前只授权第三轮 Phase 2 Evidence。** 上一轮最终归档 [1e86e36a018892111c0e05660de0aea36c0d6b5a](https://github.com/lulu-cloud/AgentX/commit/1e86e36a018892111c0e05660de0aea36c0d6b5a) 的独立复审和[负责人补充评审](reviews/phase-01.5.md) 均为 PASS。未进入 Phase 3。

## 第三轮独立评审与修复

[首审](reviews/phase-02.md)针对 [e1df462364f1278c8d860c881e1ff28bbc67a99c](https://github.com/lulu-cloud/AgentX/commit/e1df462364f1278c8d860c881e1ff28bbc67a99c) 给出 CHANGES_REQUESTED，P0 为 0，P1 为 2，P2 为 4。[首审提交 CI](https://github.com/lulu-cloud/AgentX/actions/runs/51814944892/job/160188348962)通过 237 项离线测试及 MySQL 8.4.13 的 16 项集成。

**独立复审 PASS 仅覆盖实现提交 [56527de7d365ca494895a45f63ff35bb9a7993ea](https://github.com/lulu-cloud/AgentX/commit/56527de7d365ca494895a45f63ff35bb9a7993ea)。** [复审记录](reviews/phase-02.md)确认首审 2 项 P1、4 项 P2 全部关闭，新增 P0、P1、P2 均为 0。[该提交 CI](https://github.com/lulu-cloud/AgentX/actions/runs/51816372975/job/160192919270) 通过 Ruff 两项检查、274 项离线测试及 MySQL 8.4.13 的 17 项集成。当前归档提交仍须独立复核，第三轮等待负责人验收。

异常模型回执不再污染业务历史，复核范围覆盖最新评估实际读过的材料，同批待处理事件也体现在旧判断中。整组输入都视为可能的依据，可能多提示复查。另修正空指标输入、未采纳转载展开、互相矛盾的 HTTP 完成状态和未采纳时的业务分类。独立 Reviewer 在本地使用内存库，开发方与总协调另各自在临时 MySQL 空库验证。未调用真实模型。

## 第三轮首审提交的交付与开发自测

1. [青岚包装演示](EVIDENCE.md)按需取段，核对原文、主体、时间、质量和权限。库存指标直接登记，明确同源的转载只评估一次。第二次研究取回选中的历史证据，保留正反关系、重评版本、冲突和待查问题。默认 Fake 最终 8 条证据、20 条评估。故意引用错误时，程序执行成功和业务拒绝能同时在 JSON、SDK Span 中看到。
2. [模型调用](../src/agentx/llm.py)加入上下文和单请求预算、用量、有限修正、超时和取消。锁定 httpx 用于 [Responses 传输](../src/agentx/openai_responses.py)，aiosqlite 仅用于临时演示和测试。真实适配通过无网络的 HTTP 替身运行两套提示词，测试接受与 Fake 不同的观点。没有调用付费模型，输出效果、账号兼容性和真实费用未验证。
3. [四份样例](../tests/test_datax_sample.py)取自 [DataX 56dfaa61e1d21191129e311a91e4a9bd8c8c8dbf](https://github.com/lulu-cloud/DataX/tree/56dfaa61e1d21191129e311a91e4a9bd8c8c8dbf/examples/v1)，为 `synthetic.v1`、`research.draft.1`。在未安装 DataX 的独立环境检查原始文件摘要、旧引用 20、新指标最后输入 21、时间边界、授权、旧结论、重复变更、缺段和不兼容版本。仅验证固定投影，不覆盖其他导出或真实联调。
4. [迁移 0002](../migrations/versions/0002_evidence.py)增加四张 MySQL 追加表。应用按表 SELECT、INSERT，禁止操作迁移元数据或修改历史。真实 MySQL 8.4.13 临时空库通过 16 项集成。用独立回环端口、随机凭据和隔离副本，运行后实例退出且库已删除。空库升降再升，非空拒绝降级。跨连接重读、同键四种竞争、事务回滚和 COMMIT 回应丢失均有覆盖。本地未运行 Docker，CI 使用原有本机隔离检查。
5. Python 3.12.13、uv 0.11.32。Ruff 检查、格式检查、237 项离线测试通过。开发期间曾有一次旧观测测试在 80 毫秒时限内没有收到清理完成信号，随后同一版连续三轮全套通过。保留原有时限和断言。慢清理超过预算的限制仍在。实际提交的独立评审及 CI 结论另按 SHA 留档。

### 实现阶段发现和修正

- 负责人补充 P2-01 已在第二轮基线复现。新增操作与有限分类，不再把错误引用误读为程序故障。模型拒答或截断仍可能计费，现保留有效响应模型及用量，拒绝把布尔值当成总 token 数。
- 开发及协调复测发现，纯指标与模型路径使用同一运行号并发时，败方调用记录会污染已提交历史。现在两条路径先争同一个唯一键，外发前占用，纯指标路径则与业务事务同进退。测试强制两种先后顺序并重开历史。
- 同一来源位置的两个修订同时提交可能都成为当前依据。现于模型调用前拒绝，要求分批显式更正。遇到夏令时折返，先固定各自 UTC 偏移量再比较，避免把后一小时的材料当作已经可见。
- 仅检查 MA5 已登记会把未处理的变更误认为已经消费。现要求新指标与对应的 change_id 复核事件在同一批有记录，否则停止并请求重新对齐。

### 评审重点及未验证范围

请重点检查来源及权限复验、提取和评估两条真实调用路径、引用约束、冲突与历史重放、预算及失败回执、应用权限与竞态。当前为短档案、受信适配器、固定假设及许可合成片段。未实现真实数据授权与清除流程、通用数据接入、完整档案、Research Monitor、Memory、Planner、Critic、Runtime 或 Evaluation。生产部署、共机容量、真实计费和模型效果需另行批准。长期分工和按需阅读已在 [ADR 0007](adr/0007-continuous-research.md) 与[路线图](ROADMAP.md)记录。

## 既往阶段

|阶段|状态与依据|
|---|---|
|Phase 0|[1606fd23c27454f84390060a4a697b480070ff46](reviews/phase-00.md) 已通过独立 Review，PASS_WITH_COMMENTS，无 P0|
|Phase 0.1|[e09b694588cab56ce38d7bf143714a112062f8ac](reviews/phase-00.1.md) GPT 独立架构 Review 通过，无新增 P0、P1。负责人确认 ADR 0002 并授权 Phase 1|
|Phase 1|[be3b706e81aa9f2c8ef307b12eef02fc95081e61](reviews/phase-01.md) 外部 GPT 独立 Review 获 PASS_WITH_COMMENTS。按 [ADR 0003](adr/0003-persistence.md) 实现连接池、事务、空迁移与隔离测试|
|第一轮架构修订|[6b87792ad4f84e07b6751bb1356df8646a4fc43e](reviews/phase-01-datax.md) 独立 Review 获 PASS，无新增 P0、P1、P2。按负责人确认的 [ADR 0004](adr/0004-datax-evidence.md) 更新架构图、消费约束、开发规范与验收路线。没有修改代码、测试、迁移、依赖或 CI|
|第一轮验收|[2bc472b1de21bbbefaa2263c14107b0cc84d9092](https://github.com/lulu-cloud/AgentX/commit/2bc472b1de21bbbefaa2263c14107b0cc84d9092) 归档后独立复审 PASS。负责人确认已阅读、理解并正式验收，授权本轮 Phase 1.5|
|Phase 1.5|按 [ADR 0005](adr/0005-observability.md) 实现 JSON 日志和 OpenTelemetry 调用链，新增[合成 Demo](../src/agentx/demo.py)、有界内存导出、关闭与隔离测试。[07aefdddde3da88d996ca755562a9c421188cda3](reviews/phase-01.5.md) 首轮 P1 一项、P2 两项。[e6cab4a7a42ef1500244ac4661628a898212aba6](reviews/phase-01.5.md) 第一次复审新增 P1-02。[64fca8df17e555b6fe2e8ca0d66fc9b8628db357](reviews/phase-01.5.md) 第二次复审新增 P1-03。第三次复审 PASS，无新增 P0、P1、P2，无阻断项|

## 第二轮实现与验证（历史记录）

- [README](../README.md) 提供单命令 Demo 和最小接入。默认输入 8 和 12，合成校验得到 20，输出 12 行 JSON。主树从 11 个真实 SDK Span 还原，任务 11 重试、12 并发、13 超时、14 取消。独立探针导出失败一次，业务结果仍为 ok。更换输入、恢复导出、提高日志阈值和关闭观测均有可运行对照。
- Python 3.12 与 uv 0.11.32。新增 OpenTelemetry API、SDK 1.46.2，语义约定包由 SDK 引入。uv 的非编辑构建缓存纳入模块源码和 README。首轮实现自测通过锁定安装、Ruff 检查、格式检查和 56 项本地测试，包含原有持久化单测。隔离副本离线非编辑安装后同样通过。移除开发依赖后核对各模块与源码一致，安装环境无 DataX。用 Python 审计钩子阻止网络及外部子进程，给定合成 OTLP 环境变量仍能完成 Demo，未触发阻止。
- 开发与协调复测发现，调用方在导出等待时取消关闭，原实现可能遗留等待 shutdown 的任务。首轮实现以 finally 处理，此次改为在原截止内等待，清理后重新抛出调用方取消。回归覆盖 40 毫秒预算、双重阻塞及任务和线程回收。拒绝同步导出器。第三方协程若吞掉取消，关闭仅能停止等待，该协程仍可能存活至自行退出。
- [P2-09](reviews/phase-01.md) 已增加显式本机隔离确认、Context 元数据与环境覆盖核验、默认 Unix 套接字限制，并将所有命令锁定该端点。16 项替身测试覆盖拒绝和正常调用路径。本机未安装 Docker，未连接 MySQL。[首轮实现 CI](https://github.com/lulu-cloud/AgentX/actions/runs/51740090484/job/159948732210) 通过 56 项测试和原有 8 项 MySQL 8.4.13 集成测试。
- [本阶段独立评审](reviews/phase-01.5.md)另发现慢 shutdown 的异步清理可能被二次取消，以及并行关闭提前返回。修复为在总预算内提早请求取消、等待异步清理，并发调用者共享同一个完成信号。另补导出器自取消、提前进入关闭的超时保护。[第一次修复 CI](https://github.com/lulu-cloud/AgentX/actions/runs/51740804102/job/159951017873) 通过 62 项测试和 8 项 MySQL 集成测试。OTel SDK 1.46.2 仍会按 Provider 注册弱引用 fork 回调，每个事件循环应复用一个长期实例。后续升级 SDK 时复核。
- 第一次独立复审已复验 P1-01 和 P2-01，另发现单次导出超时与关闭排空可能连续两次取消，导致导出器已关闭但单个请求持有的锁未释放（P1-02）。已改为每次请求只设一个定时器，按较早截止取消，保留异步清理机会。[第二次修复 CI](https://github.com/lulu-cloud/AgentX/actions/runs/51741573199/job/159953464817) 通过 71 项测试和 8 项 MySQL 集成测试。
- 第二次独立复审已复验 P1-02，另发现导出器自取消后立即返回或抛错会使取消信号打断关闭（P1-03）。已在请求结束时增加一次异步调度，让取消在关闭前送达。第三次独立复审确认 P1-01、P1-02、P1-03 与 P2-01 全部通过。80 次自取消复测均解锁，业务结果为 42，无遗留任务。[第三次修复 CI](https://github.com/lulu-cloud/AgentX/actions/runs/51742173740/job/159955392975) 通过 78 项测试和 8 项 MySQL 8.4.13 集成测试。
- 当前日志流限受信快速本地写入，异步适配器需受信、非阻塞并响应取消。单次让出事件循环不能隔离未来任意取消，超过预算的清理仍可能存活。未部署观测后端、接通 OTLP 或建设 Metrics 平台。未调用真实模型，未实现后续业务模块或评测项目。

## 第二轮结束时的设计与未验证事项

- 股票研究优先经应用层只读适配器使用 DataX。Evidence 记录实际研究引用、用途、采信和影响，Research State 独占档案写入。通用 Runtime、Planner 和 Memory 不依赖具体数据平台或股票业务模型。V2 独立运行。
- [路线图](ROADMAP.md)区分未安装 DataX 时的 Fake Provider、DataX Phase 2 提供的合成样例独立验证，以及 DataX Phase 8 提供方验收与 AgentX Phase 9 真实接入。这些验证均未执行。契约字段、传输格式、授权范围、片段留存和导出条件尚未确定。
- [Phase 1 评审意见](reviews/phase-01.md)分阶段验收。P1-07 按业务表授权，P2-08 处理 COMMIT 结果未知，P2-10 提高 CI 镜像可复现性。P2-11 已在合成环境覆盖嵌套参数、异常链与导出，真实工具和完整导出仍须在 Phase 5、8 复验。P2-05、P2-06、P2-07 继续分别在 Phase 5、4、8 验收。

## Phase 1 历史验证

以下是原 Phase 1 基线的非编辑安装实测，耗时不含初始化。当时本机没有 Docker，使用临时 MySQL 8.4.10 实例和随机回环端口，测试后关闭并清理。CI 另用 Docker 验证。第一轮文档修订未在本机运行 MySQL 集成脚本。

|检查|结果|
|---|---|
|Ruff、单元测试|静态与格式检查通过，13 项通过，0.16 秒|
|真实 MySQL|8 项通过，1.98 秒。空库 → 0001 → base → 0001，只保留 alembic_version|
|失败与资源回收|拒绝错误登录（1045）、越权建表和删除版本记录（1142）。重复键（1062）触发整笔回滚。并发 Session 使用不同连接，池满、查询超时和任务取消后仍可用，异常退出后另一连接可取得原连接持有的锁|

首轮测试在事务内截获超时，退出时提交触发 PendingRollbackError。已改为让异常先退出事务，再在外层捕获，另测取消后的写入回滚。

## 第一轮架构修订历史验证

在未安装 DataX 的隔离副本中，Python 3.12.13 与 uv 0.11.32 离线执行锁定安装、Ruff 检查和格式检查，13 项现有单元测试通过。独立复验与 CI 依据见[架构修订评审记录](reviews/phase-01-datax.md)。

评审结论按各自 SHA 留档。第一轮结束时未验证业务迁移、生产权限、共机容量和 MySQL 放置。后续每一阶段均须另获负责人明确授权。
