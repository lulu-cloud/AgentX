# AgentX 当前进度 · 2026-12-25

**Phase 1 持久化基础设施与本轮 DataX 接入架构分别通过独立 Review。本轮仅修订文档，等待负责人验收。Phase 1.5 Observability 和 Phase 2 Evidence 均未启动。**

|阶段|状态与依据|
|---|---|
|Phase 0|[1606fd23c27454f84390060a4a697b480070ff46](reviews/phase-00.md) 已通过独立 Review，PASS_WITH_COMMENTS，无 P0|
|Phase 0.1|[e09b694588cab56ce38d7bf143714a112062f8ac](reviews/phase-00.1.md) GPT 独立架构 Review 通过，无新增 P0、P1。负责人确认 ADR 0002 并授权 Phase 1|
|Phase 1|[be3b706e81aa9f2c8ef307b12eef02fc95081e61](reviews/phase-01.md) 外部 GPT 独立 Review 获 PASS_WITH_COMMENTS。按 [ADR 0003](adr/0003-persistence.md) 实现连接池、事务、空迁移与隔离测试|
|本轮架构修订|[6b87792ad4f84e07b6751bb1356df8646a4fc43e](reviews/phase-01-datax.md) 独立 Review 获 PASS，无新增 P0、P1、P2。按负责人确认的 [ADR 0004](adr/0004-datax-evidence.md) 更新架构图、消费约束、开发规范与验收路线。没有修改代码、测试、迁移、依赖或 CI|

## 本轮设计与未验证事项

- 股票研究优先经应用层只读适配器使用 DataX。Evidence 记录实际研究引用、用途、采信和影响，Research State 独占档案写入。通用 Runtime、Planner 和 Memory 不依赖具体数据平台或股票业务模型。V2 独立运行。
- [路线图](ROADMAP.md)区分未安装 DataX 时的 Fake Provider、DataX Phase 2 提供的合成样例独立验证，以及 DataX Phase 8 提供方验收与 AgentX Phase 9 真实接入。这些验证均未执行。契约字段、传输格式、授权范围、片段留存和导出条件尚未确定。
- [Phase 1 评审意见](reviews/phase-01.md)仍待验收。P1-07 按业务表授权，P2-08 处理 COMMIT 结果未知，P2-09 在下次使用集成脚本前解决 Docker Context 风险，P2-10 提高 CI 镜像可复现性，P2-11 验证深度脱敏。P2-05、P2-06、P2-07 继续分别在 Phase 5、4、8 验收。

## Phase 1 历史验证

以下是原 Phase 1 基线的非编辑安装实测，耗时不含初始化。当时本机没有 Docker，使用临时 MySQL 8.4.10 实例和随机回环端口，测试后关闭并清理。CI 另用 Docker 验证。本轮文档修订未在本机运行 MySQL 集成脚本。

|检查|结果|
|---|---|
|Ruff、单元测试|静态与格式检查通过，13 项通过，0.16 秒|
|真实 MySQL|8 项通过，1.98 秒。空库 → 0001 → base → 0001，只保留 alembic_version|
|失败与资源回收|拒绝错误登录（1045）、越权建表和删除版本记录（1142）。重复键（1062）触发整笔回滚。并发 Session 使用不同连接，池满、查询超时和任务取消后仍可用，异常退出后另一连接可取得原连接持有的锁|

首轮测试在事务内截获超时，退出时提交触发 PendingRollbackError。已改为让异常先退出事务，再在外层捕获，另测取消后的写入回滚。

## 本轮交接

在未安装 DataX 的隔离副本中，Python 3.12.13 与 uv 0.11.32 离线执行锁定安装、Ruff 检查和格式检查，13 项现有单元测试通过。独立复验与 CI 依据见[架构修订评审记录](reviews/phase-01-datax.md)。

评审结论按各自 SHA 留档。业务迁移、生产权限、共机容量和 MySQL 放置仍未验证。下一阶段须另获负责人明确授权。
