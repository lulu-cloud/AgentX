# Phase 1.5 Observability 独立 Review

## 首轮 · 需要修复

**评审基线**　从[第一轮验收提交](https://github.com/lulu-cloud/AgentX/commit/2bc472b1de21bbbefaa2263c14107b0cc84d9092)到[07aefdddde3da88d996ca755562a9c421188cda3](https://github.com/lulu-cloud/AgentX/commit/07aefdddde3da88d996ca755562a9c421188cda3)。独立 Reviewer 检查了全部 22 个变更文件和 93 处内部链接。

**结论**　CHANGES_REQUESTED。P0 为 0，P1 一项阻断，P2 两项非阻断。本页编号只用于 Phase 1.5。

|问题与原始位置|触发条件与影响|修复或处置要求|
|---|---|---|
|P1-01 · [导出关闭](https://github.com/lulu-cloud/AgentX/blob/07aefdddde3da88d996ca755562a9c421188cda3/src/agentx/_export.py#L127-L156)与[原测试](https://github.com/lulu-cloud/AgentX/blob/07aefdddde3da88d996ca755562a9c421188cda3/tests/test_delivery.py#L106-L111)|总预算 80 毫秒。shutdown 先等待事件，再在 finally 异步等待 1 毫秒后释放资源。原实现等到总截止才取消，随后只让出一次事件循环。仅关闭阻塞和导出、关闭先后阻塞都使业务返回 42，退出时却遗留一个消费任务，asyncio.run 再次取消后资源未关闭|为异步清理留出实际时间，在同一总截止内完成，回归须检查退出时的存活任务和资源状态|
|P2-01 · [并发关闭](https://github.com/lulu-cloud/AgentX/blob/07aefdddde3da88d996ca755562a9c421188cda3/src/agentx/observability.py#L151-L165)|第一位调用者仍在关闭，第二位看到已关闭标记就提前返回，可能误以为已完成清理|并发等待同一完成信号，取消隔离，底层只关闭一次|
|P2-02 · [Provider 生命周期](https://github.com/lulu-cloud/AgentX/blob/07aefdddde3da88d996ca755562a9c421188cda3/src/agentx/_tracing.py#L45)与 OTel SDK 1.46.2 的 sdk/trace/__init__.py 第 1416–1423 行|支持 register_at_fork 的系统每建一个 Provider 都会注册进程级弱引用回调。同一进程创建、关闭并回收实例后，回调数从 2 到 1002 再到 2002，每批 1000 个实例约增加 0.84 MB。同一实例重复 start 并记录一万个 Span 的对照只新增一个回调|由应用入口按事件循环复用长生命周期实例，文档标明限制，升级 SDK 时复核。保留第三方实现风险，不修改全局钩子|

### 独立验收证据

- Python 3.12.13 锁定非编辑安装，无 DataX。Ruff 双检、56 项测试、四条 README 演示命令及最小接入示例通过。
- [对应 GitHub Actions 作业](https://github.com/lulu-cloud/AgentX/actions/runs/51740090484/job/159948732210) 检出完整 SHA 一致。56 项测试和 8 项 MySQL 8.4.13 集成测试通过，核实 [P2-09](phase-01.md) 的隔离检查及 CI 调用。本机未运行 Docker。
- 另核对 256 路并发和 1024 个 Span、异常组及嵌套字段、宿主与合成环境隔离。未触发网络或外部进程审计。真实 OTLP、真实工具和生产负载未验。

## 修复阶段的开发自测

P1-01 已将导出等待、慢 shutdown 取消、异步 finally 放入同一绝对截止时间内。两条原反例分别以 asyncio.run 复测 10 次，业务均返回 42，退出时资源已关闭，无存活消费任务。P2-01 新增关闭完成信号，分别验证正常并行关闭、发起者取消、等待者取消。另由协调 Agent 在修复阶段复现导出器自取消时提前进入 shutdown、尚无截止时间的边界。已给提前关闭加上时限，并拒绝再向退出中的消费任务入队。六个回归用例见[导出测试](../../tests/test_delivery.py)。

P2-02 的实例复用要求与未消除的 SDK 限制已写入 [README](../../README.md) 与 [ADR 0005](../adr/0005-observability.md)。以上为开发者处置记录，首轮结论保留。修复提交待独立复审。
