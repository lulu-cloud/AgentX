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

## 第一次修复的开发自测

P1-01 已将导出等待、慢 shutdown 取消、异步 finally 放入同一绝对截止时间内。两条原反例分别以 asyncio.run 复测 10 次，业务均返回 42，退出时资源已关闭，无存活消费任务。P2-01 新增关闭完成信号，分别验证正常并行关闭、发起者取消、等待者取消。另由协调 Agent 在修复阶段复现导出器自取消时提前进入 shutdown、尚无截止时间的边界。已给提前关闭加上时限，并拒绝再向退出中的消费任务入队。六个回归用例见[导出测试](../../tests/test_delivery.py)。

P2-02 的实例复用要求与未消除的 SDK 限制已写入 [README](../../README.md) 与 [ADR 0005](../adr/0005-observability.md)。以上为开发者处置记录，首轮结论保留。

## 第一次复审 · 需要修复

**评审基线**　[e6cab4a7a42ef1500244ac4661628a898212aba6](https://github.com/lulu-cloud/AgentX/commit/e6cab4a7a42ef1500244ac4661628a898212aba6)。独立 Reviewer 检查了累计 23 个文件、本次增量 8 个文件、101 处内部链接和首轮归档。

**结论**　CHANGES_REQUESTED。新增 P0 为 0，P1-02 一项阻断，新增 P2 为 0。P1-01 与 P2-01 原反例复验通过。P2-02 已记录复用规避方式，SDK 限制仍在。

- 原问题九类反例各测五次。80 毫秒总预算下，正常等待组中位数约 66 毫秒，关闭后无线程或任务残留。主动吞掉取消的替身约 81 毫秒后不再阻塞关闭，随后由测试释放。一个实例记录一万个 Span 仅新增一个回调，新建 100 个实例仍新增 100 个回调。
- 隔离锁定非编辑安装、Ruff 双检、62 项测试、README 四条演示命令及最小示例通过。[对应 GitHub Actions 作业](https://github.com/lulu-cloud/AgentX/actions/runs/51740804102/job/159951017873) 检出完整 SHA 一致，62 项测试及原有 8 项 MySQL 8.4.13 集成测试通过。

### P1-02 · 关闭后请求持有的锁仍未释放

[单次导出超时](https://github.com/lulu-cloud/AgentX/blob/e6cab4a7a42ef1500244ac4661628a898212aba6/src/agentx/_export.py#L98-L116)和[排空时的取消](https://github.com/lulu-cloud/AgentX/blob/e6cab4a7a42ef1500244ac4661628a898212aba6/src/agentx/_export.py#L145-L173)可能分别向同一请求发出取消。第一次取消进入 finally，第二次在释放请求锁前打断异步清理。业务仍返回 42，Exporter 已关闭，也没有遗留任务，但锁一直被占用。

|复现|独立 Reviewer 的观察|
|---|---|
|关闭总预算 100 毫秒，排空等待 60 毫秒。导出持锁并等待事件，在 finally 异步等待 15 毫秒再解锁|单次时限 50 或 70 毫秒分别触发两种先后顺序，各五次均未解锁。150 毫秒对照通过|
|导出持锁后主动取消自己，finally 同样等待 15 毫秒才解锁。应用等待 35 毫秒后发起关闭|单次时限 10 毫秒会再次打断清理，20 毫秒对照通过|

## 第二次修复的开发自测

开发与协调复测还覆盖相同的 60 毫秒时限。修复前实测 50、60、70 毫秒和自取消 10 毫秒均未释放请求锁。修改后每次导出只有一个定时器，关闭仅能将它提前，不向同一请求追加取消。请求已在清理时不重启定时器。每次取下一项前检查排空截止，过期队尾丢弃。细节见 [ADR 0005](../adr/0005-observability.md)。

[新增九个用例](../../tests/test_delivery.py)分别核对上述冲突与对照、后续请求取消计数、已经进入异步清理时才关闭、排空期间开始的请求。连续五轮均通过，检查真实锁状态与关闭结果。以上仅为第二次修复的开发自测。

## 第二次复审 · 需要修复

**评审基线**　[64fca8df17e555b6fe2e8ca0d66fc9b8628db357](https://github.com/lulu-cloud/AgentX/commit/64fca8df17e555b6fe2e8ca0d66fc9b8628db357)。独立 Reviewer 核对累计 23 个文件、增量 5 个文件、104 处内部链接和先前评审记录。

**结论**　CHANGES_REQUESTED。新增 P0 为 0，P1-03 一项阻断，新增 P2 为 0。P1-01、P1-02 和 P2-01 原反例已通过复验，P2-02 的 SDK 限制仍需遵守。

- P1-02 共 50 次复测均释放了锁。单队列连续 10 次请求，启动取消计数均为 0，其中 4 次成功、3 次超时、3 次失败。另测关闭排空，首项成功，第二项取消并解锁，后 8 项未启动，共丢弃 9 项。P1-01 与 P2-01 的九类场景各测五次，无遗留任务或线程。P2-02 的回调数量对照未变。
- 离线锁定非编辑安装、Ruff 双检、71 项测试、README 四条演示命令及最小接入示例通过。[对应 GitHub Actions 作业](https://github.com/lulu-cloud/AgentX/actions/runs/51741573199/job/159953464817) 核对完整 SHA，71 项测试和 8 项 MySQL 8.4.13 集成测试通过。

### P1-03 · 导出器自取消后打断了关闭操作

[请求结束处理](https://github.com/lulu-cloud/AgentX/blob/64fca8df17e555b6fe2e8ca0d66fc9b8628db357/src/agentx/_export.py#L145-L147)遇到导出器自取消时，直接抛出 CancelledError。此时取消信号可能尚未送达，导致[关闭操作](https://github.com/lulu-cloud/AgentX/blob/64fca8df17e555b6fe2e8ca0d66fc9b8628db357/src/agentx/_export.py#L175-L191)首次等待时才收到该信号，提前退出。

独立 Reviewer 的替身在导出时获取锁，等待 2 毫秒后调用当前任务的 cancel，再立即返回 False 或抛出 CancelledError。shutdown 只需等待 1 毫秒即可解锁。两组各五次都未解锁，关闭错误计数为 1。自取消后先让出一次事件循环的对照组五次均正常释放。

## 第三次修复的开发自测

每次请求结束时先让出一次事件循环，让已发出的取消在本次请求内送达。仍有取消请求时停止消费，丢弃队尾，再执行独立的 shutdown。该检查点有一次调度开销。额外发现 Python 3.12 中 cancel 后立即 uncancel 仍可能有待送达的取消信号，因此不能仅靠计数判断。

[新增七个用例](../../tests/test_delivery.py)覆盖立即返回成功或失败、立即抛出普通异常或取消异常、先让出事件循环、撤销计数、用 call_soon 请求取消。另将不配合取消的测试替身改为发出真实关闭信号，释放后等待该信号再核对存活任务。30 项导出测试连续五轮通过。额外加入重复取消，在应用先关闭和导出器先进入关闭的顺序下各测五轮，共 80 次均释放锁，无关闭错误或遗留任务。以上为开发者自测，独立复审另列。

## 第三次复审 · 通过

**评审基线**　[b86c66d8efb80a6d88cbf78885bbe149818d729f](https://github.com/lulu-cloud/AgentX/commit/b86c66d8efb80a6d88cbf78885bbe149818d729f)。独立 Reviewer 核对累计 23 个文件、增量 5 个文件、106 处内部链接和此前三次评审记录，归档准确。

**结论**　PASS。新增 P0、P1、P2 均为 0，无阻断项。P1-01、P1-02、P1-03 和 P2-01 通过复验。P2-02 已在文档中注明复用实例的规避方式，SDK 仍有进程级回调累积限制。

|复验项|独立 Reviewer 的观察|
|---|---|
|P1-03 · 自取消与关闭交接|8 种请求退出路径，分别在应用先关闭和导出器先进入关闭两种顺序下各测 5 次。80 次均返回业务结果 42、释放锁、只关闭一次、无关闭错误或遗留任务|
|P1-02 · 单次请求清理|单次时限 50、60、70、150 毫秒和自取消 10、20 毫秒等组合共 50 次，均只取消一次，完成 15 毫秒异步清理并解锁。连续 10 项的初始取消计数均为 0。排空时第二项取消并解锁，后 8 项未启动|
|P1-01 与 P2-01 · 有界清理及并发关闭|九类场景各测 5 次，无任务或线程残留。80 毫秒预算下，主要等待组的耗时中位数约 66 毫秒|
|P2-02 · SDK 回调|同一实例记录一万个 Span 仅新增一个回调，另建 100 个实例仍新增 100 个回调。继续按 [ADR 0005](../adr/0005-observability.md) 复用长生命周期实例，升级 SDK 时复核|

- 在未安装 DataX 的隔离环境离线锁定非编辑安装。Ruff 检查、格式检查、78 项测试、[README](../../README.md) 四条演示命令与最小接入示例均通过。[对应 GitHub Actions 作业](https://github.com/lulu-cloud/AgentX/actions/runs/51742173740/job/159955392975) 检出完整 SHA 一致，78 项测试和 8 项 MySQL 8.4.13 集成测试通过。本机未运行 Docker。
- 另核对 256 路并发、1024 个 Span、嵌套字段与异常组，未触发网络或外部进程审计。默认队列在连续提交 1000 项、期间不让出事件循环时导出 64 项，丢弃 936 项。诊断可能丢失，不能据此判断业务是否提交。
- 验证范围限受信、非阻塞且响应取消的适配器。一次让出事件循环无法隔离第三方任意未来的取消，超出预算的清理仍可能存活。真实 OTLP、真实模型和生产负载未验。

PASS 仅覆盖上述实现提交。后续归档提交的复审由 XWorkspace 单独记录。等待负责人验收，Phase 2 Evidence 未授权、未启动。

## 第二轮归档复审及负责人补充评审

**评审基线**　[1e86e36a018892111c0e05660de0aea36c0d6b5a](https://github.com/lulu-cloud/AgentX/commit/1e86e36a018892111c0e05660de0aea36c0d6b5a)。XWorkspace 第二轮交接记载，归档仅更新状态和评审记录，独立复审 PASS，无新增 P0、P1、P2。[对应 CI](https://github.com/lulu-cloud/AgentX/actions/runs/51742720928/job/159957161847)通过 78 项离线测试和 8 项 MySQL 8.4.13 集成。

**负责人补充结论**　2026-12-25，负责人已阅读、理解、验收第二轮，补充评审 PASS，授权第三轮 Evidence。此结论只针对上述归档基线。

**负责人 P2-01 · 区分程序执行与业务判断。** 编号属于本次补充，不同于此前独立 Reviewer 对关闭行为的 P2-01。开发者在基线复现，新增的 evidence.validate 操作会被归类为 other，校验无异常时 result 为 ok，没有独立的业务拒绝字段。第三轮按 [ADR 0006](../adr/0006-evidence.md) 登记受控操作与有限业务分类。[回归测试](../../tests/test_evidence.py)同时核对 JSON 与 SDK Span，原句、身份文本、提示词和判断理由不进诊断。第三轮仍需针对实际提交另行独立评审。
