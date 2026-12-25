# AgentX

AgentX 是独立的智能体平台，首个应用是股票研究。它要能接着上一次研究继续工作，说明今天多了什么证据、哪些观点需要修改、哪些问题还没有答案。

举个例子。上次研究认为某公司利润增长可能来自一次性收益。新财报发布后，AgentX 应当找回这个疑问，核对利润构成，给出支持或反驳它的原文依据。缺少资料时，保留问题和下一次检查条件。

**Phase 1.5 已提供统一的 JSON 日志和 OpenTelemetry 调用链。** [进度与评审状态](docs/STATUS.md)按阶段记录。原有异步 MySQL 连接、事务和 Alembic 空迁移继续保留。[DataX 接入架构](docs/adr/0004-datax-evidence.md) 仍为设计。尚未实现 Evidence、数据适配器、业务表、真实模型、Agent Runtime 或交易功能。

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

用 `uv run --locked python` 运行，在默认配置下按完成顺序打印 `['query_data', 'research.run']`。标准 JSON 日志默认写入 stderr，Demo 显式改为 stdout。**由应用入口在每个事件循环中创建并复用一个长生命周期实例，不要每个任务新建。** 在支持 register_at_fork 的平台，当前 OTel SDK 1.46.2 每建一个 TracerProvider 都会注册一个进程级回调，关闭实例不会撤销该回调。先等业务任务结束，再关闭实例。重入使用相同实例，并发关闭共享同一次清理，关闭后新作用域无操作。超时控制应放在要观察的作用域内部，在作用域外处理异常。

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

通过检查后，脚本新建一次性 `mysql:8.4` 容器，使用随机密码和本机回环端口，不读取现有数据库目标。它从空库验证升级、回退、再升级。应用账号对目标库只读，事务写入仅限另一个测试库的 `scratch.probe`。脚本结束时删除容器及匿名卷。缺少 Docker 或 MySQL 启动失败会报错。

## 配置与事务

[配置模板](.env.example) 列出进程环境变量。默认日志级别为 `INFO`，不会自动加载 .env。数据库地址和凭据没有回退值。应用进程只给 `AGENTX_APP_*` 凭据，Alembic 进程只给 `AGENTX_MIGRATION_*` 凭据。数据库权限由 MySQL 授权控制，应用启动不会执行迁移。

[持久化模块](src/agentx/persistence.py) 中，`open_database(DatabaseSettings.from_env("app"))` 在异步上下文中提供 Session 工厂。每个并发任务单独使用 `async with sessions.begin()`，正常退出时提交，事务体抛错时回滚。**在事务外捕获超时和异常**，避免提交已失效的事务。先结束任务并归还 Session，再退出外层上下文关闭连接池。

发送 COMMIT 后断连不能推断为回滚。当前基础设施不提供业务幂等回执，恢复语义见 [P2-08](docs/reviews/phase-01.md)。

## 从哪里继续

1. 先看 [当前状态](docs/STATUS.md) 和 [协作约定](AGENTS.md)，确认当前阶段和 Review 结论。
2. 用 [架构设计](docs/ARCHITECTURE.md) 理解模块边界，用 [路线图](docs/ROADMAP.md) 确认验收条件。
3. 重要取舍记录在 [架构决策](docs/adr/README.md)。一次对话只处理一个约定阶段或模块，提交后交独立 Reviewer 检查。

AgentX 有自己的存储与运行环境。股票研究应用将优先通过只读适配器消费 DataX。V2 独立运行，历史数据仅可经授权作为源资产。两个应用的效果比较交给外部评估程序。本地安装和单元测试无需 DataX、V2 或 XWorkspace。
