# AgentX

AgentX 是独立的智能体平台，首个应用是股票研究。它要能接着上一次研究继续工作，说明今天多了什么证据、哪些观点需要修改、哪些问题还没有答案。

举个例子。上次研究认为某公司利润增长可能来自一次性收益。新财报发布后，AgentX 应当找回这个疑问，核对利润构成，给出支持或反驳它的原文依据。缺少资料时，保留问题和下一次检查条件。

**[Phase 1 独立 Review](docs/reviews/phase-01.md) 已获 PASS_WITH_COMMENTS。** 当前提供异步 MySQL 连接、事务和 Alembic 空迁移。新修订的 [DataX 接入架构](docs/adr/0004-datax-evidence.md) 仅为设计，尚未实现 Evidence、数据适配器、业务表、模型调用或交易功能。

## 本地验证

使用 Python 3.12 和 uv 0.11.32。在仓库根目录运行以下命令，单元测试无需 MySQL。

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

**MySQL 集成测试单独运行。** [P2-09](docs/reviews/phase-01.md) 尚待解决。下次使用脚本前须核验实际生效的 Docker Context、`DOCKER_CONTEXT` 和 `DOCKER_HOST`，确认 daemon 位于隔离的本机环境。远程或无法确认时禁止运行。脚本没有自动执行该检查，回环端口不能证明 daemon 在本机。以下为满足前提后的命令。现有 CI 在托管 runner 上用非编辑模式安装并执行上述检查和集成测试。

```sh
uv run --locked python scripts/test_mysql.py
```

脚本新建一次性 `mysql:8.4` 容器，使用随机密码和本机回环端口，不读取现有数据库目标。它从空库验证升级、回退、再升级。应用账号对目标库只读，事务写入仅限另一个测试库的 `scratch.probe`。脚本结束时删除容器及匿名卷。缺少 Docker 或 MySQL 启动失败会报错。

## 配置与事务

[配置模板](.env.example) 列出进程环境变量。默认日志级别为 `INFO`，不会自动加载 .env。数据库地址和凭据没有回退值。应用进程只给 `AGENTX_APP_*` 凭据，Alembic 进程只给 `AGENTX_MIGRATION_*` 凭据。数据库权限由 MySQL 授权控制，应用启动不会执行迁移。

[持久化模块](src/agentx/persistence.py) 中，`open_database(DatabaseSettings.from_env("app"))` 在异步上下文中提供 Session 工厂。每个并发任务单独使用 `async with sessions.begin()`，正常退出时提交，事务体抛错时回滚。**在事务外捕获超时和异常**，避免提交已失效的事务。先结束任务并归还 Session，再退出外层上下文关闭连接池。

发送 COMMIT 后断连不能推断为回滚。当前基础设施不提供业务幂等回执，恢复语义见 [P2-08](docs/reviews/phase-01.md)。

## 从哪里继续

1. 先看 [当前状态](docs/STATUS.md) 和 [协作约定](AGENTS.md)，确认当前阶段和 Review 结论。
2. 用 [架构设计](docs/ARCHITECTURE.md) 理解模块边界，用 [路线图](docs/ROADMAP.md) 确认验收条件。
3. 重要取舍记录在 [架构决策](docs/adr/README.md)。一次对话只处理一个约定阶段或模块，提交后交独立 Reviewer 检查。

AgentX 有自己的存储与运行环境。股票研究应用将优先通过只读适配器消费 DataX。V2 独立运行，历史数据仅可经授权作为源资产。两个应用的效果比较交给外部评估程序。本地安装和单元测试无需 DataX、V2 或 XWorkspace。
