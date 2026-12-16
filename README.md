# AgentX

AgentX 是一个从零设计的股票研究 Agent。它要能接着上一次研究继续工作，说明今天多了什么证据、哪些观点需要修改、哪些问题还没有答案。

举个例子。上次研究认为某公司利润增长可能来自一次性收益。新财报发布后，AgentX 应当找回这个疑问，核对利润构成，给出支持或反驳它的原文依据。缺少资料时，保留问题和下一次检查条件。

**Phase 1 已实现，等待独立 Review。** 当前提供异步 MySQL 连接、事务和 Alembic 空迁移。上面的研究场景留待后续阶段，仓库尚无业务表、模型调用或交易功能。

## 本地验证

使用 Python 3.12 和 uv 0.11.32。在仓库根目录运行以下命令，单元测试无需 MySQL。

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

**MySQL 集成测试需要单独运行。** 启动本机 Docker 后执行以下命令。CI 用非编辑模式安装，并依次运行上述检查和集成测试。

```sh
uv run --locked python scripts/test_mysql.py
```

脚本新建一次性 `mysql:8.4` 容器，使用随机密码和本机回环端口，不读取现有数据库目标。它从空库验证升级、回退、再升级。应用账号对目标库只读，事务写入仅限另一个测试库的 `scratch.probe`。脚本结束时删除容器及匿名卷。缺少 Docker 或 MySQL 启动失败会报错。

## 配置与事务

[配置模板](.env.example) 列出进程环境变量。默认日志级别为 `INFO`，不会自动加载 .env。数据库地址和凭据没有回退值。应用进程只给 `AGENTX_APP_*` 凭据，Alembic 进程只给 `AGENTX_MIGRATION_*` 凭据。数据库权限由 MySQL 授权控制，应用启动不会执行迁移。

[持久化模块](src/agentx/persistence.py) 中，`open_database(DatabaseSettings.from_env("app"))` 在异步上下文中提供 Session 工厂。每个并发任务单独使用 `async with sessions.begin()`，正常退出提交，异常退出回滚。**在事务外捕获超时和异常**，避免提交已失效的事务。先结束任务并归还 Session，再退出外层上下文关闭连接池。

## 从哪里继续

1. 先看 [当前状态](docs/STATUS.md) 和 [协作约定](AGENTS.md)，确认当前阶段和 Review 结论。
2. 用 [架构设计](docs/ARCHITECTURE.md) 理解模块边界，用 [路线图](docs/ROADMAP.md) 确认验收条件。
3. 重要取舍记录在 [架构决策](docs/adr/README.md)。一次对话只处理一个约定阶段或模块，提交后交独立 Reviewer 检查。

AgentX 有自己的存储与运行环境。V2 独立运行。未来仅考虑复用经审核的只读数据和基础工具。两个系统的效果比较交给外部评估程序。
