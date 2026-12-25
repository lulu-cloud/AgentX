# 0003 Phase 1 持久化验证范围

2026-12-16 · 已确定验证范围。负责人已授权 Phase 1，隔离验证结果待独立 Review

> 2026-12-25 · [Phase 1 独立 Review](../reviews/phase-01.md) 已获 PASS_WITH_COMMENTS。下文保留原验证范围与历史结果，业务表授权、提交结果未知、Docker Context、镜像复现及深度脱敏仍待验收。

依据为负责人 Phase 0.1 指示和 [P1-05、P2-03](../reviews/phase-00.md)。

## 决定与理由

Phase 1 以 MySQL 8.4 LTS、SQLAlchemy 2 异步引擎和 Alembic 为验证基线，优先验证 asyncmy。配置使用 Pydantic，测试采用 pytest 与 pytest-asyncio，Ruff 用于静态检查。本地优先用 Docker 建立独立 MySQL 测试环境，避免共用 V2 或生产实例。

先验证真实 MySQL 上的连接、事务、迁移、权限和资源释放。此阶段不设计业务表，避免把尚未确认的领域语义固化在迁移中。可用空迁移和测试期临时对象验证基础设施。依赖方向检查安排在 Phase 5。

## 验证与回退

本地无 Docker，使用临时目录中的 MySQL 8.4.10，仅绑定回环地址。SQLAlchemy 2.0.59、asyncmy 0.2.18 与 Alembic 1.20.1 通过[基础集成测试](../../tests/mysql_integration.py)。保留 asyncmy，增加 cryptography 支持新账号首次通过 TCP 使用 caching_sha2_password 认证。pytest-asyncio 负责异步测试，Ruff 检查代码与格式。CI 使用一次性 Docker 容器。

测试仅覆盖空迁移与合成数据。回退到 base 清空版本行，保留 Alembic 元数据表。后续含业务 DDL 的迁移需单独验证回退和故障恢复。若出现驱动不兼容，先记录复现步骤和替换代价，等待确认再切换。未授权接入生产或部署。

## 第三轮补充

[0006](0006-evidence.md) 将 Phase 1 的隔离验证扩展到真实的证据业务表、追加权限和事务。SQLite 只用于无服务的临时内存演示和离线测试。业务迁移、账号与并发验证以隔离 MySQL 8.4 为准。
