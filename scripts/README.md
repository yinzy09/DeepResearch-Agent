# 运维脚本

- `bootstrap_deployment_env.py`：初始化 Docker 部署所需的本地环境变量；
- `audit_repository_boundary.py`：检查 Git 索引中是否混入凭据、运行产物或本地材料；
- `verify_v2_container.py`：验证 Compose、数据库迁移、API 与 Worker 拓扑；
- `verify_v2_staging.py`：验证跨进程部署的核心接口。

这些脚本只处理部署、发布检查与运行验收，不参与 Agent 的检索或生成逻辑。
