# 产品测试

发布测试覆盖以下稳定产品边界：

- 领域契约：Paper、Evidence、Claim、Citation 和 Review；
- 检索与证据：多源连接器、身份融合、Candidate Hybrid、全文摄取和 Evidence Retrieval；
- 模型边界：Provider Route、超时、重试、JSON/Schema 和用量记录；
- 耐久执行：ResearchRun、存储、迁移、恢复和报告导出；
- 对话产品：Agent 路由、Thread、记忆、认证、API 和前端模板；
- 部署安全：凭据处理、会话隔离和容器拓扑验证。

默认回归：

```powershell
python -m pytest -q -p no:cacheprovider
```

`tests/conftest.py` 会隔离真实凭据并阻止外部 HTTP，因此默认测试不会消耗模型或论文源额度。真实浏览器、在线论文源和模型网关需要单独进行运行验收。
