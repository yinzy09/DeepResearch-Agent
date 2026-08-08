# 运行配置

本目录只保存 Agent 运行时需要、且适合进入版本控制的非密钥配置：

- `domain_profiles.json`：领域检索画像；
- `normalization_policy.json`：论文身份与元数据规范化策略；
- `organizations.json`：机构名称规范化数据；
- `query_aliases.yaml`：兼容查询别名配置，默认产品链路不开启。

API Key、邮箱、数据库 URL 和机器路径必须通过被忽略的 `.env` 注入，不能写进这些文件。
