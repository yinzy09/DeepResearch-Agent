# 学术 Research Agent：当前产品架构与设计依据

## 目标与边界

本项目面向个人可维护的真实学术调研，而不是预设路径 Demo。用户只需在一个 Thread 中提出和追问研究问题；系统负责发现论文、取得证据、生成可核验结论并交付综述。

当前架构追求三件事：

1. **能完成任务**：一次研究可以跨越多次模型与外部数据源调用，并在中断后恢复。
2. **结论可信**：正文结论必须能回到具体论文和证据片段，摘要证据不能伪装成全文证据。
3. **运行可检查**：检索、排序、证据和生成分别留痕，可以定位失败环节并重复验证改动。

系统不声称覆盖全部学术互联网，也不把自动结构检查等同于人工认可的综述质量。

## 总体链路

```text
Thread / 自然语言研究问题
  │
  ├─ 执行深度路由：普通问答 or Durable ResearchRun
  │
  └─ ResearchRun
       ├─ Scope / Plan / Budget
       ├─ Query Planner（最多 3 个互补检索式）
       ├─ Scholarly Search
       │    OpenAlex / Crossref / arXiv / 可选 Semantic Scholar
       ├─ Identity Fusion
       │    DOI / OpenAlex / arXiv / PMID / 标题身份归一与去重
       ├─ Candidate Ranking
       │    词面排序 → Dense Embedding + RRF → 可选有界 Cross-Encoder 实验
       ├─ Document & Evidence
       │    授权全文抓取 / 摘要降级 → EvidenceSpan → Hybrid Evidence Retrieval
       ├─ Claim-first Synthesis
       │    Evidence Matrix → 原子 Claim → Hard Guard → NLI
       ├─ Deterministic Review Renderer
       │    LLM 只规划标题和主题，不获得改写事实的权限
       └─ Durable Delivery
            Claim / Evidence / Paper / Citation / Report 持久化并交付 Thread
```

## 为什么这样拆

| 模块 | 解决的问题 | 关键约束 | 主要验证 |
| --- | --- | --- | --- |
| Thread + Durable Run | 研究任务耗时长、会失败、需要连续追问 | 幂等、检查点、取消、恢复、事件审计 | 状态机和集成测试 |
| Query Planner | 单一表述漏掉同义词和标准任务名 | 变体数有上限；失败时启发式降级 | Schema、grounding 与多样例回归 |
| 多源连接器 | 单一学术源存在覆盖和元数据盲区 | Provider 隔离；错误、延迟、候选数可观测 | 合同测试与在线来源检查 |
| Identity Fusion | 同一论文会有多个 ID 和元数据版本 | 优先强标识符；模糊标题不能偷记命中 | 身份 fixtures、重复率、引用完整率 |
| Hybrid + 可选 Rerank | “进入候选池”和“排进用户可见 Top-K”是两种能力 | 候选窗口和调用预算有上限；失败回退原排序；Reranker 可独立开关 | 排序合同、失败回退与延迟记录 |
| Document / Evidence | 标题和摘要不足以支持所有研究结论 | SSRF/重定向/MIME/大小校验；稳定页码或字符定位 | 获取率、证据覆盖、locator 完整性 |
| Claim-first Synthesis | 直接写长文容易产生无依据事实或错引 | 先生成原子 Claim；数字、实体、否定、比较、因果硬门 | Claim 状态、NLI 覆盖、引用身份 |
| Review Composer | 需要综述结构，但不能让模型绕过已核验证据 | LLM 只分组已授权 Claim ID；正文确定性渲染 | Claim 覆盖、章节和引用合同 |

## 模型栈与运行策略

默认演示配置使用：

- 查询规划、Claim、NLI 与主题编排：USTC `deepseek-v4-flash`；
- 候选与证据向量：USTC `qwen3-embedding`；
- 论文重排路由：USTC `qwen3-reranker`，接口保留但产品默认关闭。

这些模型不是架构常量，均通过统一 Provider Route 注入。候选 Hybrid 最多处理 100 篇，最终研究论文上限 20 篇。默认链路采用 Hybrid-only；只有显式开启 `DISCOVERY_MANAGED_RERANK_ENABLED` 时才调用 Reranker。

Chat 单请求超时 90 秒、客户端最多额外 retry 1 次、USTC 网关内部 retry 0 次；Embedding 超时 45 秒且 retry 0；Reranker 超时 30 秒且 retry 0。任何错误遥测只记录异常类型、HTTP 状态和是否可重试，不记录提示词、响应正文或密钥。

生成链路的降级也是显式的：

- Planner 失败：回退为确定性查询变体；
- Hybrid / reranker 失败：保留安全的原排序；
- Claim 模型失败：回退为抽取式 Claim，并在 trace 中标记；
- Review Composer 失败：回退为确定性主题结构；
- NLI 缺失：对应判断失败关闭，不能把“没有返回”当成支持。

降级用于保证任务可完成，运行状态会保留降级原因，不能把证据受限的结果伪装成完整全文结论。

## 证据与引用不变量

1. 每个进入正文的 Claim 至少有一条有效 `CitationBinding`。
2. Citation 中的 `paper_id`、`evidence_id` 必须同时存在且相互一致。
3. 摘要证据最多让 Claim 成为 `partially_supported`；只有定位到的全文证据才能满足充分支持门槛。
4. 数字、命名实体、否定、比较方向、因果强度和绝对化表述先经过确定性 Hard Guard；NLI 不能覆盖这些失败。
5. Prompt 只暴露 `E001` 这类短期证据别名，代码再映射回白名单中的持久 ID；未知别名直接拒绝。
6. Composer 只能排序和分组已核验 Claim ID，不能新增事实、引用或结论。

## 可观测接口

每个 ResearchRun 保存：

- `candidate → fused → screened → ranked` 四阶段论文身份快照；
- Provider、Query Planner、Hybrid、Reranker 的调用、耗时和错误；
- 证据来源类型、Evidence Matrix、Claim 状态和 NLI 覆盖；
- 正文实际引用的论文数、引用身份完整率和证据来源覆盖；
- LLM 分组件 token、外部模型请求、运行延迟和成本状态；
- 运行配置和代码版本信息。

这些记录服务于故障定位、成本分析和能力回归。
