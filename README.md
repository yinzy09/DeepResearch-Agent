<div align="center">

# DeepResearch

### 从自然语言研究问题，到真实论文、可追溯证据与带引用综述

一个面向科研场景的对话式 Research Agent：自动理解研究意图，规划检索路径，跨学术数据源发现论文，读取开放获取全文，并基于证据生成结构化综述。

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/Storage-SQLite%20%7C%20PostgreSQL-4169E1?logo=postgresql&logoColor=white)

</div>

> **示例问题**：“帮我查找近五年长上下文大模型位置编码的代表性工作，比较主要技术路线，并生成一篇带引用的综述。”
>
> **系统输出**：相关论文列表、来源与排序信息、全文/摘要证据片段、经过验证的研究结论，以及可导出的 Markdown、JSON、DOCX、PDF 综述。

## 项目亮点

| 能力 | 实现方式 |
| --- | --- |
| **从自然语言直接开始研究** | LLM-first 意图识别，提取主题、论文、作者、机构、年份和篇数等约束；模型输出经过 Schema 校验与字段 grounding 后才进入检索。 |
| **多源发现而非单次搜索** | 统一接入 OpenAlex、Crossref、arXiv 和可选 Semantic Scholar；规划互补检索式，并按 DOI、OpenAlex ID、arXiv ID、PMID 与规范化标题融合论文身份。 |
| **词面与语义共同排序** | 将多源原始顺序与 Dense Embedding 语义顺序通过 RRF 融合；第二阶段 Cross-Encoder Reranker 可独立启用。 |
| **每个重要结论都能回到证据** | PDF、HTML、XML 被解析为带页码或字符位置的 EvidenceSpan；系统先构建 Evidence Matrix，再生成原子 Claim 并绑定 Citation。 |
| **长任务可持续执行** | 复杂问题进入持久化 ResearchRun，支持预算、检查点、取消、恢复、Worker 租约、事件流和幂等结果交付。 |
| **一个对话就是一个研究空间** | Thread 隔离消息、上下文与短期记忆；用户画像和长期记忆可查看、编辑、置顶或删除。 |

## 工作流程

```mermaid
flowchart LR
    Q[自然语言研究问题] --> I[Intent & Scope]
    I --> P[Query Planner]
    P --> S[多源论文检索]
    S --> F[身份融合与去重]
    F --> H[Dense + RRF 排序]
    H --> D[全文获取与解析]
    D --> E[Evidence Matrix]
    E --> C[Claim 验证]
    C --> R[带引用综述]

    T[(Thread / Memory)] --- Q
    W[(ResearchRun / Checkpoint)] --- P
    DB[(SQLite / PostgreSQL)] --- E
```

检索链路负责“找到并排好论文”，证据链路负责“读懂论文并定位依据”，生成链路只使用已经进入证据矩阵的内容组织结论和引用。详细设计见 [Research Agent 架构](docs/architecture/research_agent_pipeline.md)。

## 模型与检索栈

默认演示配置通过 USTC OpenAI-compatible 网关接入模型：

| 环节 | 默认模型 | 用途 |
| --- | --- | --- |
| Chat / Planner / Synthesis | `deepseek-v4-flash` | 对话、研究意图、查询规划、Claim/NLI 与综述编排 |
| Embedding | `qwen3-embedding` | 候选论文与证据片段的语义表示 |
| Reranker（可选） | `qwen3-reranker` | 候选论文的第二阶段 Cross-Encoder 重排，默认关闭 |

模型通过统一 Provider Route 注入：Chat 与 Embedding 可替换为其他 OpenAI-compatible 服务，Rerank 使用已适配的 USTC 或 SiliconFlow 路由。

学术数据源包括：

- **OpenAlex**：主题、语义与结构化元数据检索；配置 Key 后启用；
- **Crossref**：DOI 与出版元数据；
- **arXiv**：预印本检索与开放全文；
- **Semantic Scholar**：可选扩展数据源，默认关闭。

## 快速开始

### 1. 安装

```powershell
git clone https://github.com/yinzy09/DeepResearch-Agent.git
cd DeepResearch-Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. 配置

编辑 `.env`，使用当前 USTC 模型组合时填写：

```env
MODEL_PROVIDER=ustc
USTC_LLM_API_KEY=your_key
USTC_LLM_API_BASE=https://api.llm.ustc.edu.cn/v1
USTC_CHAT_MODEL=deepseek-v4-flash

EMBED_PROVIDER=ustc
USTC_EMBED_MODEL=qwen3-embedding
```

OpenAlex 是可选数据源；需要时再补充：

```env
OPENALEX_API_KEY=your_openalex_key
OPENALEX_MAILTO=your_email@example.com
```

不配置 OpenAlex 时仍可使用 Crossref 与 arXiv。其他模型供应商的配置方式见 [.env.example](.env.example)。

### 3. 启动

```powershell
python main.py
```

打开 `http://localhost:8000/chat`，注册首个账号后即可开始对话。可以直接尝试：

```text
帮我查找近三年 RAG 在低资源语言事实一致性方面的研究，
总结主要方法、实验结论和局限，并给出可追溯引用。
```

## 产品界面与 API

| 地址 | 说明 |
| --- | --- |
| `/chat` | 默认对话入口：Thread、研究进度、结果与记忆管理 |
| `/research` | ResearchRun、论文、证据、Claim 与报告工作台 |
| `/docs` | FastAPI / OpenAPI 文档 |
| `/healthz` | 服务存活检查 |
| `/readyz` | 服务就绪检查；严格部署模式可同时校验模型与论文源配置 |
| `/v2/system/capabilities` | 当前数据源和模型能力状态 |

报告支持 Markdown、JSON、DOCX 和 PDF 导出；论文、文档、证据、Claim、Citation 与运行事件也都有结构化 API。

## 工程实现

```text
deepresearch/
├── domain/                 # Paper、Evidence、Claim、Citation、ResearchRun
├── application/            # 检索、证据、生成与报告用例
├── infrastructure/         # 学术源、全文、Embedding、Reranker 适配器
├── intent_planning.py      # LLM-first 研究意图与约束提取
├── research_run_service.py # 耐久研究工作流编排
├── research_projects.py    # Run 与研究资产持久化
├── chat_research.py        # ResearchRun 到 Thread 的结果交付
├── agent.py                # 对话 Agent 图
├── api.py                  # FastAPI、认证与产品 API
└── worker.py               # 独立持久 Worker

frontend/                   # 对话界面与研究工作台
configs/                    # 领域、机构和规范化配置
tests/                      # 产品单元、合同与集成测试
deploy/                     # Docker、PostgreSQL、Worker 与 Nginx
```

核心技术栈：Python、FastAPI、Pydantic、LangGraph、SQLAlchemy、SQLite/PostgreSQL、OpenAI-compatible API、Prometheus、Docker Compose 和 Nginx。

## 测试

```powershell
python -m pytest -q -p no:cacheprovider
```

当前产品发布树包含 293 项单元、合同与集成回归；GitHub Actions 在 Python 3.10、Python 3.12 和容器拓扑上持续验证。

<details>
<summary><strong>Docker Compose 部署</strong></summary>

先完成上面的 `.env` 配置，再启动完整拓扑：

```powershell
python scripts\bootstrap_deployment_env.py
docker compose up -d --build --wait
python scripts\verify_v2_container.py --output tmp\container-verification.json
```

Compose 包含 PostgreSQL、一次性数据库迁移、FastAPI、持久 Worker 和 Nginx。

</details>
