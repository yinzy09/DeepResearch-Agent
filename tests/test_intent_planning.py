from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from deepresearch.intent_planning import (
    LlmResearchIntentPlanner,
    ground_planner_payload,
    intent_planner_instruction,
)
from deepresearch.research_run_service import _planning_output, build_project_plan


CURRENT_YEAR = datetime.now(timezone.utc).year


class StubChatModel:
    def __init__(self, *outputs: object) -> None:
        self.outputs = list(outputs)
        self.calls: list[object] = []

    def invoke(self, prompt: object) -> object:
        self.calls.append(prompt)
        if not self.outputs:
            raise AssertionError("stub model received an unexpected extra invocation")
        output = self.outputs.pop(0)
        if isinstance(output, BaseException):
            raise output
        return SimpleNamespace(content=output)


def _search(topic: str | None = None, **fields: object) -> dict[str, object]:
    return {"intent": "search_papers", "topic": topic, **fields}


def _case(
    query: str,
    payload: dict[str, object],
    **expected: object,
) -> tuple[str, dict[str, object], dict[str, object]]:
    return query, payload, expected


INTENT_CASES = [
    _case(
        "帮我找大模型显存优化的相关论文，并且给我写一篇综述",
        _search("大模型显存优化"),
        intent="search_papers",
        topic="大模型显存优化",
    ),
    _case(
        "请查找图神经网络在药物发现中的文献，并写一篇综述",
        _search("图神经网络在药物发现中的应用"),
        intent="search_papers",
        topic="图神经网络在药物发现中的应用",
    ),
    _case(
        "帮我搜索一下联邦学习隐私攻击相关研究，然后输出综述",
        _search("联邦学习隐私攻击"),
        intent="search_papers",
        topic="联邦学习隐私攻击",
    ),
    _case(
        "帮我找 RAG 在临床问答中的论文并写综述",
        _search("RAG 在临床问答中"),
        intent="search_papers",
        topic="RAG 在临床问答中",
    ),
    _case(
        "梳理扩散模型蒸馏的最新研究进展",
        _search("扩散模型蒸馏"),
        intent="search_papers",
        topic="扩散模型蒸馏",
    ),
    _case(
        "比较因果推断和表征学习，并形成综述",
        _search("因果推断与表征学习"),
        intent="search_papers",
        topic="因果推断与表征学习",
    ),
    _case(
        "查找神经搜索中的稀疏检索方法",
        _search("神经搜索中的稀疏检索方法"),
        intent="search_papers",
        topic="神经搜索中的稀疏检索方法",
    ),
    _case(
        "研究文献综述方法学的论文",
        _search("文献综述方法学"),
        intent="search_papers",
        topic="文献综述方法学",
    ),
    _case(
        "找 Geoffrey Hinton 关于表征学习的论文",
        _search("表征学习", author="Geoffrey Hinton"),
        intent="search_papers",
        topic="表征学习",
        author="Geoffrey Hinton",
    ),
    _case(
        "找 MIT 在机器人学习方面发表的论文",
        _search("机器人学习", organization="MIT"),
        intent="search_papers",
        topic="机器人学习",
        organization="MIT",
    ),
    _case(
        "找 2022 年的医学影像分割论文",
        _search("医学影像分割", year=2022),
        intent="search_papers",
        topic="医学影像分割",
        year=2022,
    ),
    _case(
        "找 2021 年以来的机器人学习论文",
        _search("机器人学习", year_from=2021, year_is_lower_bound=True),
        intent="search_papers",
        topic="机器人学习",
        year_from=2021,
        year_is_lower_bound=True,
    ),
    _case(
        "梳理 2019 到 2023 年的医学检索研究",
        _search("医学检索", year_from=2019, year_to=2023),
        intent="search_papers",
        topic="医学检索",
        year_from=2019,
        year_to=2023,
    ),
    _case(
        "找近三年的多模态幻觉检测论文",
        _search(
            "多模态幻觉检测",
            year_from=CURRENT_YEAR - 2,
            year_to=CURRENT_YEAR,
            year_is_lower_bound=True,
        ),
        intent="search_papers",
        topic="多模态幻觉检测",
        year_from=CURRENT_YEAR - 2,
        year_to=CURRENT_YEAR,
    ),
    _case(
        "给我找 15 篇多语言检索论文",
        _search("多语言检索", count=15),
        intent="search_papers",
        topic="多语言检索",
        count=15,
    ),
    _case(
        "找至少被引用 100 次的知识蒸馏论文",
        _search("知识蒸馏", citation_count=100),
        intent="search_papers",
        topic="知识蒸馏",
        citation_count=100,
    ),
    _case(
        "查找 NLP 领域的检索增强生成论文",
        _search("检索增强生成", category="NLP"),
        intent="search_papers",
        topic="检索增强生成",
        category="cs.CL",
    ),
    _case(
        "总结论文《Attention Is All You Need》的核心方法",
        {"intent": "summarize_paper", "paper_title": "Attention Is All You Need"},
        intent="summarize_paper",
        paper_title="Attention Is All You Need",
        topic=None,
    ),
    _case(
        "查找论文《Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks》及相关证据",
        _search(
            None,
            paper_title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        ),
        intent="search_papers",
        paper_title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        topic=None,
    ),
    _case(
        "查找 DOI 10.1145/3397271.3401075 对应的论文",
        _search(None, paper_title="10.1145/3397271.3401075"),
        intent="search_papers",
        paper_title="10.1145/3397271.3401075",
    ),
    _case(
        "今天天气怎么样？",
        {"intent": "clarify", "clarification_question": "请提供一个学术研究问题。"},
        intent="clarify",
        topic=None,
    ),
    _case(
        "Find papers on memory-efficient LLM training and write a review",
        _search("memory-efficient LLM training"),
        intent="search_papers",
        topic="memory-efficient LLM training",
    ),
    _case(
        "I need a literature review of memory-efficient LLM training",
        _search("memory-efficient LLM training"),
        intent="search_papers",
        topic="memory-efficient LLM training",
    ),
    _case(
        "Search for recent work on diffusion model distillation and summarize the key methods",
        _search("diffusion model distillation"),
        intent="search_papers",
        topic="diffusion model distillation",
    ),
    _case(
        "Compare causal inference with representation learning",
        _search("causal inference and representation learning"),
        intent="search_papers",
        topic="causal inference and representation learning",
    ),
    _case(
        "Find research about neural search",
        _search("neural search"),
        intent="search_papers",
        topic="neural search",
    ),
    _case(
        "Find work on literature review methodology",
        _search("literature review methodology"),
        intent="search_papers",
        topic="literature review methodology",
    ),
    _case(
        'Summarize the paper "A General Research Title"',
        {"intent": "summarize_paper", "paper_title": "A General Research Title"},
        intent="summarize_paper",
        paper_title="A General Research Title",
    ),
    _case(
        "Find papers by Yoshua Bengio about deep learning",
        _search("deep learning", author="Yoshua Bengio"),
        intent="search_papers",
        topic="deep learning",
        author="Yoshua Bengio",
    ),
    _case(
        "Search for robot learning work from MIT",
        _search("robot learning", organization="MIT"),
        intent="search_papers",
        topic="robot learning",
        organization="MIT",
    ),
    _case(
        "Find retrieval papers published in 2020",
        _search("retrieval", year=2020),
        intent="search_papers",
        topic="retrieval",
        year=2020,
    ),
    _case(
        "Find robot learning papers since 2021",
        _search("robot learning", year_from=2021, year_is_lower_bound=True),
        intent="search_papers",
        topic="robot learning",
        year_from=2021,
    ),
    _case(
        "Review medical retrieval studies from 2018 to 2022",
        _search("medical retrieval", year_from=2018, year_to=2022),
        intent="search_papers",
        topic="medical retrieval",
        year_from=2018,
        year_to=2022,
    ),
    _case(
        "Find multimodal hallucination papers from the past 3 years",
        _search(
            "multimodal hallucination",
            year_from=CURRENT_YEAR - 2,
            year_to=CURRENT_YEAR,
            year_is_lower_bound=True,
        ),
        intent="search_papers",
        topic="multimodal hallucination",
        year_from=CURRENT_YEAR - 2,
        year_to=CURRENT_YEAR,
    ),
    _case(
        "Find 12 papers about multilingual retrieval",
        _search("multilingual retrieval", count=12),
        intent="search_papers",
        topic="multilingual retrieval",
        count=12,
    ),
    _case(
        "Give me ten papers about evidence-grounded generation",
        _search("evidence-grounded generation", count=10),
        intent="search_papers",
        topic="evidence-grounded generation",
        count=10,
    ),
    _case(
        "Find knowledge distillation papers with at least 50 citations",
        _search("knowledge distillation", citation_count=50),
        intent="search_papers",
        topic="knowledge distillation",
        citation_count=50,
    ),
    _case(
        "Search cs.CL papers on retrieval augmented generation",
        _search("retrieval augmented generation", category="cs.CL"),
        intent="search_papers",
        topic="retrieval augmented generation",
        category="cs.CL",
    ),
    _case(
        "Search NLP papers on factual consistency",
        _search("factual consistency", category="NLP"),
        intent="search_papers",
        topic="factual consistency",
        category="cs.CL",
    ),
    _case(
        "Search my local indexed papers for sparse retrieval",
        {"intent": "query_local_db", "question": "sparse retrieval"},
        intent="query_local_db",
        topic=None,
    ),
    _case(
        "Book me a flight tomorrow",
        {"intent": "clarify", "clarification_question": "Please provide a scholarly research task."},
        intent="clarify",
        topic=None,
    ),
    _case(
        "帮我找 RAG for clinical QA 的相关研究",
        _search("RAG for clinical QA"),
        intent="search_papers",
        topic="RAG for clinical QA",
    ),
    _case(
        "梳理 Qwen 的 KV cache compression 方法",
        _search("Qwen 的 KV cache compression"),
        intent="search_papers",
        topic="Qwen 的 KV cache compression",
    ),
    _case(
        "Compare LoRA 和 full fine-tuning 并写综述",
        _search("LoRA 和 full fine-tuning"),
        intent="search_papers",
        topic="LoRA 和 full fine-tuning",
    ),
    _case(
        "找 USTC 关于多智能体协作的论文",
        _search("多智能体协作", organization="USTC"),
        intent="search_papers",
        topic="多智能体协作",
        organization="USTC",
    ),
    _case(
        "Find papers about C++ code generation",
        _search("C++ code generation"),
        intent="search_papers",
        topic="C++ code generation",
    ),
    _case(
        "Find work on F1-score calibration for imbalanced classification",
        _search("F1-score calibration for imbalanced classification"),
        intent="search_papers",
        topic="F1-score calibration for imbalanced classification",
    ),
]


@pytest.mark.parametrize(("query", "payload", "expected"), INTENT_CASES)
def test_llm_intent_contract_matrix(
    query: str,
    payload: dict[str, object],
    expected: dict[str, object],
) -> None:
    model = StubChatModel(json.dumps(payload, ensure_ascii=False))
    planner = LlmResearchIntentPlanner(model, model="fixture-intent-model")

    normalized, plan = build_project_plan(query, intent_planner=planner)

    for field_name, expected_value in expected.items():
        assert normalized.get(field_name) == expected_value
    assert "llm_intent_planner_used" in normalized["risk_flags"]
    assert normalized["normalization_trace"][-1]["decision"] == "llm_payload_accepted"
    assert len(model.calls) == 1
    if normalized["intent"] == "search_papers":
        discover = next(step for step in plan if step["kind"] == "discover")
        for field_name in (
            "topic",
            "paper_title",
            "author",
            "organization",
            "year",
            "year_from",
            "year_to",
            "category",
            "count",
        ):
            if normalized.get(field_name) is not None:
                assert discover["inputs"].get(field_name) == normalized[field_name]


def test_identifier_contract_routes_exact_ids_through_bibliographic_lookup() -> None:
    instruction = intent_planner_instruction()

    assert "DOI" in instruction
    assert "arXiv ID" in instruction
    assert "place that identifier verbatim in paper_title" in instruction


def test_ungrounded_model_fields_are_rejected_before_fallback() -> None:
    query = "Find graph neural network papers"
    model = StubChatModel(
        json.dumps(
            _search(
                "quantum computing",
                paper_title="An Invented Paper",
                author="Ada Lovelace",
                organization="MIT",
                year=2020,
                category="cs.CR",
                count=50,
            )
        )
    )

    normalized, _ = build_project_plan(
        query,
        intent_planner=LlmResearchIntentPlanner(model),
    )

    assert normalized["topic"] == "graph neural network"
    assert normalized["paper_title"] is None
    assert normalized["author"] is None
    assert normalized["organization"] is None
    assert normalized["year"] is None
    assert normalized["category"] is None
    assert normalized["count"] is None
    assert "intent_planner_fallback_used" in normalized["risk_flags"]
    assert any(
        item.get("decision") == "topic_compacted"
        for item in normalized["normalization_trace"]
    )


def test_partially_ungrounded_fields_are_removed_without_losing_valid_topic() -> None:
    query = "Find papers on graph neural networks"
    model = StubChatModel(json.dumps(_search("graph neural networks", organization="MIT", count=99)))

    normalized, _ = build_project_plan(query, intent_planner=LlmResearchIntentPlanner(model))

    assert normalized["topic"] == "graph neural networks"
    assert normalized["organization"] is None
    assert normalized["count"] is None
    assert "planner_ungrounded_organization_rejected" in normalized["risk_flags"]
    assert "planner_ungrounded_count_rejected" in normalized["risk_flags"]


def test_invalid_json_is_repaired_at_most_once() -> None:
    model = StubChatModel(
        "not json",
        json.dumps(_search("sparse retrieval")),
    )

    normalized, _ = build_project_plan(
        "Find papers on sparse retrieval",
        intent_planner=LlmResearchIntentPlanner(model, max_repair_attempts=1),
    )

    assert normalized["topic"] == "sparse retrieval"
    assert "planner_json_repaired" in normalized["risk_flags"]
    assert len(model.calls) == 2


def test_invalid_json_after_one_repair_uses_fallback_without_more_calls() -> None:
    model = StubChatModel("not json", "still not json")

    normalized, _ = build_project_plan(
        "Find papers on sparse retrieval",
        intent_planner=LlmResearchIntentPlanner(model, max_repair_attempts=1),
    )

    assert normalized["topic"] == "sparse retrieval"
    assert "intent_planner_fallback_used" in normalized["risk_flags"]
    assert len(model.calls) == 2


def test_model_exception_uses_safe_fallback() -> None:
    model = StubChatModel(TimeoutError("secret provider response"))

    normalized, _ = build_project_plan(
        "Find papers on robust retrieval",
        intent_planner=LlmResearchIntentPlanner(model),
    )

    assert normalized["topic"] == "robust retrieval"
    assert "intent_planner_fallback_used" in normalized["risk_flags"]
    trace_text = json.dumps(normalized["normalization_trace"], ensure_ascii=False)
    assert "secret provider response" not in trace_text
    assert len(model.calls) == 1


def test_successful_model_topic_is_not_overridden_by_fallback_title_rule() -> None:
    query = "我最近在做“长上下文大模型的位置编码”这个方向，帮我找找相关论文"
    model = StubChatModel(
        json.dumps(_search("长上下文大模型的位置编码"), ensure_ascii=False)
    )

    normalized, _ = build_project_plan(query, intent_planner=LlmResearchIntentPlanner(model))

    assert normalized["topic"] == "长上下文大模型的位置编码"
    assert normalized["paper_title"] is None
    assert "deterministic_explicit_title" not in normalized["risk_flags"]


def test_approved_plan_reuses_structured_intent_without_a_second_model_call() -> None:
    query = "Find papers on memory-efficient LLM training and write a review"
    model = StubChatModel(json.dumps(_search("memory-efficient LLM training")))
    _, plan = build_project_plan(query, intent_planner=LlmResearchIntentPlanner(model))

    with patch(
        "deepresearch.research_run_service.default_research_intent_planner",
        side_effect=AssertionError("execution must reuse approved intent"),
    ):
        result = _planning_output(query, {}, plan)

    assert result["normalized_request"]["topic"] == "memory-efficient LLM training"
    assert "approved_plan_structured_intent_reused" in result["normalized_request"]["risk_flags"]
    assert len(model.calls) == 1


def test_grounding_canonicalizes_wrong_relative_window_values() -> None:
    query = "Find retrieval papers from the past 3 years"
    payload, rejected = ground_planner_payload(
        query,
        _search("retrieval", year_from=2010, year_to=2012, year_is_lower_bound=True),
    )

    assert payload["year_from"] == CURRENT_YEAR - 2
    assert payload["year_to"] == CURRENT_YEAR
    assert "year_from" not in rejected
    assert "year_to" not in rejected


@pytest.mark.parametrize(
    ("dirty_topic", "expected_topic"),
    [
        ("图神经网络在药物发现中的文献 并", "图神经网络在药物发现中"),
        ("联邦学习隐私攻击 然后", "联邦学习隐私攻击"),
        ("work diffusion model distillation summarize key methods", None),
        ("literature review memory-efficient LLM training", None),
    ],
)
def test_task_residue_is_normalized_or_rejected_generically(
    dirty_topic: str,
    expected_topic: str | None,
) -> None:
    query = f"请查找 {dirty_topic}"

    payload, rejected = ground_planner_payload(query, _search(dirty_topic))

    assert payload["topic"] == expected_topic
    assert ("topic" in rejected) is (expected_topic is None)


def test_context_can_ground_an_inherited_topic_but_not_an_old_organization() -> None:
    query = "只看近三年的"
    context = "上一轮研究主题是稀疏检索，机构限制是 MIT。"
    model = StubChatModel(
        json.dumps(
            _search(
                "稀疏检索",
                organization="MIT",
                year_from=CURRENT_YEAR - 2,
                year_to=CURRENT_YEAR,
                year_is_lower_bound=True,
            ),
            ensure_ascii=False,
        )
    )

    outcome = LlmResearchIntentPlanner(model).plan(query, context=context)

    assert outcome.succeeded
    assert outcome.payload["topic"] == "稀疏检索"
    assert outcome.payload["organization"] is None
    assert "organization" in outcome.rejected_fields
    assert outcome.payload["year_from"] == CURRENT_YEAR - 2
    assert outcome.payload["year_to"] == CURRENT_YEAR


def test_context_sent_to_model_is_bounded() -> None:
    model = StubChatModel(json.dumps(_search("sparse retrieval")))
    context = "prefix-that-must-be-truncated " + ("x" * 5000) + " sparse retrieval"

    outcome = LlmResearchIntentPlanner(model).plan("继续这个主题", context=context)

    assert outcome.succeeded
    rendered_prompt = str(model.calls[0])
    assert "prefix-that-must-be-truncated" not in rendered_prompt
    assert len(rendered_prompt) < 15000


def test_chinese_from_year_is_a_grounded_lower_bound() -> None:
    query = "查找从 2020 年开始的证据检索论文"

    payload, rejected = ground_planner_payload(
        query,
        _search("证据检索", year_from=2020, year_is_lower_bound=True),
    )

    assert payload["year_from"] == 2020
    assert payload["year_is_lower_bound"] is True
    assert "year_is_lower_bound" not in rejected


def test_model_topic_with_task_scaffolding_is_not_accepted_as_structured_topic() -> None:
    query = "Find papers on memory-efficient LLM training and write a review"
    model = StubChatModel(json.dumps(_search(query)))

    normalized, _ = build_project_plan(query, intent_planner=LlmResearchIntentPlanner(model))

    assert normalized["topic"] == "memory-efficient llm training"
    assert "intent_planner_fallback_used" in normalized["risk_flags"]


def test_generic_paper_suffix_is_removed_from_model_topic() -> None:
    query = "帮我找 RAG 在临床问答中的论文并写综述"
    model = StubChatModel(
        json.dumps(_search("RAG 在临床问答中的论文"), ensure_ascii=False)
    )

    normalized, _ = build_project_plan(query, intent_planner=LlmResearchIntentPlanner(model))

    assert normalized["topic"] == "RAG 在临床问答中"
    assert "planner_topic_normalized" in normalized["risk_flags"]


def test_relative_window_is_canonicalized_before_project_plan() -> None:
    query = "找近三年的多模态幻觉检测论文"
    model = StubChatModel(
        json.dumps(
            _search(
                "多模态幻觉检测",
                year_from=CURRENT_YEAR - 3,
                year_to=CURRENT_YEAR,
                year_is_lower_bound=True,
            ),
            ensure_ascii=False,
        )
    )

    normalized, _ = build_project_plan(query, intent_planner=LlmResearchIntentPlanner(model))

    assert normalized["year_from"] == CURRENT_YEAR - 2
    assert normalized["year_to"] == CURRENT_YEAR
    assert "planner_year_from_normalized" in normalized["risk_flags"]
