from __future__ import annotations

import pytest

from deepresearch.application.agent_routing import route_agent_turn


@pytest.mark.parametrize(
    "query",
    [
        "请做一份关于检索增强生成的文献综述",
        "Compare the key papers and research trends in long-context evaluation",
        "梳理最近五年多模态检索的代表性研究工作",
        "Run a systematic review of evidence-grounded question answering",
        "列出 8 篇相关论文",
        "请梳理这个研究方向的近期研究进展并整理成综述",
    ],
)
def test_corpus_level_research_uses_durable_route(query: str) -> None:
    decision = route_agent_turn(query, {"intent": "search_papers"})
    assert decision.route == "deep_research"
    assert decision.signals


@pytest.mark.parametrize(
    ("query", "intent"),
    [
        ("解释一下刚才的结论", "search_papers"),
        ("总结这篇论文", "summarize_paper"),
        ("请补充具体主题", "clarify"),
        ("find one paper about retrieval", "search_papers"),
        ("请总结这篇综述", "search_papers"),
    ],
)
def test_narrow_or_followup_turns_stay_on_conversation_route(query: str, intent: str) -> None:
    assert route_agent_turn(query, {"intent": intent}).route == "conversation"


def test_router_trace_is_topic_neutral_and_auditable() -> None:
    trace = route_agent_turn(
        "Summarize and compare the literature on a research area",
        {"intent": "search_papers"},
    ).as_trace()
    assert trace["stage"] == "agent_router"
    assert trace["decision"] == "deep_research"
    assert 0 <= trace["confidence"] <= 1
