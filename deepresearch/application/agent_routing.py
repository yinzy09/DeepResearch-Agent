"""Policy routing for the single conversational agent entrypoint.

The router chooses an execution *depth*, not a product surface.  Users always
talk to one agent; explicit corpus-level synthesis work is delegated to the
durable research workflow while narrower turns stay on the low-latency graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal


AgentExecutionRoute = Literal["conversation", "deep_research"]


@dataclass(frozen=True)
class AgentRouteDecision:
    route: AgentExecutionRoute
    reason: str
    confidence: float
    signals: tuple[str, ...] = ()

    def as_trace(self) -> dict[str, Any]:
        return {
            "stage": "agent_router",
            "decision": self.route,
            "reason": self.reason,
            "confidence": self.confidence,
            "signals": list(self.signals),
        }


_EXPLICIT_DEEP_RESEARCH = re.compile(
    r"(?:深度研究|深度调研|全面调研|研究进展|系统(?:性)?综述|文献综述|范围综述|综述|调研报告|"
    r"deep[ -]?research|systematic review|scoping review|literature review|research report|"
    r"research progress|research overview|state of the art)",
    re.IGNORECASE,
)
_SINGLE_ARTIFACT = re.compile(
    r"(?:(?:这|该)篇(?:论文|文章|综述)?|this (?:paper|article|review)|the (?:paper|article))",
    re.IGNORECASE,
)
_SINGLE_ARTIFACT_ACTION = re.compile(r"(?:总结|概括|解读|summari[sz]e|explain|review)", re.IGNORECASE)
_SCHOLARLY_CORPUS = re.compile(
    r"(?:论文|文献|研究证据|学术研究|研究工作|papers?|publications?|literature|studies|evidence)",
    re.IGNORECASE,
)
_SYNTHESIS_WORK = re.compile(
    r"(?:综述|总结|汇总|综合|梳理|对比|比较|归纳|进展|现状|趋势|格局|脉络|代表性|关键|"
    r"review|survey|synthesi[sz]e|summari[sz]e|compare|comparison|landscape|"
    r"state of the art|trend|representative|seminal|key works?)",
    re.IGNORECASE,
)
_BROAD_SCOPE = re.compile(
    r"(?:近\s*\d+\s*年|最近\s*\d+\s*年|不同(?:方法|路线|研究)|主要(?:方法|路线|方向)|"
    r"近年来|当前|最新|across|over the (?:last|past) \d+ years?|recent years?)",
    re.IGNORECASE,
)
_REQUESTED_PAPER_COUNT = re.compile(
    r"(?:\b(?:top\s*)?(\d{1,3})\s*(?:papers?|studies|articles|publications)\b|"
    r"(?:找|推荐|列出|给我)?\s*(\d{1,3})\s*(?:篇|个))",
    re.IGNORECASE,
)


def _requested_count(query: str, normalized_request: dict[str, Any]) -> int | None:
    raw = normalized_request.get("count")
    try:
        normalized_count = int(raw) if raw not in (None, "") else None
    except (TypeError, ValueError):
        normalized_count = None
    match = _REQUESTED_PAPER_COUNT.search(query)
    if match:
        return int(next(value for value in match.groups() if value is not None))
    return normalized_count


def route_agent_turn(query: str, normalized_request: dict[str, Any] | None = None) -> AgentRouteDecision:
    """Choose latency-oriented conversation or durable deep research.

    The policy is intentionally topic-neutral.  It reacts to the requested
    research shape (corpus synthesis, breadth, and result volume), never to a
    benchmark topic or a named example.
    """

    text = " ".join(str(query or "").split())
    normalized = normalized_request or {}
    intent = str(normalized.get("intent") or "").strip().lower()

    if intent in {"clarify", "query_local_db", "summarize_paper"}:
        return AgentRouteDecision(
            route="conversation",
            reason="specialized conversational intent",
            confidence=0.98,
            signals=(f"intent:{intent}",),
        )

    if _SINGLE_ARTIFACT.search(text) and _SINGLE_ARTIFACT_ACTION.search(text):
        return AgentRouteDecision(
            route="conversation",
            reason="single-artifact conversational task",
            confidence=0.95,
            signals=("single_artifact",),
        )

    if _EXPLICIT_DEEP_RESEARCH.search(text):
        return AgentRouteDecision(
            route="deep_research",
            reason="explicit deep-research deliverable",
            confidence=0.99,
            signals=("explicit_deep_research",),
        )

    corpus = bool(_SCHOLARLY_CORPUS.search(text))
    synthesis = bool(_SYNTHESIS_WORK.search(text))
    broad_scope = bool(_BROAD_SCOPE.search(text))
    count = _requested_count(text, normalized)

    if corpus and synthesis:
        signals = ["scholarly_corpus", "cross_source_synthesis"]
        if broad_scope:
            signals.append("broad_scope")
        return AgentRouteDecision(
            route="deep_research",
            reason="multi-source scholarly synthesis",
            confidence=0.94 if broad_scope else 0.9,
            signals=tuple(signals),
        )

    if corpus and broad_scope:
        return AgentRouteDecision(
            route="deep_research",
            reason="broad scholarly landscape request",
            confidence=0.86,
            signals=("scholarly_corpus", "broad_scope"),
        )

    if corpus and count is not None and count >= 5:
        return AgentRouteDecision(
            route="deep_research",
            reason="requested result volume benefits from durable research",
            confidence=0.88,
            signals=("scholarly_corpus", "result_volume"),
        )

    return AgentRouteDecision(
        route="conversation",
        reason="low-latency turn",
        confidence=0.82,
        signals=("fast_path",),
    )


__all__ = ["AgentExecutionRoute", "AgentRouteDecision", "route_agent_turn"]
