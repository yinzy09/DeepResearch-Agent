import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config_rules import match_domain_profile, match_known_organization, normalize_domain_topic

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_NORMALIZATION_POLICY_CONFIG = ROOT_DIR / "configs" / "normalization_policy.json"

FALLBACK_POLICY: dict[str, Any] = {
    "defaults": {
        "count": 3,
        "max_count": 10,
        "max_citation_count": 100000,
        "sort_mode": "relevance_then_recency",
        "rewrite_limit": 1,
        "min_relevance_score": 0.35,
    },
    "category_aliases": {
        "computer vision": "cs.CV",
        "vision": "cs.CV",
        "cv": "cs.CV",
        "nlp": "cs.CL",
        "natural language processing": "cs.CL",
        "computational linguistics": "cs.CL",
        "machine learning": "cs.LG",
        "ml": "cs.LG",
        "reinforcement learning": "cs.LG",
        "robotics": "cs.RO",
        "robot": "cs.RO",
        "multimodal": "cs.MM",
        "multi-modal": "cs.MM",
        "artificial intelligence": "cs.AI",
        "ai": "cs.AI",
        "information retrieval": "cs.IR",
        "security": "cs.CR",
        "cryptography": "cs.CR",
        "drone": "cs.RO",
        "drones": "cs.RO",
        "uav": "cs.RO",
        "autonomous driving": "cs.RO",
        "self-driving": "cs.RO",
    },
}

DEFAULT_COUNT = int(FALLBACK_POLICY["defaults"]["count"])
MAX_COUNT = int(FALLBACK_POLICY["defaults"]["max_count"])
MAX_CITATION_COUNT = int(FALLBACK_POLICY["defaults"]["max_citation_count"])
CURRENT_YEAR = datetime.now(timezone.utc).year
DEFAULT_SORT_MODE = str(FALLBACK_POLICY["defaults"]["sort_mode"])
DEFAULT_REWRITE_LIMIT = int(FALLBACK_POLICY["defaults"]["rewrite_limit"])
DEFAULT_MIN_RELEVANCE = float(FALLBACK_POLICY["defaults"]["min_relevance_score"])

ALLOWED_INTENTS = {"search_papers", "query_local_db", "summarize_paper", "clarify"}
ARXIV_CATEGORY_PATTERN = re.compile(
    r"\b(?:astro-ph|cond-mat|cs|econ|eess|math|physics|q-bio|q-fin|stat)(?:\.[A-Za-z\-]+)?\b",
    re.IGNORECASE,
)
TITLE_CUE_PATTERN = re.compile(
    r"(?:\b(?:paper|article|study|work|title|titled|called|named)\b|论文|文章|题为|名为)",
    re.IGNORECASE,
)
QUOTED_SPAN_PATTERNS = (
    re.compile(r'"([^"\r\n]{3,240})"'),
    re.compile(r"“([^”\r\n]{3,240})”"),
    re.compile(r"《([^》\r\n]{2,240})》"),
)


@dataclass(frozen=True)
class HarnessDecision:
    should_call_agent: bool
    intent: str
    topic: str | None
    paper_title: str | None
    author: str | None
    year: int | None
    category: str | None
    citation_count: int
    count: int
    reason: str
    normalized_query: str
    signals: dict[str, Any] = field(default_factory=dict)
    latency_seconds: float = 0.0


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _safe_int(value: object) -> int | None:
    try:
        return int(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _safe_float(value: object) -> float | None:
    try:
        return float(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _clean_optional_text(value: object, max_length: int | None = None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).replace("\u3000", " ").split()).strip(" []{}\"'`.,!?;:()[]")
    if not cleaned:
        return None
    if max_length and len(cleaned) > max_length:
        return cleaned[:max_length].rstrip()
    return cleaned


def _clean_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [str(item).strip() for item in values if str(item or "").strip()]


@lru_cache(maxsize=1)
def normalization_policy() -> dict[str, Any]:
    path = Path(os.getenv("NORMALIZATION_POLICY_CONFIG", str(DEFAULT_NORMALIZATION_POLICY_CONFIG)))
    payload = _load_json(path)
    defaults = dict(FALLBACK_POLICY["defaults"])
    if isinstance(payload.get("defaults"), dict):
        defaults.update({key: value for key, value in payload["defaults"].items() if value not in (None, "")})
    aliases = dict(FALLBACK_POLICY["category_aliases"])
    if isinstance(payload.get("category_aliases"), dict):
        aliases.update({str(key).strip().lower(): str(value).strip() for key, value in payload["category_aliases"].items()})
    return {"defaults": defaults, "category_aliases": aliases}


def _defaults() -> dict[str, Any]:
    return normalization_policy()["defaults"]


def _trace(stage: str, decision: str, **fields: Any) -> dict[str, Any]:
    return {"stage": stage, "decision": decision, **fields}


def _base_request(
    *,
    intent: str,
    question: str | None,
    topic: str | None,
    paper_title: str | None,
    author: str | None,
    organization: str | None,
    year: int | None,
    year_from: int | None,
    year_to: int | None,
    year_is_lower_bound: bool | None,
    category: str | None,
    category_strict: bool,
    citation_count: int,
    count: int | None,
    ignored_intents: list[str],
    risk_flags: list[str],
    final_mode: str,
    response: str | None,
    normalization_trace: list[dict[str, Any]],
) -> dict[str, Any]:
    defaults = _defaults()
    return {
        "intent": intent,
        "question": question,
        "topic": topic,
        "paper_title": paper_title,
        "author": author,
        "organization": organization,
        "year": year,
        "year_from": year_from,
        "year_to": year_to,
        "year_is_lower_bound": year_is_lower_bound,
        "category": category,
        "category_strict": category_strict,
        "citation_count": citation_count,
        "count": count,
        "sort_mode": defaults.get("sort_mode", DEFAULT_SORT_MODE) if intent == "search_papers" else None,
        "rewrite_limit": int(defaults.get("rewrite_limit", DEFAULT_REWRITE_LIMIT)) if intent == "search_papers" else 0,
        "min_relevance_score": (
            float(defaults.get("min_relevance_score", DEFAULT_MIN_RELEVANCE))
            if intent == "search_papers"
            else None
        ),
        "ignored_intents": ignored_intents,
        "risk_flags": list(dict.fromkeys(risk_flags)),
        "normalization_trace": normalization_trace,
        "final_mode": final_mode,
        "response": response,
    }


def _clarification(
    message: str,
    *,
    ignored_intents: list[str],
    risk_flags: list[str],
    normalization_trace: list[dict[str, Any]],
) -> dict[str, Any]:
    normalization_trace.append(_trace("normalizer.final", "clarify", reason=message))
    return _base_request(
        intent="clarify",
        question=None,
        topic=None,
        paper_title=None,
        author=None,
        organization=None,
        year=None,
        year_from=None,
        year_to=None,
        year_is_lower_bound=None,
        category=None,
        category_strict=False,
        citation_count=0,
        count=None,
        ignored_intents=ignored_intents,
        risk_flags=risk_flags,
        final_mode="passthrough",
        response=message,
        normalization_trace=normalization_trace,
    )


def _llm_required_request(raw_query: str, normalization_trace: list[dict[str, Any]]) -> dict[str, Any]:
    normalization_trace.append(
        _trace(
            "normalizer.route",
            "defer_to_llm_planner",
            reason="no_structured_planner_payload",
        )
    )
    defaults = _defaults()
    explicit_title = _extract_explicit_paper_title(raw_query)
    if explicit_title:
        normalization_trace.append(
            _trace("normalizer.deterministic", "explicit_paper_title", title_chars=len(explicit_title))
        )
    return _base_request(
        intent="search_papers",
        question=raw_query,
        topic=None,
        paper_title=explicit_title,
        author=None,
        organization=None,
        year=None,
        year_from=None,
        year_to=None,
        year_is_lower_bound=None,
        category=None,
        category_strict=False,
        citation_count=0,
        count=int(defaults.get("count", DEFAULT_COUNT)),
        ignored_intents=[],
        risk_flags=[
            "normalizer_no_structured_payload",
            "llm_structured_intent_required",
            "preflight_requires_llm_planner",
            *(["deterministic_explicit_title"] if explicit_title else []),
        ],
        final_mode="synthesize",
        response=None,
        normalization_trace=normalization_trace,
    )


def _extract_explicit_paper_title(query: str) -> str | None:
    """Extract only high-precision, explicitly marked paper titles."""

    text = " ".join(str(query or "").split())
    for pattern in QUOTED_SPAN_PATTERNS:
        for match in pattern.finditer(text):
            context = text[max(0, match.start() - 60) : min(len(text), match.end() + 40)]
            if not TITLE_CUE_PATTERN.search(context):
                continue
            candidate = " ".join(match.group(1).split()).strip(" .,:;，。；：")
            if candidate:
                return candidate
    return None


def _normalize_count(value: object, risk_flags: list[str]) -> int:
    defaults = _defaults()
    default_count = int(defaults.get("count", DEFAULT_COUNT))
    max_count = int(defaults.get("max_count", MAX_COUNT))
    parsed = _safe_int(value)
    if parsed is None:
        return default_count
    bounded = max(1, min(parsed, max_count))
    if bounded != parsed:
        risk_flags.append(f"count_capped_to_{bounded}")
    return bounded


def _normalize_year(value: object, risk_flags: list[str]) -> int | None:
    parsed = _safe_int(value)
    if parsed is None:
        return None
    if parsed < 1991 or parsed > CURRENT_YEAR + 1:
        risk_flags.append("year_out_of_range_reset")
        return None
    return parsed


def _normalize_citation_count(value: object, risk_flags: list[str]) -> int:
    defaults = _defaults()
    max_citations = int(defaults.get("max_citation_count", MAX_CITATION_COUNT))
    parsed = _safe_int(value)
    if parsed is None:
        return 0
    bounded = max(0, min(parsed, max_citations))
    if bounded != parsed:
        risk_flags.append(f"citation_count_capped_to_{bounded}")
    return bounded


def _normalize_category(value: object, risk_flags: list[str]) -> tuple[str | None, bool]:
    cleaned = _clean_optional_text(value, max_length=40)
    if not cleaned:
        return None, False
    lowered = cleaned.lower()
    alias = normalization_policy()["category_aliases"].get(lowered)
    if alias:
        risk_flags.append(f"category_normalized_to_{alias}")
        return alias, True
    explicit = ARXIV_CATEGORY_PATTERN.search(cleaned)
    if explicit:
        token = explicit.group(0)
        parts = token.split(".", 1)
        if len(parts) == 2:
            return f"{parts[0].lower()}.{parts[1].upper()}", True
        return parts[0].lower(), True
    risk_flags.append("category_unrecognized_from_planner")
    return cleaned, True


def _normalize_organization(value: object, normalization_trace: list[dict[str, Any]]) -> str | None:
    cleaned = _clean_optional_text(value, max_length=180)
    if not cleaned:
        return None
    canonical = match_known_organization(cleaned)
    if canonical and canonical != cleaned:
        normalization_trace.append(
            _trace("normalizer.policy", "organization_canonicalized", source=cleaned, canonical=canonical)
        )
    return canonical or cleaned


def _apply_domain_policy(
    raw_query: str,
    topic: str | None,
    category: str | None,
    category_strict: bool,
    risk_flags: list[str],
    normalization_trace: list[dict[str, Any]],
) -> tuple[str | None, str | None, bool]:
    matched = match_domain_profile(raw_query, topic)
    if not matched:
        return topic, category, category_strict

    profile_name, profile = matched
    normalized_topic = normalize_domain_topic(profile, topic, raw_query)
    if normalized_topic != topic:
        normalization_trace.append(
            _trace("normalizer.policy", "topic_normalized", profile=profile_name, before=topic, after=normalized_topic)
        )
        risk_flags.append(f"topic_normalized_by_{profile_name}_profile")

    default_category = _clean_optional_text(profile.get("default_category"), max_length=40)
    if not category and default_category:
        category = default_category
        category_strict = False
        normalization_trace.append(
            _trace("normalizer.policy", "category_defaulted", profile=profile_name, category=default_category)
        )
        risk_flags.append(f"category_defaulted_to_{default_category}_for_{profile_name}_query")

    return normalized_topic, category, category_strict


def _normalize_planner_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "intent": str(payload.get("intent") or "").strip().lower(),
        "topic": _clean_optional_text(payload.get("topic"), max_length=260),
        "paper_title": _clean_optional_text(payload.get("paper_title"), max_length=240),
        "author": _clean_optional_text(payload.get("author"), max_length=120),
        "organization": payload.get("organization"),
        "question": _clean_optional_text(payload.get("question"), max_length=1000),
        "clarification_question": _clean_optional_text(payload.get("clarification_question"), max_length=300),
        "category": payload.get("category"),
        "count": payload.get("count"),
        "year": payload.get("year"),
        "year_from": payload.get("year_from"),
        "year_to": payload.get("year_to"),
        "year_is_lower_bound": payload.get("year_is_lower_bound"),
        "citation_count": payload.get("citation_count"),
        "ignored_intents": _clean_list(payload.get("ignored_intents")),
    }


def build_structured_request(raw_query: str, planner_payload: dict | None = None) -> dict:
    query = " ".join(str(raw_query or "").replace("\u3000", " ").split())
    payload = planner_payload or {}
    normalization_trace = [
        _trace(
            "normalizer.input",
            "received",
            has_planner_payload=bool(payload),
            planner_consulted=bool(payload.get("_planner_consulted")),
            query_chars=len(query),
        )
    ]
    if not payload or not payload.get("_planner_consulted"):
        return _llm_required_request(query, normalization_trace)

    risk_flags: list[str] = []
    cleaned_payload = _normalize_planner_payload(payload)
    ignored_intents = cleaned_payload["ignored_intents"]
    if ignored_intents:
        risk_flags.append("ignored_non_research_intents")

    intent = cleaned_payload["intent"]
    if intent not in ALLOWED_INTENTS:
        risk_flags.append("planner_intent_invalid")
        return _clarification(
            "Please clarify the research task you want me to perform.",
            ignored_intents=ignored_intents,
            risk_flags=risk_flags,
            normalization_trace=normalization_trace,
        )

    if intent == "clarify":
        return _clarification(
            cleaned_payload["clarification_question"] or "Please clarify the paper topic, title, author, or category.",
            ignored_intents=ignored_intents,
            risk_flags=risk_flags,
            normalization_trace=normalization_trace,
        )

    question = cleaned_payload["question"] or query
    topic = cleaned_payload["topic"]
    paper_title = cleaned_payload["paper_title"]
    author = cleaned_payload["author"]
    organization = _normalize_organization(cleaned_payload["organization"], normalization_trace)
    year = _normalize_year(cleaned_payload["year"], risk_flags)
    year_from = _normalize_year(cleaned_payload["year_from"], risk_flags)
    year_to = _normalize_year(cleaned_payload["year_to"], risk_flags)
    year_is_lower_bound = (
        bool(cleaned_payload["year_is_lower_bound"])
        if cleaned_payload["year_is_lower_bound"] is not None
        else None
    )
    if year_from is not None and year_to is not None and year_from > year_to:
        risk_flags.append("planner_year_range_invalid")
        year_from = None
        year_to = None
    citation_count = _normalize_citation_count(cleaned_payload["citation_count"], risk_flags)
    count = _normalize_count(cleaned_payload["count"], risk_flags)
    category, category_strict = _normalize_category(cleaned_payload["category"], risk_flags)
    topic, category, category_strict = _apply_domain_policy(
        query,
        topic,
        category,
        category_strict,
        risk_flags,
        normalization_trace,
    )

    normalization_trace.append(
        _trace(
            "normalizer.schema",
            "planner_payload_validated",
            intent=intent,
            has_topic=bool(topic),
            has_paper_title=bool(paper_title),
            has_organization=bool(organization),
            has_category=bool(category),
        )
    )

    if intent == "query_local_db":
        normalization_trace.append(_trace("normalizer.final", "local_db_request_ready"))
        return _base_request(
            intent="query_local_db",
            question=question,
            topic=None,
            paper_title=None,
            author=None,
            organization=None,
            year=None,
            year_from=None,
            year_to=None,
            year_is_lower_bound=None,
            category=None,
            category_strict=False,
            citation_count=0,
            count=None,
            ignored_intents=ignored_intents,
            risk_flags=risk_flags,
            final_mode="synthesize",
            response=None,
            normalization_trace=normalization_trace,
        )

    if intent == "summarize_paper":
        if not paper_title:
            risk_flags.append("summary_missing_paper_title")
            return _clarification(
                "Please specify the paper title you want summarized.",
                ignored_intents=ignored_intents,
                risk_flags=risk_flags,
                normalization_trace=normalization_trace,
            )
        normalization_trace.append(_trace("normalizer.final", "summary_request_ready"))
        return _base_request(
            intent="summarize_paper",
            question=None,
            topic=None,
            paper_title=paper_title,
            author=None,
            organization=None,
            year=None,
            year_from=None,
            year_to=None,
            year_is_lower_bound=None,
            category=None,
            category_strict=False,
            citation_count=0,
            count=None,
            ignored_intents=ignored_intents,
            risk_flags=risk_flags,
            final_mode="synthesize",
            response=None,
            normalization_trace=normalization_trace,
        )

    actionable_filters = any([topic, paper_title, author, organization, category])
    if not actionable_filters:
        risk_flags.append("search_missing_actionable_filters")
        return _clarification(
            "Please clarify the paper topic, title, author, organization, or category you want to search.",
            ignored_intents=ignored_intents,
            risk_flags=risk_flags,
            normalization_trace=normalization_trace,
        )

    normalization_trace.append(_trace("normalizer.final", "search_request_ready"))
    return _base_request(
        intent="search_papers",
        question=question,
        topic=topic,
        paper_title=paper_title,
        author=author,
        organization=organization,
        year=year,
        year_from=year_from,
        year_to=year_to,
        year_is_lower_bound=year_is_lower_bound,
        category=category,
        category_strict=category_strict,
        citation_count=citation_count,
        count=count,
        ignored_intents=ignored_intents,
        risk_flags=risk_flags,
        final_mode="synthesize",
        response=None,
        normalization_trace=normalization_trace,
    )


def build_execution_plan(normalized_request: dict) -> list[dict]:
    intent = normalized_request.get("intent")

    if intent == "search_papers":
        return [
            {
                "step_type": "tool",
                "tool_name": "arxiv_research_tool",
                "args": {
                    "question": normalized_request["question"],
                    "topic": normalized_request["topic"],
                    "paper_title": normalized_request["paper_title"],
                    "author": normalized_request["author"],
                    "organization": normalized_request.get("organization"),
                    "year": normalized_request["year"],
                    "category": normalized_request["category"],
                    "category_strict": normalized_request.get("category_strict", False),
                    "citation_count": normalized_request["citation_count"],
                    "count": normalized_request["count"],
                    "sort_mode": normalized_request["sort_mode"],
                    "rewrite_limit": normalized_request["rewrite_limit"],
                    "min_relevance_score": normalized_request["min_relevance_score"],
                },
                "goal": "Search papers with a structured request, rerank by relevance and recency, and retry with a rewritten query if needed.",
            }
        ]

    if intent == "query_local_db":
        return [
            {
                "step_type": "tool",
                "tool_name": "query_research_db",
                "args": {"question": normalized_request["question"]},
                "goal": "Query the local research database.",
            }
        ]

    if intent == "summarize_paper":
        return [
            {
                "step_type": "tool",
                "tool_name": "summarize_paper_tool",
                "args": {"paper_title": normalized_request["paper_title"]},
                "goal": "Summarize the requested paper.",
            }
        ]

    return [{"step_type": "respond", "content": normalized_request.get("response", "Please clarify your request.")}]


def inspect_research_request(raw_query: str) -> HarnessDecision:
    started_at = time.perf_counter()
    request = build_structured_request(raw_query, {})
    should_call_agent = request["intent"] != "clarify"
    reason = "structured_request_ready" if should_call_agent else "needs_clarification"
    normalized_query = " ".join(str(raw_query or "").replace("\u3000", " ").split())
    return HarnessDecision(
        should_call_agent=should_call_agent,
        intent=request["intent"],
        topic=request.get("topic"),
        paper_title=request.get("paper_title"),
        author=request.get("author"),
        year=request.get("year"),
        category=request.get("category"),
        citation_count=request.get("citation_count", 0) or 0,
        count=request.get("count", DEFAULT_COUNT) or DEFAULT_COUNT,
        reason=reason,
        normalized_query=normalized_query,
        signals={
            "normalizer_mode": "llm_required" if "llm_structured_intent_required" in request.get("risk_flags", []) else "structured",
            "risk_flags": request.get("risk_flags", []),
        },
        latency_seconds=round(time.perf_counter() - started_at, 4),
    )
