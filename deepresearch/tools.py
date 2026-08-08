import concurrent.futures
import hashlib
import html
import json
import logging
import math
import os
import re
import time
from copy import deepcopy
from functools import lru_cache
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import requests
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from .config_rules import domain_query_variants, openalex_institution_ids, organization_aliases
from .credentials import api_credential
from .database import get_embedding_provider
from .domain import PaperCandidate
from .infrastructure.scholarly.arxiv_connector import ArxivConnector
from .llm_json import (
    CandidateRerankOutput,
    QueryExpansionOutput,
    QueryRewriteOutput,
    SearchFilterRewriteOutput,
    extract_json_object,
    validate_or_repair_json,
)
from .model_providers import chat_model_route, rerank_model_route
from .query_expansion import apply_config_aliases, load_query_aliases, query_variants_to_dicts
from .rag_pipeline import (
    append_sparse_records,
    build_fulltext_documents,
    download_pdf,
    format_retrieved_chunk,
    hybrid_retrieve,
    load_sparse_records,
    paper_already_indexed,
)
from .research_harness import CURRENT_YEAR, DEFAULT_MIN_RELEVANCE, MAX_COUNT

SEMANTIC_SCHOLAR_TIMEOUT_SECONDS = 8
SEMANTIC_SCHOLAR_SEARCH_TIMEOUT_SECONDS = 12
OPENALEX_TIMEOUT_SECONDS = 10
CROSSREF_TIMEOUT_SECONDS = 8
WEB_SEARCH_TIMEOUT_SECONDS = 5
MAX_REWRITE_LIMIT = 2
MIN_CANDIDATE_POOL = 12
MAX_CANDIDATE_POOL = 50
MAX_SOURCE_QUERIES = 4
MAX_ARXIV_QUERIES = 6
MAX_WEB_RESULTS = 6
SEARCH_TERM_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+/\-]*")
SEARCH_TERM_STOPWORDS = {
    "a",
    "an",
    "and",
    "about",
    "according",
    "are",
    "article",
    "articles",
    "any",
    "been",
    "being",
    "concerning",
    "concerns",
    "context",
    "for",
    "from",
    "give",
    "highlighted",
    "how",
    "i",
    "idea",
    "impact",
    "into",
    "key",
    "like",
    "literature",
    "might",
    "method",
    "methods",
    "point",
    "points",
    "of",
    "on",
    "or",
    "paper",
    "papers",
    "please",
    "respect",
    "research",
    "result",
    "results",
    "scholarly",
    "study",
    "studies",
    "suggest",
    "that",
    "the",
    "their",
    "these",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "would",
    "could",
    "can",
    "you",
    "exists",
    "exist",
    "find",
    "search",
    "recommend",
    "show",
    "tell",
    "first",
    "utilized",
    "utilize",
    "used",
    "include",
    "includes",
    "including",
    "examines",
    "explore",
    "explores",
    "exploring",
    "purpose",
    "purposes",
    "using",
    "with",
}
LOGGER = logging.getLogger("deepresearch.tools")


def _bool_env(name: str, default: bool = False) -> bool:
    raw = str(os.getenv(name, str(default))).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _retrieval_fast_mode() -> bool:
    return _bool_env("RETRIEVAL_FAST_MODE", default=False)


def _large_rerank_mode_enabled() -> bool:
    """Use a larger candidate pool for the product's generic second-stage reranker."""

    return _bool_env("RETRIEVAL_LARGE_RERANK_ENABLED", default=False)


def _siliconflow_rerank_enabled() -> bool:
    route = rerank_model_route()
    return route.enabled or _large_rerank_mode_enabled()


def _siliconflow_api_key() -> str:
    return rerank_model_route().api_key


def _siliconflow_api_base() -> str:
    return str(rerank_model_route().base_url or "").rstrip("/")


def _configured_candidate_pool_cap() -> int:
    default_cap = 100 if _large_rerank_mode_enabled() else MAX_CANDIDATE_POOL
    try:
        return max(MIN_CANDIDATE_POOL, min(int(os.getenv("RETRIEVAL_CANDIDATE_POOL", str(default_cap))), 200))
    except ValueError:
        return default_cap


def _llm_rerank_window() -> int:
    retrieval_model = chat_model_route(
        "OPENAI_RETRIEVAL_MODEL",
        ustc_model_env="USTC_RETRIEVAL_MODEL",
        default_model="Qwen/Qwen2.5-72B-Instruct",
    ).model.lower()
    supports_large_rerank_prompt = "gpt-4o" in retrieval_model or "gpt-4.1" in retrieval_model
    if _large_rerank_mode_enabled():
        default_window = 100 if supports_large_rerank_prompt else 30
    else:
        default_window = 70
    try:
        return max(10, min(int(os.getenv("RETRIEVAL_LLM_RERANK_WINDOW", str(default_window))), 200))
    except ValueError:
        return default_window


def _llm_rerank_output_count(default_count: int) -> int:
    if not _large_rerank_mode_enabled():
        return default_count
    try:
        configured = int(os.getenv("RETRIEVAL_LLM_RERANK_OUTPUT_COUNT", "100"))
    except ValueError:
        configured = 100
    return max(default_count, min(configured, _llm_rerank_window()))


def _source_query_limit() -> int:
    if "RETRIEVAL_SOURCE_QUERY_LIMIT" in os.environ:
        try:
            return max(1, int(os.getenv("RETRIEVAL_SOURCE_QUERY_LIMIT", "1")))
        except ValueError:
            return 1
    if _retrieval_fast_mode():
        return max(1, int(os.getenv("RETRIEVAL_FAST_SOURCE_QUERIES", "1")))
    return MAX_SOURCE_QUERIES


def _arxiv_query_limit() -> int:
    if "RETRIEVAL_ARXIV_QUERY_LIMIT" in os.environ:
        try:
            return max(0, int(os.getenv("RETRIEVAL_ARXIV_QUERY_LIMIT", "0")))
        except ValueError:
            return 0
    if _retrieval_fast_mode():
        return max(0, int(os.getenv("RETRIEVAL_FAST_ARXIV_QUERIES", "0")))
    return MAX_ARXIV_QUERIES


def _skip_retrieval_llm_expansion() -> bool:
    return _bool_env("RETRIEVAL_SKIP_LLM_QUERY_EXPANSION", default=False)


def _fast_skip_fulltext_ingest() -> bool:
    return (
        _retrieval_fast_mode() and _bool_env("RETRIEVAL_FAST_SKIP_FULLTEXT_INGEST", default=True)
    ) or _bool_env("RETRIEVAL_SKIP_FULLTEXT_INGEST", default=False)


def _semantic_scholar_search_enabled() -> bool:
    if "SEMANTIC_SCHOLAR_SEARCH_ENABLED" in os.environ:
        return _bool_env("SEMANTIC_SCHOLAR_SEARCH_ENABLED", default=False)
    if "SEMANTIC_SCHOLAR_ENABLE_SEARCH" in os.environ:
        return _bool_env("SEMANTIC_SCHOLAR_ENABLE_SEARCH", default=False)
    return bool(api_credential("SEMANTIC_SCHOLAR_API_KEY"))


def _semantic_scholar_headers() -> dict[str, str]:
    api_key = api_credential("SEMANTIC_SCHOLAR_API_KEY")
    return {"x-api-key": api_key} if api_key else {}


def _semantic_scholar_cache_dir() -> str:
    return os.getenv("SEMANTIC_SCHOLAR_CACHE_DIR") or os.path.join(".cache", "semantic_scholar")


def _config_aliases_enabled() -> bool:
    return _bool_env("QUERY_ALIAS_ENABLE_CONFIG", default=False)


def _query_alias_config_path() -> str:
    return os.getenv("QUERY_ALIAS_CONFIG") or os.path.join("configs", "query_aliases.yaml")


def _max_alias_variants() -> int:
    try:
        return max(0, min(int(os.getenv("QUERY_ALIAS_MAX_VARIANTS", "8")), 32))
    except ValueError:
        return 8


def _cache_key(prefix: str, payload: dict[str, Any]) -> str:
    digest = hashlib.sha1(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()
    return f"{prefix}_{digest}.json"


def _read_json_cache(path: str) -> dict[str, Any] | None:
    try:
        max_age_days = int(os.getenv("SEMANTIC_SCHOLAR_CACHE_DAYS", "14"))
        if not os.path.exists(path):
            return None
        if max_age_days > 0:
            age_seconds = time.time() - os.path.getmtime(path)
            if age_seconds > max_age_days * 86400:
                return None
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _write_json_cache(path: str, payload: dict[str, Any]) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
    except Exception:
        return


def _variant_source_map(filters: dict[str, Any]) -> dict[str, str]:
    source_map: dict[str, str] = {}

    def add(query: str | None, source: str) -> None:
        cleaned = _sanitize_query_term(query or "")
        if cleaned:
            source_map[cleaned.lower()] = source
            compact = _build_compact_query(cleaned, max_terms=12)
            if compact:
                source_map[compact.lower()] = source

    add(filters.get("question"), "original")
    add(_clean_scholarly_query(filters.get("question")), "cleanup")
    for record in filters.get("query_variant_records") or []:
        if isinstance(record, dict):
            add(record.get("text"), str(record.get("source") or "generated"))
    for value in filters.get("query_variants") or []:
        add(str(value), source_map.get(str(value).lower(), "cleanup"))
    return source_map


def _variant_source_for_query(filters: dict[str, Any], query: str) -> str:
    source_map = filters.get("query_variant_source_map")
    if not isinstance(source_map, dict):
        source_map = _variant_source_map(filters)
    return str(source_map.get(_sanitize_query_term(query).lower()) or "generated")


def _variant_record_map(filters: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for record in filters.get("query_variant_records") or []:
        if isinstance(record, dict):
            text = _sanitize_query_term(str(record.get("text") or ""))
            if text:
                records[text.lower()] = record
    return records


def _variant_record_for_query(filters: dict[str, Any], query: str) -> dict[str, Any] | None:
    return _variant_record_map(filters).get(_sanitize_query_term(query).lower())


PHRASE_SPLIT_PATTERN = re.compile(r"\b(?:using|with|via|based on|through|under|like|such as)\b", re.IGNORECASE)
RETRIEVAL_WRAPPER_PATTERNS = (
    r"^(?:which|what)\s+paper\s+(?:first\s+)?(?:proved|showed|used|utilized|introduced|studied|demonstrated)?\s*(?:that|to|for)?\s*",
    r"^(?:where can i find|can you direct me to|could you direct me to)\s+",
    r"^(?:could you|can you|would you|please)\s+(?:recommend|find|search|look up|show|identify|direct me to)?\s*(?:research|papers?|studies|resources?|work)?\s*(?:that|which|on|for|about)?\s*",
    r"^(?:could you|can you|would you|please)\s+(?:refer me to|suggest)\s+(?:research|papers?|studies|resources?|work)?\s*(?:that|which|on|for|about)?\s*",
    r"^(?:what are some|which|what)\s+(?:research|papers?|studies|resources?|work)?\s*(?:that|which|on|for|about)?\s*",
    r"^(?:is there (?:a|any)\s+(?:paper|study|research|work)\s+)(?:that|which|exploring|about)?\s*",
    r"^(?:are there any|is there any)\s+",
)
GENERIC_FOCUS_BOUNDARY_TOKENS = {
    "data",
    "enough",
    "find",
    "improve",
    "improves",
    "improved",
    "learn",
    "method",
    "methods",
    "methodologies",
    "paper",
    "papers",
    "process",
    "purpose",
    "purposes",
    "research",
    "resource",
    "resources",
    "solve",
    "studies",
    "study",
    "task",
    "tasks",
    "trained",
    "would",
}
OPENALEX_MAILTO = os.getenv("OPENALEX_MAILTO", "").strip()
TITLE_SEEKING_PATTERNS = (
    "which paper",
    "what paper",
    "where can i find",
    "could you recommend",
    "can you recommend",
    "could you suggest",
    "can you suggest",
    "refer me to research",
    "what are some studies",
    "what are some papers",
    "what are some resources",
    "recommend research",
    "recommend papers",
    "recommend studies",
    "is there a paper",
    "is there any paper",
    "first proved",
    "utilized",
    "used",
)
FOUNDATIONAL_PATTERNS = (
    "first",
    "original",
    "earliest",
    "seminal",
    "proved",
    "prove",
    "proof",
    "introduced",
)
DDG_RESULT_ANCHOR_PATTERN = re.compile(
    r'<a[^>]*class="result__a"[^>]*href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
SITE_TITLE_SUFFIX_PATTERN = re.compile(
    r"\s+-\s+(?:OpenReview|OpenReview\.net|arXiv(?:\.org)?|ACL Anthology|NASA/ADS|"
    r"ResearchGate|Google Scholar|Springer(?:\s+Nature)?|ScienceDirect|IEEE Xplore|"
    r"NSF Public Access|Paper to HTML|Paper page|Crossref|OpenAlex|OpenReview Forum)\b.*$",
    re.IGNORECASE,
)
SITE_TITLE_PREFIX_PATTERN = re.compile(r"^(?:PDF|HTML|Paper page)\s+", re.IGNORECASE)
SCHOLARLY_WEB_DOMAINS = (
    "arxiv.org",
    "openreview.net",
    "aclanthology.org",
    "semanticscholar.org",
    "doi.org",
    "dl.acm.org",
    "ieeexplore.ieee.org",
    "springer.com",
    "link.springer.com",
    "sciencedirect.com",
    "proceedings.neurips.cc",
    "papers.nips.cc",
    "proceedings.mlr.press",
    "crossref.org",
    "openalex.org",
    "researchgate.net",
    "adsabs.harvard.edu",
    "scholar.google.com",
)
AGENT_FOCUS_PATTERN = re.compile(r"\bagent(?:s|ic)?\b|智能体|agent方面|research agent", re.IGNORECASE)
AGENT_AI_CONTEXT_PATTERN = re.compile(
    r"\b(ai|artificial intelligence|llm|language model|multi-agent|autonomous agent|"
    r"intelligent agent|agentic|bdi|consensus|robot|reasoning|planning)\b|智能体|多智能体",
    re.IGNORECASE,
)
AGENT_MODERN_CONTEXT_PATTERN = re.compile(
    r"\b(llm|large language model|language model|foundation model|agentic|tool use|tool-using|"
    r"reasoning|planner|planning|autonomous agent|multi-agent|memory|retrieval-augmented|rag)\b|"
    r"大语言模型|智能体|多智能体|检索增强",
    re.IGNORECASE,
)
AGENT_NON_AI_CONTEXT_PATTERN = re.compile(
    r"\b(anticancer|hepatitis|drug|drugs|pharmac|chemical|chemotherapy|food spoilage|virus|"
    r"bacteria|disease|therapy|protein|molecule|molecules)\b|抗癌|药物|病毒|细菌",
    re.IGNORECASE,
)
RESOURCE_LOOKUP_PATTERN = re.compile(
    r"\b(dataset|datasets|resource|resources|corpus|corpora|benchmark|benchmarks|tool|tools|"
    r"lexicon|dictionary|reviews|dvd|music|books)\b",
    re.IGNORECASE,
)
BENCHMARK_LOOKUP_PATTERN = re.compile(
    r"\b(benchmark|benchmarks|evaluation|evaluate|metric|metrics|leaderboard|bleu|meteor|chrf|mmlu)\b",
    re.IGNORECASE,
)
ANALYSIS_LOOKUP_PATTERN = re.compile(
    r"\b(survey|review|analysis|analyze|study|studies|detection|detect|identify|identification)\b",
    re.IGNORECASE,
)


def _contains_non_ascii(value: str | None) -> bool:
    return any(ord(char) > 127 for char in str(value or ""))


def _dedupe_preserve(values: list[str], limit: int | None = None) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = _sanitize_query_term(value)
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        unique.append(cleaned)
        if limit and len(unique) >= limit:
            break
    return unique


def _dedupe_ints(values: list[int], *, minimum: int, maximum: int) -> list[int]:
    unique: list[int] = []
    seen: set[int] = set()
    for value in values:
        bounded = max(minimum, min(int(value), maximum))
        if bounded in seen:
            continue
        seen.add(bounded)
        unique.append(bounded)
    return unique


def _looks_like_broken_placeholder(value: str | None) -> bool:
    cleaned = str(value or "").strip()
    if not cleaned:
        return False
    if "?" not in cleaned:
        return False
    return not any(char.isalnum() for char in cleaned.replace("?", ""))


def _candidate_pool_size(count: int) -> int:
    if _retrieval_fast_mode():
        cap = 12 if _minimum_retrieval_count() <= 10 else max(24, _minimum_retrieval_count() * 2)
        return min(cap, max(6, count * 3))
    cap = _configured_candidate_pool_cap()
    multiplier = 8 if _large_rerank_mode_enabled() else 5
    return min(cap, max(MIN_CANDIDATE_POOL, count * multiplier))


def _minimum_retrieval_count() -> int:
    try:
        return max(0, min(int(os.getenv("RETRIEVAL_MIN_COUNT", "0")), _maximum_retrieval_count()))
    except ValueError:
        return 0


def _maximum_retrieval_count() -> int:
    try:
        return max(MAX_COUNT, min(int(os.getenv("RETRIEVAL_MAX_COUNT", str(MAX_COUNT))), 100))
    except ValueError:
        return MAX_COUNT


def _looks_like_category(value: str | None) -> bool:
    if not value:
        return False
    return "." in value or value.lower() in {"cs", "math", "physics", "stat", "econ", "q-bio", "q-fin", "eess", "astro-ph", "cond-mat"}


def _sanitize_query_term(value: str) -> str:
    return " ".join(str(value).replace('"', " ").replace("|", " ").replace("\n", " ").split())


def _strip_query_wrappers(value: str | None) -> str:
    cleaned = _sanitize_query_term(value or "")
    if not cleaned:
        return ""
    for pattern in RETRIEVAL_WRAPPER_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bfor the purposes of\b", " for ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:the context of|context of)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:refer me to|suggest|suggest that|is a|is an)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*(?:a|an|the)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:?!")
    return cleaned


def _clean_scholarly_query(value: str | None) -> str:
    """Remove generic request scaffolding before querying scholarly providers."""
    cleaned = _strip_query_wrappers(value or "")
    replacements = (
        (r"\b(?:can|could|would)\s+you\s+(?:please\s+)?", " "),
        (r"\b(?:point me to|direct me to|recommend|suggest|show me|find)\b", " "),
        (r"\b(?:research|studies|literature|scholarly articles|papers?|work)\s+(?:that|which|on|about)?\b", " "),
        (r"\b(?:what|which)\s+(?:research|papers?|studies|work)\s+(?:exists|exist)\s+(?:on|about)?\b", " "),
        (r"\b(?:in the context of|with respect to|especially regarding|regarding|concerning)\b", " "),
        (r"\b(?:the idea of|the application of|impact of|key points?|concerns?)\b", " "),
        (r"\b(?:employing|leveraging|utilizing|using|use of|used for|to enhance|to improve)\b", " "),
        (r"\b(?:different|various|related)\b", " "),
    )
    for pattern, replacement in replacements:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:?!")
    return cleaned


def _configured_alias_variants(value: str | None) -> list[str]:
    """Return explicitly enabled product aliases from the runtime configuration."""
    if not _config_aliases_enabled():
        return []
    records = apply_config_aliases(
        str(value or ""),
        load_query_aliases(_query_alias_config_path()),
        cleanup_query=None,
        include_base=False,
        max_alias_variants=_max_alias_variants(),
    )
    return _dedupe_preserve([record.text for record in records if record.source == "alias_config"], limit=_max_alias_variants())


def _query_limit_for_filters(filters: dict[str, Any]) -> int:
    del filters
    return _source_query_limit()


def _should_compact_search_term(cleaned: str) -> bool:
    if not cleaned:
        return False
    lowered = cleaned.lower()
    word_count = len(lowered.split())
    if word_count >= 8:
        return True
    return any(
        marker in lowered
        for marker in (
            "?",
            "which paper",
            "what are some",
            "could you",
            "can you",
            "where can i find",
            "are there any",
            "studies that",
            "research that",
        )
    )


def _is_title_seeking_question(question: str | None) -> bool:
    lowered = str(question or "").lower()
    if not lowered:
        return False
    return any(pattern in lowered for pattern in TITLE_SEEKING_PATTERNS)


def _prefers_foundational_work(question: str | None) -> bool:
    lowered = str(question or "").lower()
    if not lowered:
        return False
    return any(pattern in lowered for pattern in FOUNDATIONAL_PATTERNS)


def _build_compact_query(value: str | None, max_terms: int = 10) -> str:
    cleaned = _clean_scholarly_query(value or "")
    if not cleaned:
        return ""
    translated = _translate_search_term(cleaned) or cleaned
    terms = _extract_search_terms(translated, max_terms=max_terms)
    return " ".join(terms) if terms else translated


def _translate_search_term(value: str | None) -> str:
    cleaned = _sanitize_query_term(value or "")
    if not cleaned:
        return ""
    fallback_translations = {
        "\u57df\u6cdb\u5316": "domain generalization",
        "\u57df\u9002\u5e94": "domain adaptation",
        "\u5206\u5e03\u5916\u6cdb\u5316": "out-of-distribution generalization",
        "\u5206\u5e03\u5916": "out-of-distribution",
        "\u673a\u5668\u4eba": "robotics",
        "\u673a\u5668\u4eba\u76f8\u5173": "robotics",
        "\u673a\u5668\u4eba\u76f8\u5173\u9886\u57df": "robotics",
        "\u81ea\u52a8\u9a7e\u9a76": "autonomous driving",
        "\u591a\u6a21\u6001": "multimodal",
        "\u81ea\u7136\u8bed\u8a00\u5904\u7406": "natural language processing",
        "\u8ba1\u7b97\u673a\u89c6\u89c9": "computer vision",
        "\u5f3a\u5316\u5b66\u4e60": "reinforcement learning",
        "\u5927\u8bed\u8a00\u6a21\u578b": "large language models",
        "\u667a\u80fd\u4f53": "AI agents",
        "\u591a\u667a\u80fd\u4f53": "multi-agent systems",
    }
    translated = cleaned
    replaced = False
    for source, target in sorted(fallback_translations.items(), key=lambda item: len(item[0]), reverse=True):
        if source in translated:
            translated = translated.replace(source, f" {target} ")
            replaced = True
    if replaced:
        translated = re.sub(r"\s+", " ", translated).strip(" ,，。.!?？")
        if not _contains_non_ascii(translated):
            return translated
    if not _contains_non_ascii(cleaned) and not _should_compact_search_term(cleaned):
        return cleaned

    rewriter = _make_rewriter()
    if rewriter is None:
        return cleaned if not _contains_non_ascii(cleaned) else ""

    prompt = (
        "Rewrite the following research search phrase into concise English keywords for arXiv search.\n"
        "Return JSON only with key: query.\n"
        "Keep it short, factual, and searchable.\n"
        "Preserve rare technical terms, acronyms, kernels, metrics, and benchmark names.\n"
        "Do not explain.\n\n"
        f"phrase: {cleaned}\n"
    )
    try:
        response = rewriter.invoke(prompt)
        payload, _ = validate_or_repair_json(
            rewriter,
            getattr(response, "content", response),
            QueryRewriteOutput,
            context=prompt,
            repair_guidance="The only allowed key is query, and it must be a concise English search string.",
        )
    except Exception:
        payload = {}

    translated = _sanitize_query_term(payload.get("query") or "")
    if translated and not _contains_non_ascii(translated) and not _looks_like_broken_placeholder(translated):
        return translated
    return ""


def _extract_search_terms(value: str | None, max_terms: int = 6) -> list[str]:
    ordered_terms: list[str] = []
    seen: set[str] = set()
    for token in SEARCH_TERM_TOKEN_PATTERN.findall(str(value or "")):
        cleaned = token.strip().strip(".,;:!?()[]{}\"'")
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if lowered in SEARCH_TERM_STOPWORDS:
            continue
        if len(cleaned) <= 1 and cleaned.upper() != cleaned:
            continue
        if lowered in seen:
            continue
        seen.add(lowered)
        ordered_terms.append(cleaned)
        if len(ordered_terms) >= max_terms:
            break
    return ordered_terms


def _build_keyword_clauses(field: str, value: str | None, max_terms: int = 6) -> list[str]:
    terms = _extract_search_terms(value, max_terms=max_terms)
    if not terms and value:
        fallback = _sanitize_query_term(value)
        return [f'{field}:"{fallback}"'] if fallback else []
    return [f'{field}:"{term}"' for term in terms]


def _combine_query_clauses(*clauses: str | None) -> str:
    return " AND ".join([clause for clause in clauses if clause])


def _category_query_clause(filters: dict[str, Any]) -> str:
    category = filters.get("category")
    if not category:
        return ""
    if _looks_like_category(category):
        return f"cat:{category}"
    translated_category = _translate_search_term(category)
    return f'all:"{translated_category}"' if translated_category else ""


def _build_anchor_term_queries(filters: dict[str, Any]) -> list[str]:
    combined_seed = " ".join(
        str(value or "")
        for value in (
            filters.get("paper_title"),
            filters.get("topic"),
            *(filters.get("latent_clues") or []),
            *(filters.get("query_variants") or []),
            filters.get("question"),
        )
    )
    anchor_terms = _extract_search_terms(combined_seed, max_terms=10)
    if not anchor_terms:
        return []

    subsets: list[list[str]] = []
    if len(anchor_terms) >= 3:
        subsets.append(anchor_terms[:3])
    if len(anchor_terms) >= 4:
        subsets.append(anchor_terms[1:4])
    if len(anchor_terms) >= 5:
        subsets.append(anchor_terms[:2] + anchor_terms[3:4])
    if len(anchor_terms) >= 2:
        subsets.append(anchor_terms[:2])

    queries: list[str] = []
    category_clause = _category_query_clause(filters)
    for subset in subsets:
        term_clause = _combine_query_clauses(*[f'all:"{term}"' for term in subset[:3]])
        if term_clause:
            queries.append(_combine_query_clauses(term_clause, category_clause))
    return _dedupe_preserve(queries, limit=3)


def _build_arxiv_queries(filters: dict[str, Any]) -> list[str]:
    category_clause = _category_query_clause(filters)
    queries: list[str] = []
    translated_author = _translate_search_term(filters.get("author"))
    translated_title = _translate_search_term(filters.get("paper_title"))
    translated_topic = _translate_search_term(filters.get("topic"))
    compact_topic = _build_compact_query(filters.get("topic"), max_terms=12)
    compact_question = _build_compact_query(filters.get("question"), max_terms=12)

    if translated_title:
        queries.append(_combine_query_clauses(f'ti:"{translated_title}"', category_clause))
    if translated_author:
        queries.append(_combine_query_clauses(f'au:"{translated_author}"', category_clause))

    focus_sources = [
        filters.get("paper_title"),
        *(filters.get("latent_clues") or []),
        filters.get("topic"),
        filters.get("question"),
    ]
    focus_phrases: list[str] = []
    for value in focus_sources:
        focus_phrases.extend(_extract_focus_phrases(value, max_phrases=3))
    for phrase in _dedupe_preserve(focus_phrases, limit=3):
        queries.append(_combine_query_clauses(f'all:"{phrase}"', category_clause))

    for value in (translated_topic, compact_topic, compact_question):
        if value:
            queries.append(_combine_query_clauses(f'all:"{value}"', category_clause))

    for value in filters.get("query_variants") or []:
        compact_variant = _build_compact_query(value, max_terms=12)
        if compact_variant:
            queries.append(_combine_query_clauses(f'all:"{compact_variant}"', category_clause))

    queries.extend(_build_anchor_term_queries(filters))

    if not queries:
        fallback = compact_question or translated_topic or "research papers"
        queries.append(_combine_query_clauses(f'all:"{fallback}"', category_clause))

    return _dedupe_preserve(queries, limit=max(_arxiv_query_limit(), _query_limit_for_filters(filters)))


def _build_arxiv_query(filters: dict[str, Any]) -> str:
    queries = _build_arxiv_queries(filters)
    return queries[0] if queries else 'all:"research papers"'


def _build_openalex_query(filters: dict[str, Any]) -> str:
    translated_topic = _translate_search_term(_clean_scholarly_query(filters.get("topic")))
    translated_title = _translate_search_term(filters.get("paper_title"))
    translated_author = _translate_search_term(filters.get("author"))
    translated_fallback = _translate_search_term(_clean_scholarly_query(filters.get("question")))

    terms: list[str] = []
    for value in (translated_title, translated_topic, translated_author, translated_fallback):
        for term in _extract_search_terms(value, max_terms=8):
            if term not in terms:
                terms.append(term)
            if len(terms) >= 10:
                break
        if len(terms) >= 10:
            break
    return " ".join(terms) if terms else "research papers"


def _build_openalex_queries(filters: dict[str, Any]) -> list[str]:
    if filters.get("organization"):
        topic_query = _build_compact_query(filters.get("topic"), max_terms=8)
        paper_title = _sanitize_query_term(filters.get("paper_title") or "")
        if paper_title:
            return [paper_title]
        if topic_query:
            return [topic_query]
        cleaned = _clean_scholarly_query(filters.get("question"))
        compact = _build_compact_query(_remove_organization_terms_from_query(cleaned, filters.get("organization")), max_terms=10)
        return [compact or "research papers"]
    aliases = _configured_alias_variants(filters.get("question"))
    queries = list(aliases)
    queries.append(_build_openalex_query(filters))
    cleaned_question = _clean_scholarly_query(filters.get("question"))
    if cleaned_question:
        compact_question = _build_compact_query(cleaned_question, max_terms=12)
        compact_terms = _extract_search_terms(compact_question, max_terms=8)
        has_topic_or_title = bool(filters.get("topic") or filters.get("paper_title"))
        has_non_numeric_signal = any(not term.isdigit() for term in compact_terms)
        if compact_question and (not has_topic_or_title or has_non_numeric_signal):
            queries.append(compact_question)
    if _is_title_seeking_question(filters.get("question")):
        queries.append(_build_compact_query(filters.get("question"), max_terms=12))
    for value in filters.get("query_variants") or []:
        queries.append(_build_compact_query(value, max_terms=12))
    return _dedupe_preserve(queries, limit=_query_limit_for_filters(filters))


def _remove_organization_terms_from_query(query: str | None, organization: str | None) -> str:
    text = str(query or "")
    if not text or not organization:
        return text
    for alias in _organization_search_aliases(organization):
        text = re.sub(re.escape(str(alias)), " ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"(?:\u90a3|\u90a3\u6211|\u6211|\u8981|\u53ea\u8981|\u6362\u6210|\u6539\u6210|\u5e2e\u6211|\u7ed9\u6211|\u627e|\u641c|\u641c\u7d22|\u67e5|\u67e5\u627e|\u68c0\u7d22|\u53d1\u8868|\u53d1\u5e03|\u51fa\u7684|\u505a\u7684|\u5199\u7684|\u8bba\u6587|\u6587\u732e|\u7684|paper|papers|published|publication|publications|from|by|at|affiliated|with)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", text).strip(" ,，。.!?？")


def _build_semantic_scholar_queries(filters: dict[str, Any]) -> list[str]:
    queries: list[str] = []
    question = _sanitize_query_term(filters.get("question") or "")
    cleaned_question = _clean_scholarly_query(question)
    topic = _sanitize_query_term(_clean_scholarly_query(filters.get("topic") or ""))
    paper_title = _sanitize_query_term(filters.get("paper_title") or "")
    if paper_title:
        queries.append(paper_title)
    queries.extend(_configured_alias_variants(question))
    if cleaned_question:
        queries.append(cleaned_question)
    if topic and topic != question:
        queries.append(topic)
    for value in filters.get("query_variants") or []:
        cleaned = _sanitize_query_term(value)
        if cleaned:
            queries.append(cleaned)
    compact = _build_compact_query(cleaned_question or topic or paper_title or question, max_terms=12)
    if compact:
        queries.append(compact)
    return _dedupe_preserve(queries, limit=_query_limit_for_filters(filters))


def _build_crossref_queries(filters: dict[str, Any]) -> list[str]:
    queries: list[str] = []
    queries.extend(_configured_alias_variants(filters.get("question")))
    for value in (
        filters.get("paper_title"),
        *(filters.get("query_variants") or []),
        filters.get("topic"),
        _clean_scholarly_query(filters.get("question")),
    ):
        queries.append(_build_compact_query(value, max_terms=12))
    return _dedupe_preserve(queries, limit=_query_limit_for_filters(filters))


def _build_web_queries(filters: dict[str, Any]) -> list[str]:
    queries: list[str] = []
    question = _sanitize_query_term(filters.get("question") or "")
    cleaned_question = _sanitize_query_term(_clean_scholarly_query(question))
    topic = _sanitize_query_term(_clean_scholarly_query(filters.get("topic") or ""))
    queries.extend(_configured_alias_variants(question))
    if cleaned_question:
        queries.append(cleaned_question)
    if topic:
        queries.append(topic)
    for value in filters.get("query_variants") or []:
        queries.append(_sanitize_query_term(value))
    return _dedupe_preserve(queries, limit=_query_limit_for_filters(filters))


def _question_capability_profile(question: str | None) -> str:
    text = str(question or "")
    if RESOURCE_LOOKUP_PATTERN.search(text):
        return "resource_lookup"
    if BENCHMARK_LOOKUP_PATTERN.search(text):
        return "benchmark_eval_lookup"
    if ANALYSIS_LOOKUP_PATTERN.search(text):
        return "analysis_or_detection_lookup"
    if _is_title_seeking_question(text):
        return "constraint_heavy_lookup"
    return "method_topic_lookup"


def _pattern_presence_score(pattern: re.Pattern[str], text: str) -> float:
    matches = pattern.findall(str(text or ""))
    if not matches:
        return 0.0
    return min(len(matches) / 3.0, 1.0)


def _agent_domain_bonus(
    question: str,
    candidate_text: str,
    categories: list[str],
    year: int | None = None,
) -> float:
    if not AGENT_FOCUS_PATTERN.search(str(question or "")):
        return 0.0
    category_text = " ".join(str(category or "") for category in categories)
    combined = f"{candidate_text}\n{category_text}"
    positive = _pattern_presence_score(AGENT_AI_CONTEXT_PATTERN, combined)
    modern = _pattern_presence_score(AGENT_MODERN_CONTEXT_PATTERN, combined)
    negative = _pattern_presence_score(AGENT_NON_AI_CONTEXT_PATTERN, combined)
    if positive <= 0 and modern <= 0 and negative > 0:
        return -0.18

    bonus = positive * 0.10 + modern * 0.10 - negative * 0.10
    if not _prefers_foundational_work(question) and year is not None:
        if year >= 2023:
            bonus += 0.05
        elif year <= 2012 and modern <= 0:
            bonus -= 0.05
    return bonus


def _llm_bootstrap_query_expansion(filters: dict[str, Any]) -> tuple[list[str], list[str]]:
    reasoner = _make_retrieval_reasoner()
    if reasoner is None:
        return [], []

    question = str(filters.get("question") or "").strip()
    if not question:
        return [], []

    prompt = (
        "You are preparing retrieval expansions for a literature-search agent before the first search.\n"
        "Return JSON only with keys clue_phrases and query_variants.\n"
        "clue_phrases: up to 4 short technical phrases likely to appear in the target paper title or abstract.\n"
        "query_variants: up to 4 concise English search queries.\n"
        "Be conservative: preserve the user's meaning, do not invent exact titles, authors, years, or venues.\n"
        "Useful transformations include:\n"
        "  - domain-specific terminology and acronyms the target paper would use\n"
        "  - paper-title-style paraphrases (e.g., 'leveraging X for Y' or 'improving Z via W')\n"
        "  - key technical concepts or task names the paper would reference\n"
        "  - neighboring/synonymous terminology from adjacent fields\n"
        "Prefer technical wording over conversational wording.\n\n"
        f"question: {question}\n"
        f"topic: {filters.get('topic')}\n"
        f"paper_title: {filters.get('paper_title')}\n"
        f"author: {filters.get('author')}\n"
    )
    try:
        response = reasoner.invoke(prompt)
        payload, _ = validate_or_repair_json(
            reasoner,
            getattr(response, "content", response),
            QueryExpansionOutput,
            context=prompt,
            repair_guidance=(
                "Keep clue_phrases and query_variants conservative, short, and technical. "
                "Do not invent exact titles, authors, venues, or years."
            ),
        )
    except Exception:
        payload = {}

    clue_phrases = [
        _sanitize_query_term(value)
        for value in payload.get("clue_phrases", [])
        if isinstance(value, str) and value.strip()
    ]
    query_variants = [
        _sanitize_query_term(value)
        for value in payload.get("query_variants", [])
        if isinstance(value, str) and value.strip()
    ]
    return _dedupe_preserve(clue_phrases, limit=4), _dedupe_preserve(query_variants, limit=4)


def _bootstrap_search_filters(filters: dict[str, Any]) -> dict[str, Any]:
    bootstrapped = deepcopy(filters)
    query_is_count_only_followup = bool(
        filters.get("topic")
        and re.fullmatch(
            r"\s*(?:多给我|再给我|给我|找|要)?\s*\d+\s*(?:篇|个|条)?\s*",
            str(filters.get("question") or ""),
        )
    )
    variant_seed_values = (
        (filters.get("paper_title"), filters.get("topic"))
        if (filters.get("organization") and filters.get("topic")) or query_is_count_only_followup
        else (filters.get("paper_title"), filters.get("topic"), filters.get("question"))
    )
    latent_clues: list[str] = []
    for value in variant_seed_values:
        latent_clues.extend(_extract_focus_phrases(value, max_phrases=3))

    bootstrap_question = (
        filters.get("topic")
        if filters.get("topic")
        and re.fullmatch(
            r"\s*(?:多给我|再给我|给我|找|要)?\s*\d+\s*(?:篇|个|条)?\s*",
            str(filters.get("question") or ""),
        )
        else filters.get("question")
    )
    cleanup_query = _clean_scholarly_query(bootstrap_question)
    config_variant_records = (
        query_variants_to_dicts(
            apply_config_aliases(
                str(bootstrap_question or ""),
                load_query_aliases(_query_alias_config_path()),
                cleanup_query=cleanup_query,
                include_base=True,
                max_alias_variants=_max_alias_variants(),
            )
        )
        if _config_aliases_enabled()
        else query_variants_to_dicts(
            apply_config_aliases(
                str(bootstrap_question or ""),
                [],
                cleanup_query=cleanup_query,
                include_base=True,
                max_alias_variants=0,
            )
        )
    )
    query_variants: list[str] = []
    query_variants.extend(
        [
            str(record.get("text") or "")
            for record in config_variant_records
            if record.get("source") == "alias_config"
        ]
    )
    for value in variant_seed_values:
        compact = _build_compact_query(value, max_terms=12)
        if compact:
            query_variants.append(compact)

    anchor_seed = (
        filters.get("topic")
        if (filters.get("organization") and filters.get("topic")) or query_is_count_only_followup
        else filters.get("question")
    )
    anchor_terms = _salient_query_terms(str(anchor_seed or ""), filters, limit=8)
    for clue in _dedupe_preserve(latent_clues, limit=3):
        clue_terms = _extract_search_terms(clue, max_terms=4)
        if clue_terms and anchor_terms:
            query_variants.append(" ".join(_dedupe_preserve(clue_terms + anchor_terms[:5], limit=10)))

    combined_text = " ".join(str(value or "") for value in (*variant_seed_values, filters.get("organization")))
    query_variants.extend(domain_query_variants(combined_text, filters.get("topic")))

    skip_llm_bootstrap = bool((filters.get("organization") and filters.get("topic")) or query_is_count_only_followup)
    llm_clues, llm_variants = (
        ([], [])
        if _retrieval_fast_mode() or skip_llm_bootstrap or _skip_retrieval_llm_expansion()
        else _llm_bootstrap_query_expansion(filters)
    )

    bootstrapped["latent_clues"] = _dedupe_preserve(
        list(filters.get("latent_clues") or []) + latent_clues + llm_clues,
        limit=4,
    )
    variant_limit = _source_query_limit()
    bootstrapped["query_variants"] = _dedupe_preserve(
        list(filters.get("query_variants") or []) + query_variants + llm_variants,
        limit=variant_limit,
    )
    bootstrapped["query_variant_records"] = config_variant_records
    bootstrapped["query_variant_source_map"] = _variant_source_map(bootstrapped)
    return bootstrapped


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(title or "").lower())


def _term_in_text(term: str, text: str) -> bool:
    lowered_term = str(term or "").lower().strip()
    lowered_text = str(text or "").lower()
    if not lowered_term or not lowered_text:
        return False
    if any(marker in lowered_term for marker in ("+", "-", "/", ".")):
        return lowered_term in lowered_text
    if len(lowered_term) <= 3:
        return bool(re.search(rf"\b{re.escape(lowered_term)}\b", lowered_text))
    if " " in lowered_term:
        return lowered_term in lowered_text
    return bool(re.search(rf"\b{re.escape(lowered_term)}\b", lowered_text))


def _salient_query_terms(question: str, filters: dict[str, Any], limit: int = 10) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for value in (filters.get("paper_title"), _clean_scholarly_query(filters.get("topic")), _clean_scholarly_query(question)):
        for term in _extract_search_terms(value, max_terms=limit * 2):
            lowered = term.lower()
            if lowered in seen:
                continue
            if lowered in SEARCH_TERM_STOPWORDS:
                continue
            if len(term) < 3 and not any(char.isdigit() for char in term):
                continue
            seen.add(lowered)
            terms.append(term)
            if len(terms) >= limit:
                return terms
    return terms


def _term_coverage_score(terms: list[str], text: str) -> float:
    if not terms:
        return 0.0
    matches = sum(1 for term in terms if _term_in_text(term, text))
    return matches / len(terms)


def _extract_focus_phrases(text: str | None, max_phrases: int = 6) -> list[str]:
    cleaned = _clean_scholarly_query(text or "")
    if not cleaned:
        return []
    core_segment = _strip_query_wrappers(PHRASE_SPLIT_PATTERN.split(cleaned, maxsplit=1)[0])
    phrase_candidates: list[str] = []
    quoted_phrases = re.findall(r"['\"]([^'\"]{6,80})['\"]", str(text or ""))
    phrase_candidates.extend(quoted_phrases)
    for source_text in [core_segment, cleaned]:
        terms = _extract_search_terms(source_text, max_terms=18)
        for length in (4, 3, 2):
            for index in range(0, len(terms) - length + 1):
                chunk = terms[index : index + length]
                phrase = " ".join(chunk)
                lowered = phrase.lower()
                if sum(1 for token in chunk if token.lower() not in SEARCH_TERM_STOPWORDS) < 2:
                    continue
                if chunk[0].lower() in GENERIC_FOCUS_BOUNDARY_TOKENS:
                    continue
                if chunk[-1].lower() in GENERIC_FOCUS_BOUNDARY_TOKENS:
                    continue
                if len(lowered) < 10:
                    continue
                phrase_candidates.append(phrase)
    return _dedupe_preserve(phrase_candidates, limit=max_phrases)


def _focus_phrase_score(phrases: list[str], text: str) -> float:
    if not phrases:
        return 0.0
    score = 0.0
    normalized_text = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower())
    for phrase in phrases:
        normalized_phrase = re.sub(r"[^a-z0-9]+", " ", str(phrase or "").lower()).strip()
        if normalized_phrase and normalized_phrase in normalized_text:
            score += min(len(phrase.split()) / 4.0, 1.0)
    return min(score, 1.0)


def _query_variant_title_score(variants: list[str], title: str) -> float:
    """Score whether generated search variants directly explain a title.

    Variants are intentionally short and technical; when a source returns a
    title that covers one of them, it is usually a stronger signal than broad
    semantic similarity to the original natural-language question.
    """
    if not variants or not title:
        return 0.0
    best = 0.0
    for variant in variants:
        terms = _extract_search_terms(variant, max_terms=8)
        if not terms:
            continue
        coverage = _term_coverage_score(terms, title)
        phrase = _focus_phrase_score(_extract_focus_phrases(variant, max_phrases=2), title)
        best = max(best, coverage, phrase)
    return min(best, 1.0)


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    max_position = max((position for positions in inverted_index.values() for position in positions), default=-1)
    if max_position < 0:
        return ""
    tokens = [""] * (max_position + 1)
    for token, positions in inverted_index.items():
        for position in positions:
            if 0 <= position < len(tokens):
                tokens[position] = token
    return " ".join(token for token in tokens if token).strip()


def _openalex_result_to_candidate(result: dict[str, Any]) -> dict[str, Any]:
    authors = [
        authorship.get("author", {}).get("display_name", "")
        for authorship in result.get("authorships", []) or []
        if authorship.get("author", {}).get("display_name")
    ]
    institutions = []
    institution_ids = []
    raw_affiliations = []
    for authorship in result.get("authorships", []) or []:
        for institution in authorship.get("institutions", []) or []:
            display_name = str(institution.get("display_name") or "").strip()
            if display_name and display_name not in institutions:
                institutions.append(display_name)
            institution_id = str(institution.get("id") or "").rstrip("/").split("/")[-1]
            if institution_id and institution_id not in institution_ids:
                institution_ids.append(institution_id)
        for affiliation in authorship.get("raw_affiliation_strings", []) or []:
            cleaned = str(affiliation or "").strip()
            if cleaned and cleaned not in raw_affiliations:
                raw_affiliations.append(cleaned)
    concepts = [
        concept.get("display_name", "")
        for concept in result.get("concepts", []) or []
        if concept.get("display_name")
    ]
    openalex_id = str(result.get("id") or "").rstrip("/").split("/")[-1]
    external_ids = result.get("ids") or {}
    pdf_url = (
        ((result.get("best_oa_location") or {}).get("pdf_url"))
        or ((result.get("open_access") or {}).get("oa_url"))
        or None
    )
    landing_page_url = (
        ((result.get("primary_location") or {}).get("landing_page_url"))
        or ((result.get("best_oa_location") or {}).get("landing_page_url"))
        or str(result.get("id") or "")
    )
    return {
        "source": "openalex",
        "result": None,
        "title": str(result.get("display_name") or "").strip(),
        "summary": _reconstruct_openalex_abstract(result.get("abstract_inverted_index")),
        "authors": authors,
        "institutions": institutions,
        "institution_ids": institution_ids,
        "raw_affiliations": raw_affiliations,
        "year": result.get("publication_year"),
        "categories": concepts,
        "primary_category": concepts[0] if concepts else None,
        "arxiv_id": external_ids.get("arxiv") or f"openalex:{openalex_id}",
        "openalex_id": openalex_id,
        "paper_url": landing_page_url,
        "pdf_url": pdf_url,
        "citation_count": result.get("cited_by_count"),
        "semantic_score": 0.0,
        "time_score": 0.0,
        "citation_score": 0.0,
        "overall_score": 0.0,
        "source_rank": 999,
        "title_match": False,
        "author_match": True,
        "category_match": True,
        "year_match": True,
        "citation_match": True,
        "passes_hard_filters": True,
    }


def _search_openalex_candidates(filters: dict[str, Any], pool_size: int) -> tuple[str, list[dict[str, Any]]]:
    queries = _build_openalex_queries(filters)
    institution_ids = _resolve_openalex_institution_ids(filters.get("organization"))
    year_filter = filters.get("year")
    year_is_lower_bound = bool(filters.get("year_is_lower_bound")) or _year_filter_is_lower_bound(filters.get("question"))
    candidates: list[dict[str, Any]] = []
    for query in queries:
        params = {
            "search": query,
            "per-page": min(max(pool_size, 10), 20),
            "select": ",".join(
                [
                    "id",
                    "display_name",
                    "publication_year",
                    "authorships",
                    "concepts",
                    "abstract_inverted_index",
                    "cited_by_count",
                    "primary_location",
                    "best_oa_location",
                    "open_access",
                    "ids",
                ]
            ),
        }
        if OPENALEX_MAILTO:
            params["mailto"] = OPENALEX_MAILTO
        filter_parts: list[str] = []
        if institution_ids:
            filter_parts.append(f"authorships.institutions.id:{'|'.join(institution_ids)}")
        if year_filter:
            if year_is_lower_bound:
                filter_parts.append(f"from_publication_date:{int(year_filter)}-01-01")
            else:
                filter_parts.append(f"from_publication_date:{int(year_filter)}-01-01,to_publication_date:{int(year_filter)}-12-31")
        if filter_parts:
            params["filter"] = ",".join(filter_parts)
        try:
            response = requests.get(
                "https://api.openalex.org/works",
                params=params,
                timeout=OPENALEX_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException:
            continue

        for index, item in enumerate(payload.get("results", []) or [], start=1):
            candidate = _openalex_result_to_candidate(item)
            if candidate["title"]:
                candidate["source_rank"] = index
                candidate["query_variant"] = query
                candidate["variant_source"] = _variant_source_for_query(filters, query)
                candidates.append(candidate)
    trace = " || ".join(queries)
    if institution_ids:
        trace = f"{trace} [institution_filter={','.join(institution_ids)}]"
    if year_filter:
        year_mode = "from" if year_is_lower_bound else "exact"
        trace = f"{trace} [year_filter={year_mode}:{int(year_filter)}]"
    return trace, _merge_candidate_sources(candidates)


@lru_cache(maxsize=256)
def _resolve_openalex_institution_records(organization: str | None) -> tuple[tuple[str, str], ...]:
    if not organization:
        return ()
    records: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(institution_id: str | None, display_name: str | None = None) -> None:
        normalized_id = str(institution_id or "").rstrip("/").split("/")[-1]
        if not normalized_id or normalized_id in seen:
            return
        seen.add(normalized_id)
        records.append((normalized_id, str(display_name or "").strip()))

    configured_ids = openalex_institution_ids(organization)
    if configured_ids:
        for institution_id in configured_ids:
            display_name = ""
            try:
                params = {"select": "id,display_name"}
                if OPENALEX_MAILTO:
                    params["mailto"] = OPENALEX_MAILTO
                response = requests.get(
                    f"https://api.openalex.org/institutions/{institution_id}",
                    params=params,
                    timeout=OPENALEX_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                display_name = str((response.json() or {}).get("display_name") or "")
            except requests.RequestException:
                display_name = ""
            add(institution_id, display_name)
        return tuple(records)

    for query in _organization_search_aliases(organization):
        try:
            params = {"search": query, "per-page": 3, "select": "id,display_name"}
            if OPENALEX_MAILTO:
                params["mailto"] = OPENALEX_MAILTO
            response = requests.get(
                "https://api.openalex.org/institutions",
                params=params,
                timeout=OPENALEX_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException:
            continue
        for item in payload.get("results", []) or []:
            institution_id = str(item.get("id") or "").rstrip("/").split("/")[-1]
            add(institution_id, str(item.get("display_name") or ""))
    return tuple(records[:1])


def _resolve_openalex_institution_ids(organization: str | None) -> list[str]:
    return [institution_id for institution_id, _ in _resolve_openalex_institution_records(organization)]


def _organization_search_aliases(organization: str | None) -> list[str]:
    text = str(organization or "").strip()
    aliases = organization_aliases(text)
    if "(" in text or "（" in text:
        aliases.extend(re.findall(r"[A-Za-z][A-Za-z0-9.\- ]+", text))
        aliases.append(re.sub(r"[\(（].*?[\)）]", " ", text).strip())
    return _dedupe_preserve([alias for alias in aliases if alias], limit=4)


def _semantic_scholar_result_to_candidate(result: dict[str, Any]) -> dict[str, Any]:
    authors = [
        str(author.get("name") or "").strip()
        for author in result.get("authors", []) or []
        if str(author.get("name") or "").strip()
    ]
    fields = [str(value).strip() for value in result.get("fieldsOfStudy", []) or [] if str(value).strip()]
    external_ids = result.get("externalIds") or {}
    paper_id = str(result.get("paperId") or external_ids.get("CorpusId") or _normalize_title_key(result.get("title", "")))
    open_access_pdf = result.get("openAccessPdf") or {}
    pdf_url = open_access_pdf.get("url") if isinstance(open_access_pdf, dict) else None
    arxiv_id = external_ids.get("ArXiv")
    corpus_id = external_ids.get("CorpusId")
    return {
        "source": "semantic_scholar",
        "result": None,
        "title": str(result.get("title") or "").strip(),
        "summary": str(result.get("abstract") or "").strip(),
        "authors": authors,
        "year": result.get("year"),
        "categories": fields,
        "primary_category": fields[0] if fields else None,
        "arxiv_id": arxiv_id or (f"s2:{paper_id}" if paper_id else f"s2:{_normalize_title_key(result.get('title', ''))}"),
        "semantic_scholar_id": paper_id,
        "semantic_scholar_corpus_id": corpus_id,
        "openalex_id": None,
        "paper_url": str(result.get("url") or "").strip(),
        "pdf_url": pdf_url,
        "citation_count": result.get("citationCount"),
        "semantic_score": 0.0,
        "time_score": 0.0,
        "citation_score": 0.0,
        "overall_score": 0.0,
        "source_rank": 999,
        "title_match": False,
        "author_match": True,
        "category_match": True,
        "year_match": True,
        "citation_match": True,
        "passes_hard_filters": True,
    }


def _search_semantic_scholar_candidates(filters: dict[str, Any], pool_size: int) -> tuple[str, list[dict[str, Any]]]:
    if not _semantic_scholar_search_enabled():
        return "disabled", []

    queries = _build_semantic_scholar_queries(filters)
    if not queries:
        return "", []

    session = requests.Session()
    candidates: list[dict[str, Any]] = []
    fields = "paperId,corpusId,title,abstract,year,citationCount,authors,fieldsOfStudy,externalIds,url,openAccessPdf"
    for query in queries:
        params = {
            "query": query,
            "limit": min(max(pool_size, 10), 20),
            "fields": fields,
        }
        cache_path = os.path.join(_semantic_scholar_cache_dir(), _cache_key("search", params))
        cached_payload = _read_json_cache(cache_path)
        if cached_payload is not None:
            payload = cached_payload
        else:
            try:
                response = session.get(
                    "https://api.semanticscholar.org/graph/v1/paper/search",
                    params=params,
                    headers=_semantic_scholar_headers(),
                    timeout=SEMANTIC_SCHOLAR_SEARCH_TIMEOUT_SECONDS,
                )
                if response.status_code == 429:
                    break
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict):
                    _write_json_cache(cache_path, payload)
            except requests.RequestException:
                continue

        if not isinstance(payload, dict):
            continue
        for index, item in enumerate(payload.get("data", []) or [], start=1):
            candidate = _semantic_scholar_result_to_candidate(item)
            if candidate["title"]:
                candidate["source_rank"] = index
                candidate["query_variant"] = query
                candidate["variant_source"] = _variant_source_for_query(filters, query)
                candidates.append(candidate)
    return " || ".join(queries), _merge_candidate_sources(candidates)


def _crossref_result_to_candidate(result: dict[str, Any]) -> dict[str, Any]:
    title_values = result.get("title") or []
    title = str(title_values[0] if title_values else "").strip()
    authors = [
        " ".join(part for part in [author.get("given"), author.get("family")] if part)
        for author in (result.get("author") or [])
        if author.get("family") or author.get("given")
    ]
    subjects = [str(subject).strip() for subject in (result.get("subject") or []) if str(subject).strip()]
    year = None
    for key in ("published-print", "published-online", "issued"):
        date_parts = ((result.get(key) or {}).get("date-parts") or [])
        if date_parts and date_parts[0]:
            maybe_year = date_parts[0][0]
            if isinstance(maybe_year, int):
                year = maybe_year
                break
    links = result.get("link") or []
    pdf_url = next(
        (link.get("URL") for link in links if "pdf" in str(link.get("content-type") or "").lower()),
        None,
    )
    doi = str(result.get("DOI") or "").strip()
    paper_url = str(result.get("URL") or "").strip() or (f"https://doi.org/{doi}" if doi else "")
    return {
        "source": "crossref",
        "result": None,
        "title": title,
        "summary": str(result.get("abstract") or "").strip(),
        "authors": authors,
        "year": year,
        "categories": subjects,
        "primary_category": subjects[0] if subjects else None,
        "arxiv_id": f"crossref:{doi}" if doi else f"crossref:{_normalize_title_key(title)}",
        "openalex_id": None,
        "paper_url": paper_url,
        "pdf_url": pdf_url,
        "citation_count": result.get("is-referenced-by-count"),
        "semantic_score": 0.0,
        "time_score": 0.0,
        "citation_score": 0.0,
        "overall_score": 0.0,
        "source_rank": 999,
        "title_match": False,
        "author_match": True,
        "category_match": True,
        "year_match": True,
        "citation_match": True,
        "passes_hard_filters": True,
    }


def _search_crossref_candidates(filters: dict[str, Any], pool_size: int) -> tuple[str, list[dict[str, Any]]]:
    queries = _build_crossref_queries(filters)
    session = requests.Session()
    candidates: list[dict[str, Any]] = []
    user_agent = "DeepResearch/2.0"
    if OPENALEX_MAILTO:
        user_agent += f" (mailto:{OPENALEX_MAILTO})"
    headers = {"User-Agent": user_agent}
    for query in queries:
        params = {
            "query.bibliographic": query,
            "rows": min(max(pool_size, 8), 12),
        }
        if OPENALEX_MAILTO:
            params["mailto"] = OPENALEX_MAILTO
        try:
            response = session.get(
                "https://api.crossref.org/works",
                params=params,
                headers=headers,
                timeout=CROSSREF_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json().get("message", {})
        except requests.RequestException:
            continue

        for index, item in enumerate(payload.get("items", []) or [], start=1):
            candidate = _crossref_result_to_candidate(item)
            if candidate["title"]:
                candidate["source_rank"] = index
                candidate["query_variant"] = query
                candidate["variant_source"] = _variant_source_for_query(filters, query)
                candidates.append(candidate)
    return " || ".join(queries), _merge_candidate_sources(candidates)


def _strip_html_tags(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _clean_web_result_title(title: str) -> str:
    cleaned = _strip_html_tags(title)
    cleaned = SITE_TITLE_PREFIX_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", cleaned)
    cleaned = SITE_TITLE_SUFFIX_PATTERN.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" -|")


def _resolve_ddg_href(href: str) -> str:
    parsed = urlparse(str(href or ""))
    if parsed.path.startswith("/l/"):
        encoded = parse_qs(parsed.query).get("uddg", [])
        if encoded:
            return unquote(encoded[0])
    return str(href or "")


def _looks_scholarly_url(url: str) -> bool:
    parsed = urlparse(str(url or ""))
    netloc = parsed.netloc.lower()
    path = parsed.path.lower()
    if path.endswith(".pdf"):
        return True
    return any(domain in netloc for domain in SCHOLARLY_WEB_DOMAINS)


def _web_result_to_candidate(title: str, href: str) -> dict[str, Any]:
    cleaned_title = _clean_web_result_title(title)
    resolved_href = _resolve_ddg_href(href)
    pdf_url = resolved_href if resolved_href.lower().endswith(".pdf") else None
    return {
        "source": "web",
        "result": None,
        "title": cleaned_title,
        "summary": "",
        "authors": [],
        "year": None,
        "categories": [],
        "primary_category": None,
        "arxiv_id": f"web:{_normalize_title_key(cleaned_title)}",
        "openalex_id": None,
        "paper_url": resolved_href,
        "pdf_url": pdf_url,
        "citation_count": None,
        "semantic_score": 0.0,
        "time_score": 0.0,
        "citation_score": 0.0,
        "overall_score": 0.0,
        "source_rank": 999,
        "title_match": False,
        "author_match": True,
        "category_match": True,
        "year_match": True,
        "citation_match": True,
        "passes_hard_filters": True,
    }


def _search_web_candidates(filters: dict[str, Any], pool_size: int) -> tuple[str, list[dict[str, Any]]]:
    if not (_is_title_seeking_question(filters.get("question")) or filters.get("query_variants")):
        return "", []

    queries = _build_web_queries(filters)
    headers = {"User-Agent": "Mozilla/5.0"}
    candidates: list[dict[str, Any]] = []
    for query in queries:
        try:
            response = requests.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers=headers,
                timeout=WEB_SEARCH_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
        except requests.RequestException:
            continue

        matches = list(DDG_RESULT_ANCHOR_PATTERN.finditer(response.text))
        for index, match in enumerate(matches[: min(MAX_WEB_RESULTS, max(pool_size, 6))], start=1):
            candidate = _web_result_to_candidate(match.group("title"), match.group("href"))
            if (
                candidate["title"]
                and len(candidate["title"].split()) >= 3
                and _looks_scholarly_url(candidate["paper_url"])
            ):
                candidate["source_rank"] = index
                candidate["query_variant"] = query
                candidate["variant_source"] = _variant_source_for_query(filters, query)
                candidates.append(candidate)
    return " || ".join(queries), _merge_candidate_sources(candidates)


def _merge_candidate_sources(*candidate_lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    by_title: dict[str, dict[str, Any]] = {}
    for candidates in candidate_lists:
        for candidate in candidates:
            title_key = _normalize_title_key(candidate.get("title", ""))
            if not title_key:
                continue
            if title_key in by_title:
                existing = by_title[title_key]
                sources = set(existing.get("variant_sources") or [])
                if candidate.get("variant_source"):
                    sources.add(str(candidate.get("variant_source")))
                existing["variant_sources"] = sorted(sources)
                if (
                    isinstance(candidate.get("source_rank"), int)
                    and isinstance(existing.get("source_rank"), int)
                    and candidate["source_rank"] < existing["source_rank"]
                ):
                    existing["source_rank"] = candidate["source_rank"]
                    existing["query_variant"] = candidate.get("query_variant")
                    existing["variant_source"] = candidate.get("variant_source")
                continue
            if candidate.get("variant_source"):
                candidate["variant_sources"] = [str(candidate.get("variant_source"))]
            by_title[title_key] = candidate
            merged.append(candidate)
    return merged


def _result_to_candidate(result: PaperCandidate) -> dict[str, Any]:
    authors = [author.name for author in result.authors]
    categories = list(result.categories)
    arxiv_id = result.identifiers.get("arxiv") or result.provider_id
    return {
        "source": "arxiv",
        "result": None,
        "title": result.title,
        "summary": result.abstract,
        "authors": authors,
        "year": result.year,
        "categories": categories,
        "primary_category": categories[0] if categories else None,
        "arxiv_id": arxiv_id,
        "openalex_id": None,
        "paper_url": result.source_url,
        "pdf_url": result.pdf_url,
        "citation_count": None,
        "semantic_score": 0.0,
        "time_score": 0.0,
        "citation_score": 0.0,
        "overall_score": 0.0,
        "source_rank": 999,
        "title_match": False,
        "author_match": True,
        "category_match": True,
        "year_match": True,
        "citation_match": True,
        "passes_hard_filters": True,
    }


def _isolated_candidate_search(
    provider: str,
    operation: Any,
) -> tuple[str, list[dict[str, Any]]]:
    """Keep one scholarly source failure from aborting the entire tool node."""

    try:
        return operation()
    except Exception as exc:
        LOGGER.warning("scholarly provider degraded provider=%s error_type=%s", provider, type(exc).__name__)
        return f"provider_error:{type(exc).__name__}", []


def _search_candidates(filters: dict[str, Any], pool_size: int) -> tuple[str, list[dict[str, Any]]]:
    openalex_query, openalex_candidates = _isolated_candidate_search(
        "openalex",
        lambda: _search_openalex_candidates(filters, pool_size),
    )
    relaxed_openalex_query = ""
    relaxed_openalex_candidates: list[dict[str, Any]] = []
    if filters.get("organization") and not openalex_candidates:
        relaxed_filters = {
            **filters,
            "organization": None,
            "question": filters.get("topic") or filters.get("paper_title") or filters.get("question"),
        }
        relaxed_openalex_query, relaxed_openalex_candidates = _isolated_candidate_search(
            "openalex_relaxed",
            lambda: _search_openalex_candidates(relaxed_filters, min(pool_size, 8)),
        )
        for candidate in relaxed_openalex_candidates:
            candidate["organization_relaxed_fallback"] = True
            candidate["variant_source"] = "organization_relaxed_fallback"
    if filters.get("organization"):
        semantic_scholar_query, semantic_scholar_candidates = "skipped_organization_constraint", []
        crossref_query, crossref_candidates = "skipped_organization_constraint", []
        web_query, web_candidates = "skipped_organization_constraint", []
    else:
        semantic_scholar_query, semantic_scholar_candidates = _isolated_candidate_search(
            "semantic_scholar",
            lambda: _search_semantic_scholar_candidates(filters, pool_size),
        )
        crossref_query, crossref_candidates = _isolated_candidate_search(
            "crossref",
            lambda: _search_crossref_candidates(filters, pool_size),
        )
        web_query, web_candidates = _isolated_candidate_search(
            "web_search",
            lambda: _search_web_candidates(filters, pool_size),
        )
    arxiv_candidates: list[dict[str, Any]] = []
    arxiv_query = ""
    should_query_arxiv = (
        False
        if _arxiv_query_limit() <= 0 or filters.get("organization")
        else (
            len(openalex_candidates) < max(6, pool_size // 2)
            or bool(filters.get("paper_title"))
            or bool(filters.get("category"))
            or bool(filters.get("author"))
            or _is_title_seeking_question(filters.get("question"))
        )
    )
    if should_query_arxiv:
        arxiv_queries = _build_arxiv_queries(filters)
        arxiv_query = " || ".join(arxiv_queries)
        client = ArxivConnector()
        year_is_lower_bound = bool(filters.get("year_is_lower_bound")) or _year_filter_is_lower_bound(
            filters.get("question")
        )
        per_query_results = min(max(6, math.ceil(pool_size / max(len(arxiv_queries), 1)) + 4), pool_size)
        arxiv_candidates = []
        for query_index, candidate_query in enumerate(arxiv_queries, start=1):
            try:
                provider_result = client.search_expression(
                    candidate_query,
                    max_results=per_query_results,
                    year_from=filters.get("year") if year_is_lower_bound else None,
                    year_to=None if year_is_lower_bound else filters.get("year"),
                )
            except Exception as exc:
                LOGGER.warning(
                    "scholarly provider degraded provider=arxiv error_type=%s",
                    type(exc).__name__,
                )
                continue
            if provider_result.error_type:
                continue
            for rank_index, result in enumerate(provider_result.candidates, start=1):
                candidate = _result_to_candidate(result)
                candidate["source_rank"] = min(candidate.get("source_rank", 999), rank_index + (query_index - 1) * 2)
                candidate["query_variant"] = candidate_query
                candidate["variant_source"] = _variant_source_for_query(filters, candidate_query)
                arxiv_candidates.append(candidate)

    merged_candidates = _merge_candidate_sources(
        openalex_candidates,
        relaxed_openalex_candidates,
        semantic_scholar_candidates,
        crossref_candidates,
        web_candidates,
        arxiv_candidates,
    )
    return (
        f"openalex={openalex_query}"
        + (f" || openalex_relaxed={relaxed_openalex_query}" if relaxed_openalex_query else "")
        + f" || semantic_scholar={semantic_scholar_query} || crossref={crossref_query} || web={web_query} || arxiv={arxiv_query}",
        merged_candidates[: max(pool_size * 4, pool_size)],
    )


def _candidate_text(candidate: dict[str, Any]) -> str:
    authors = ", ".join(candidate["authors"])
    categories = ", ".join(candidate["categories"])
    text = (
        f"title: {candidate['title']}\n"
        f"summary: {candidate['summary']}\n"
        f"authors: {authors}\n"
        f"categories: {categories}\n"
        f"year: {candidate['year'] or 'unknown'}"
    )
    try:
        limit = max(300, int(os.getenv("RETRIEVAL_EMBED_TEXT_CHARS", "900")))
    except ValueError:
        limit = 900
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] or text[:limit]


def _embed_documents_safely(embeddings: Any, texts: list[str]) -> list[list[float]]:
    try:
        batch_size = max(1, int(os.getenv("RETRIEVAL_EMBED_BATCH_SIZE", "16")))
    except ValueError:
        batch_size = 16
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        try:
            vectors.extend(embeddings.embed_documents(batch))
        except Exception:
            for text in batch:
                try:
                    vectors.extend(embeddings.embed_documents([text]))
                except Exception:
                    vectors.append([])
    return vectors


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _token_overlap_score(query: str, text: str) -> float:
    query_tokens = {token for token in query.lower().split() if len(token) > 1}
    text_tokens = {token for token in text.lower().split() if len(token) > 1}
    if not query_tokens or not text_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens)


def _fetch_semantic_scholar_metadata(candidate: dict[str, Any]) -> dict[str, Any]:
    if isinstance(candidate.get("citation_count"), int):
        return {}

    fields = "title,year,citationCount,authors,fieldsOfStudy"
    arxiv_id = str(candidate.get("arxiv_id") or "")
    if arxiv_id and not arxiv_id.startswith("openalex:"):
        try:
            response = requests.get(
                f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{arxiv_id}",
                params={"fields": fields},
                timeout=SEMANTIC_SCHOLAR_TIMEOUT_SECONDS,
            )
            if response.ok:
                return response.json()
        except requests.RequestException:
            pass

    try:
        response = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search/match",
            params={"query": candidate["title"], "fields": fields},
            timeout=SEMANTIC_SCHOLAR_TIMEOUT_SECONDS,
        )
        if response.ok:
            return response.json()
    except requests.RequestException:
        pass

    return {}


def _enrich_candidates_with_citations(candidates: list[dict[str, Any]], limit: int) -> None:
    subset = candidates[:limit]
    if not subset:
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(subset))) as executor:
        future_map = {executor.submit(_fetch_semantic_scholar_metadata, candidate): candidate for candidate in subset}
        for future in concurrent.futures.as_completed(future_map):
            candidate = future_map[future]
            try:
                payload = future.result() or {}
            except Exception:
                payload = {}

            citation_count = payload.get("citationCount")
            if isinstance(citation_count, int):
                candidate["citation_count"] = citation_count


def _text_matches(expected: str | None, actual: str) -> bool:
    if not expected:
        return True
    normalized_expected = "".join(expected.lower().split())
    normalized_actual = "".join(actual.lower().split())
    return (
        normalized_expected == normalized_actual
        or normalized_expected in normalized_actual
        or normalized_actual in normalized_expected
    )


def _author_matches(expected: str | None, authors: list[str]) -> bool:
    if not expected:
        return True
    return any(_text_matches(expected, author) for author in authors)


def _organization_matches(expected: str | None, candidate: dict[str, Any]) -> bool:
    if not expected:
        return True
    expected_ids = {institution_id for institution_id, _ in _resolve_openalex_institution_records(expected)}
    candidate_ids = {str(value or "").rstrip("/").split("/")[-1] for value in candidate.get("institution_ids", [])}
    if expected_ids and candidate_ids and expected_ids & candidate_ids:
        return True
    expected_terms = _organization_match_terms(expected)
    fields = []
    fields.extend(str(value or "") for value in candidate.get("institutions", []) or [])
    fields.extend(str(value or "") for value in candidate.get("raw_affiliations", []) or [])
    haystack = " ".join(fields).lower()
    return any(term and term.lower() in haystack for term in expected_terms)


def _organization_match_terms(organization: str | None) -> list[str]:
    text = str(organization or "").strip()
    terms = organization_aliases(text)
    terms.extend(_organization_search_aliases(text))
    terms.extend(display_name for _, display_name in _resolve_openalex_institution_records(text))
    return _dedupe_preserve([term for term in terms if term], limit=12)


def _category_matches(expected: str | None, categories: list[str]) -> bool:
    if not expected:
        return True
    lowered_expected = expected.lower()
    lowered_categories = [category.lower() for category in categories]
    aliases = {
        "cs.ai": ("artificial intelligence", "computer science", "intelligent agent", "multi-agent system"),
        "cs.lg": ("machine learning", "artificial intelligence", "computer science"),
        "cs.cl": ("natural language processing", "computational linguistics", "computer science"),
        "cs.cv": ("computer vision", "artificial intelligence", "computer science"),
        "cs.ro": ("robotics", "robot", "autonomous robot", "computer science"),
    }
    expected_terms = (lowered_expected, *aliases.get(lowered_expected, ()))
    return any(
        expected_term == category
        or expected_term in category
        or category in expected_term
        for expected_term in expected_terms
        for category in lowered_categories
    )


def _year_filter_is_lower_bound(question: str | None) -> bool:
    text = str(question or "")
    lowered = text.lower()
    return bool(
        re.search(r"近\s*(?:[一二两三四五六七八九十\d]+|几)\s*年|最近几年|这几年", text)
        or any(term in lowered for term in ("recent years", "past few years", "last few years", "since ", "after "))
    )


def _time_score(
    requested_year: int | None,
    candidate_year: int | None,
    *,
    lower_bound: bool = False,
) -> tuple[float, bool]:
    if candidate_year is None:
        return 0.0, requested_year is None
    if requested_year is not None:
        if lower_bound:
            if candidate_year >= requested_year:
                age = max(CURRENT_YEAR - candidate_year, 0)
                return max(0.0, 1.0 - min(age, 10) / 10.0), True
            return max(0.0, 1.0 - min(requested_year - candidate_year, 10) / 10.0), False
        delta = abs(candidate_year - requested_year)
        return max(0.0, 1.0 - (delta / 3.0)), delta == 0
    age = max(CURRENT_YEAR - candidate_year, 0)
    return max(0.0, 1.0 - min(age, 10) / 10.0), True


def _foundational_time_score(candidate_year: int | None) -> float:
    if candidate_year is None:
        return 0.0
    age = max(CURRENT_YEAR - candidate_year, 0)
    return min(age, 15) / 15.0


def _citation_score(requested_min_citations: int, actual_citations: int | None) -> tuple[float, bool]:
    if requested_min_citations <= 0:
        return 0.0, True
    if actual_citations is None:
        return 0.0, True
    return min(1.0, actual_citations / requested_min_citations), actual_citations >= requested_min_citations


def _source_rank_score(source_rank: int | None) -> float:
    if not isinstance(source_rank, int) or source_rank <= 0:
        return 0.0
    return max(0.0, 1.0 - min(source_rank - 1, 9) / 9.0)


def _source_quality_bonus(candidate: dict[str, Any]) -> float:
    source = str(candidate.get("source") or "")
    source_rank = _source_rank_score(candidate.get("source_rank"))
    title = str(candidate.get("title") or "")
    if re.match(r"^\s*(?:figure|table)\s+\d+\s*:", title, flags=re.IGNORECASE):
        return -0.12
    if "..." in title or title.lower().endswith(".pdf"):
        return -0.06
    if source == "semantic_scholar":
        return 0.04 + source_rank * 0.05
    if source == "openalex":
        return source_rank * 0.03
    if source == "arxiv":
        return source_rank * 0.02
    if source == "web":
        return -0.03
    return 0.0


def _score_candidates(question: str, filters: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not candidates:
        return []
    try:
        score_limit = int(
            os.getenv(
                "RETRIEVAL_SCORE_CANDIDATE_LIMIT",
                "120" if _large_rerank_mode_enabled() else "160",
            )
        )
    except ValueError:
        score_limit = 120 if _large_rerank_mode_enabled() else 160
    if score_limit > 0 and len(candidates) > score_limit:
        candidates = candidates[:score_limit]

    scoring_query = question or filters.get("topic") or filters.get("paper_title") or "research papers"
    embeddings = get_embedding_provider()
    candidate_texts = [_candidate_text(candidate) for candidate in candidates]

    embed_query_text = scoring_query
    if _hyde_enabled():
        hyde_doc = _generate_hyde_document(scoring_query, filters)
        if hyde_doc:
            embed_query_text = hyde_doc

    try:
        query_vector = embeddings.embed_query(embed_query_text)
        candidate_vectors = _embed_documents_safely(embeddings, candidate_texts)
        semantic_scores = [_cosine_similarity(query_vector, vector) for vector in candidate_vectors]
    except Exception:
        semantic_scores = [_token_overlap_score(scoring_query, text) for text in candidate_texts]

    min_citations = int(filters.get("citation_count") or 0)
    salient_terms = _salient_query_terms(question, filters, limit=10)
    query_variants = _dedupe_preserve(
        [str(value) for value in filters.get("query_variants") or []],
        limit=max(6, _source_query_limit()),
    )
    focus_phrases = _dedupe_preserve(
        _extract_focus_phrases(filters.get("topic") or question, max_phrases=6)
        + [
            phrase
            for variant in query_variants
            for phrase in _extract_focus_phrases(variant, max_phrases=2)
        ],
        limit=8,
    )
    latent_clues = _dedupe_preserve([str(value) for value in filters.get("latent_clues") or []], limit=4)
    title_seeking = _is_title_seeking_question(question)
    prefers_foundational = _prefers_foundational_work(question)
    capability_profile = _question_capability_profile(question)
    year_lower_bound = bool(filters.get("year_is_lower_bound")) or _year_filter_is_lower_bound(question)

    for candidate, candidate_text, semantic_score in zip(candidates, candidate_texts, semantic_scores):
        time_score, year_match = _time_score(
            filters.get("year"),
            candidate["year"],
            lower_bound=year_lower_bound,
        )
        if filters.get("year") is None and prefers_foundational:
            time_score = _foundational_time_score(candidate["year"])
        citation_score, citation_match = _citation_score(min_citations, candidate.get("citation_count"))
        source_rank_score = _source_rank_score(candidate.get("source_rank"))
        source_quality_bonus = _source_quality_bonus(candidate)
        title_match = _text_matches(filters.get("paper_title"), candidate["title"])
        author_match = _author_matches(filters.get("author"), candidate["authors"])
        organization_match = _organization_matches(filters.get("organization"), candidate)
        category_match = _category_matches(filters.get("category"), candidate["categories"])
        coverage_score = _term_coverage_score(salient_terms, candidate_text)
        title_overlap_score = _term_coverage_score(salient_terms, candidate["title"])
        variant_title_score = _query_variant_title_score(query_variants, candidate["title"])
        focus_phrase_score = max(
            _focus_phrase_score(focus_phrases, candidate["title"]),
            _focus_phrase_score(focus_phrases, candidate_text),
        )
        latent_clue_score = max(
            _focus_phrase_score(latent_clues, candidate["title"]),
            _focus_phrase_score(latent_clues, candidate_text),
        )
        resource_signal = _pattern_presence_score(RESOURCE_LOOKUP_PATTERN, candidate_text)
        benchmark_signal = _pattern_presence_score(BENCHMARK_LOOKUP_PATTERN, candidate_text)
        analysis_signal = _pattern_presence_score(ANALYSIS_LOOKUP_PATTERN, candidate_text)
        agent_domain_bonus = _agent_domain_bonus(
            question,
            candidate_text,
            candidate["categories"],
            candidate.get("year"),
        )
        capability_bonus = 0.0
        if capability_profile == "resource_lookup":
            capability_bonus = resource_signal * 0.08 + benchmark_signal * 0.03
        elif capability_profile == "benchmark_eval_lookup":
            capability_bonus = benchmark_signal * 0.08
        elif capability_profile == "analysis_or_detection_lookup":
            capability_bonus = analysis_signal * 0.08
        elif capability_profile == "constraint_heavy_lookup":
            capability_bonus = latent_clue_score * 0.05 + title_overlap_score * 0.03 + variant_title_score * 0.06

        if title_seeking:
            score = (
                semantic_score * 0.26
                + coverage_score * 0.18
                + title_overlap_score * 0.13
                + variant_title_score * 0.16
                + focus_phrase_score * 0.11
                + latent_clue_score * 0.16
                + time_score * 0.04
                + citation_score * 0.04
                + source_rank_score * 0.04
                + capability_bonus
                + agent_domain_bonus
                + source_quality_bonus
            )
        else:
            score = (
                semantic_score * 0.40
                + coverage_score * 0.17
                + title_overlap_score * 0.09
                + variant_title_score * 0.10
                + focus_phrase_score * 0.06
                + latent_clue_score * 0.08
                + time_score * 0.12
                + citation_score * 0.04
                + source_rank_score * 0.02
                + capability_bonus
                + agent_domain_bonus
                + source_quality_bonus
            )
        if filters.get("paper_title"):
            score += 0.22 if title_match else -0.20
        if filters.get("author"):
            score += 0.08 if author_match else -0.08
        if filters.get("organization"):
            score += 0.16 if organization_match else -0.35
        if filters.get("category"):
            if category_match:
                score += 0.06
            elif filters.get("category_strict"):
                score -= 0.06
        candidate["semantic_score"] = round(semantic_score, 4)
        candidate["coverage_score"] = round(coverage_score, 4)
        candidate["title_overlap_score"] = round(title_overlap_score, 4)
        candidate["variant_title_score"] = round(variant_title_score, 4)
        candidate["focus_phrase_score"] = round(focus_phrase_score, 4)
        candidate["latent_clue_score"] = round(latent_clue_score, 4)
        candidate["resource_signal"] = round(resource_signal, 4)
        candidate["benchmark_signal"] = round(benchmark_signal, 4)
        candidate["analysis_signal"] = round(analysis_signal, 4)
        candidate["agent_domain_bonus"] = round(agent_domain_bonus, 4)
        candidate["capability_bonus"] = round(capability_bonus, 4)
        candidate["time_score"] = round(time_score, 4)
        candidate["citation_score"] = round(citation_score, 4)
        candidate["overall_score"] = round(score, 4)
        candidate["title_match"] = title_match
        candidate["author_match"] = author_match
        candidate["organization_match"] = organization_match
        candidate["category_match"] = category_match
        candidate["year_match"] = year_match
        candidate["citation_match"] = citation_match
        candidate["passes_hard_filters"] = all(
            [
                title_match or not filters.get("paper_title"),
                author_match or not filters.get("author"),
                organization_match or not filters.get("organization") or candidate.get("organization_relaxed_fallback"),
                category_match or not filters.get("category") or not filters.get("category_strict"),
                year_match or not filters.get("year"),
                citation_match or min_citations <= 0,
            ]
        )

    ranked = sorted(
        candidates,
        key=lambda item: (
            item["overall_score"],
            item["semantic_score"],
            item["year"] or 0,
            item.get("citation_count") or 0,
        ),
        reverse=True,
    )
    return ranked


def _should_rewrite(ranked_candidates: list[dict[str, Any]], filters: dict[str, Any], min_relevance_score: float) -> bool:
    if not ranked_candidates:
        return True
    top_candidate = ranked_candidates[0]
    if filters.get("paper_title") and top_candidate["title_match"]:
        return False
    if _is_title_seeking_question(filters.get("question")):
        top_overall = float(top_candidate.get("overall_score") or 0.0)
        top_coverage = float(top_candidate.get("coverage_score") or 0.0)
        top_title_overlap = float(top_candidate.get("title_overlap_score") or 0.0)
        top_focus = float(top_candidate.get("focus_phrase_score") or 0.0)
        top_latent = float(top_candidate.get("latent_clue_score") or 0.0)
        best_focus = max(
            (
                float(candidate.get("coverage_score") or 0.0)
                + float(candidate.get("title_overlap_score") or 0.0) * 0.6
            )
            for candidate in ranked_candidates[:5]
        )
        best_clue_alignment = max(
            max(
                float(candidate.get("focus_phrase_score") or 0.0),
                float(candidate.get("latent_clue_score") or 0.0),
            )
            for candidate in ranked_candidates[:5]
        )
        if best_focus < 0.55:
            return True
        if best_clue_alignment < 0.12 and top_title_overlap < 0.42:
            return True
        if top_overall < 0.52:
            return True
        if max(top_focus, top_latent) < 0.08 and top_coverage < 0.55 and top_title_overlap < 0.42:
            return True
        if top_coverage < 0.45 or top_title_overlap < 0.35:
            return True
    return top_candidate["semantic_score"] < min_relevance_score


def _chat_api_key() -> str | None:
    return chat_model_route(default_model="Qwen/Qwen2.5-72B-Instruct").api_key or None


def _chat_base_url() -> str | None:
    return chat_model_route(default_model="Qwen/Qwen2.5-72B-Instruct").base_url


def _make_rewriter() -> ChatOpenAI | None:
    if _retrieval_fast_mode() or _skip_retrieval_llm_expansion():
        return None
    route = chat_model_route(
        "OPENAI_REWRITE_MODEL",
        ustc_model_env="USTC_REWRITE_MODEL",
        default_model="Qwen/Qwen2.5-7B-Instruct",
    )
    if not route.configured:
        return None
    from .model_runtime import chat_model_transport_kwargs

    return ChatOpenAI(
        model=route.model,
        temperature=0,
        openai_api_key=route.api_key,
        base_url=route.base_url,
        **chat_model_transport_kwargs(),
    )


def _make_retrieval_reasoner() -> ChatOpenAI | None:
    if _retrieval_fast_mode():
        return None
    route = chat_model_route(
        "OPENAI_RETRIEVAL_MODEL",
        ustc_model_env="USTC_RETRIEVAL_MODEL",
        default_model="Qwen/Qwen2.5-72B-Instruct",
    )
    if not route.configured:
        return None
    from .model_runtime import chat_model_transport_kwargs

    return ChatOpenAI(
        model=route.model,
        temperature=0,
        openai_api_key=route.api_key,
        base_url=route.base_url,
        **chat_model_transport_kwargs(),
    )


def _hyde_enabled() -> bool:
    return _bool_env("RETRIEVAL_HYDE_ENABLED", default=False)


def _generate_hyde_document(question: str, filters: dict[str, Any]) -> str | None:
    """Generate a hypothetical paper abstract (HyDE) to improve semantic scoring."""
    if not question or _retrieval_fast_mode() or _skip_retrieval_llm_expansion():
        return None
    reasoner = _make_retrieval_reasoner()
    if reasoner is None:
        return None
    topic = str(filters.get("topic") or "").strip()
    paper_title_hint = str(filters.get("paper_title") or "").strip()
    prompt = (
        "You are assisting a literature-search agent by generating a hypothetical paper abstract.\n"
        "Write a concise 3-5 sentence abstract that a real academic paper answering this query would contain.\n"
        "Use technical NLP/AI vocabulary. Do not invent author names, venues, years, or specific benchmark numbers.\n"
        "Return only the abstract text.\n\n"
        f"query: {question}\n"
        + (f"topic: {topic}\n" if topic else "")
        + (f"paper_title_hint: {paper_title_hint}\n" if paper_title_hint else "")
    )
    try:
        response = reasoner.invoke(prompt)
        content = str(getattr(response, "content", response) or "").strip()
        return content if len(content) > 40 else None
    except Exception:
        return None


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    return extract_json_object(raw_text)


def _extract_candidate_clue_phrases(question: str, ranked_candidates: list[dict[str, Any]], max_phrases: int = 4) -> list[str]:
    question_terms = {term.lower() for term in _extract_search_terms(question, max_terms=14)}
    phrase_scores: dict[str, tuple[str, int, int]] = {}
    for candidate in [item for item in ranked_candidates[:12] if item.get("source") != "web"]:
        title_terms = _extract_search_terms(candidate.get("title"), max_terms=12)
        for window_size in (3, 2, 1):
            for index in range(0, len(title_terms) - window_size + 1):
                phrase_terms = title_terms[index : index + window_size]
                lowered_terms = [term.lower() for term in phrase_terms]
                if window_size == 1 and lowered_terms[0] in question_terms:
                    continue
                if window_size == 2 and all(term in question_terms for term in lowered_terms):
                    continue
                if window_size == 3 and all(term in question_terms for term in lowered_terms):
                    continue
                if window_size == 1 and len(phrase_terms[0]) < 4:
                    continue
                if phrase_terms[0].lower() in GENERIC_FOCUS_BOUNDARY_TOKENS:
                    continue
                if phrase_terms[-1].lower() in GENERIC_FOCUS_BOUNDARY_TOKENS:
                    continue
                phrase = " ".join(phrase_terms)
                lowered_phrase = phrase.lower()
                if lowered_phrase in phrase_scores:
                    original, count, width = phrase_scores[lowered_phrase]
                    phrase_scores[lowered_phrase] = (original, count + 1, width)
                else:
                    phrase_scores[lowered_phrase] = (phrase, 1, window_size)

    ranked_phrases = sorted(
        phrase_scores.values(),
        key=lambda item: (item[1], item[2], len(item[0])),
        reverse=True,
    )
    return [phrase for phrase, _, _ in ranked_phrases[:max_phrases]]


def _build_candidate_clue_queries(
    question: str,
    current_filters: dict[str, Any],
    ranked_candidates: list[dict[str, Any]],
) -> list[str]:
    base_terms = _extract_search_terms(_build_compact_query(question, max_terms=10), max_terms=8)
    if not base_terms:
        base_terms = _salient_query_terms(question, current_filters, limit=8)
    clue_phrases = _extract_candidate_clue_phrases(question, ranked_candidates, max_phrases=4)
    if not base_terms or not clue_phrases:
        return []

    queries: list[str] = []
    first = clue_phrases[0].split()
    queries.append(" ".join(_dedupe_preserve(base_terms + first, limit=10)))
    if len(clue_phrases) > 1:
        second = clue_phrases[1].split()
        queries.append(" ".join(_dedupe_preserve(base_terms + first + second, limit=12)))
    if len(clue_phrases) > 2:
        second = clue_phrases[1].split()
        third = clue_phrases[2].split()
        queries.append(" ".join(_dedupe_preserve(base_terms + second + third, limit=12)))
    return _dedupe_preserve(queries, limit=3)


def _build_latent_clue_queries(
    question: str,
    current_filters: dict[str, Any],
    clue_phrases: list[str],
) -> list[str]:
    if not clue_phrases:
        return []

    anchor_terms = _extract_search_terms(_build_compact_query(question, max_terms=10), max_terms=8)
    if not anchor_terms:
        anchor_terms = _salient_query_terms(question, current_filters, limit=8)
    if not anchor_terms:
        return []

    queries: list[str] = []
    for clue_phrase in clue_phrases[:3]:
        clue_terms = _extract_search_terms(clue_phrase, max_terms=4)
        if not clue_terms:
            continue
        focused_anchor = anchor_terms[: max(4, min(len(anchor_terms), 6))]
        queries.append(" ".join(_dedupe_preserve(clue_terms + focused_anchor, limit=10)))
        queries.append(" ".join(_dedupe_preserve(clue_terms + anchor_terms, limit=12)))
    return _dedupe_preserve(queries, limit=3)


def _infer_latent_query_expansion(
    question: str,
    current_filters: dict[str, Any],
    ranked_candidates: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    heuristic_clues = _extract_candidate_clue_phrases(question, ranked_candidates, max_phrases=4)
    heuristic_queries = _build_latent_clue_queries(question, current_filters, heuristic_clues)

    reasoner = _make_retrieval_reasoner()
    if reasoner is None:
        return heuristic_clues, heuristic_queries

    rendered_candidates = [
        {
            "title": candidate.get("title"),
            "summary_hint": _sanitize_query_term(str(candidate.get("summary", ""))[:180]),
            "year": candidate.get("year"),
            "semantic_score": candidate.get("semantic_score", 0.0),
            "coverage_score": candidate.get("coverage_score", 0.0),
            "title_overlap_score": candidate.get("title_overlap_score", 0.0),
        }
        for candidate in ranked_candidates[:6]
    ]
    prompt = (
        "You are recovering hidden retrieval clues for a literature-search agent.\n"
        "The user may describe a paper indirectly by contribution, artifact, theorem, benchmark, or surrounding context.\n"
        "Infer short technical clue phrases that are likely to appear in the target paper title or abstract.\n"
        "You may hypothesize terminology only when it is strongly entailed by the user request or strongly suggested by near-miss candidates.\n"
        "Return JSON only with keys clue_phrases and query_variants.\n"
        "clue_phrases: up to 4 short English phrases, each 1 to 5 words.\n"
        "query_variants: up to 3 short English search queries that combine original request terms with the inferred clues.\n"
        "Do not output full paper titles, author names, venues, or years.\n"
        "Prefer rare technical descriptors over broad topics.\n\n"
        f"user_question: {question}\n"
        f"current_filters: {current_filters}\n"
        f"heuristic_clues: {heuristic_clues}\n"
        f"top_failed_candidates: {rendered_candidates}\n"
    )
    try:
        response = reasoner.invoke(prompt)
        payload, _ = validate_or_repair_json(
            reasoner,
            getattr(response, "content", response),
            QueryExpansionOutput,
            context=prompt,
            repair_guidance=(
                "clue_phrases must be short phrases and query_variants must be short English search queries. "
                "Do not invent exact paper titles, author names, venues, or years."
            ),
        )
    except Exception:
        payload = {}

    llm_clues = [
        _sanitize_query_term(value)
        for value in payload.get("clue_phrases", [])
        if isinstance(value, str) and 1 <= len(value.split()) <= 5
    ]
    llm_queries = [
        _sanitize_query_term(value)
        for value in payload.get("query_variants", [])
        if isinstance(value, str) and value.strip()
    ]
    merged_clues = _dedupe_preserve(heuristic_clues + llm_clues, limit=4)
    merged_queries = _dedupe_preserve(
        heuristic_queries + _build_latent_clue_queries(question, current_filters, merged_clues) + llm_queries,
        limit=3,
    )
    return merged_clues, merged_queries


def _render_candidate_for_rerank(candidate: dict[str, Any], summary_chars: int) -> str:
    title = _sanitize_query_term(str(candidate.get("title") or ""))
    summary = _sanitize_query_term(str(candidate.get("summary") or ""))[:summary_chars]
    year = candidate.get("year") or "n/a"
    source = candidate.get("source") or "unknown"
    return f"title: {title}\nyear: {year}\nsource: {source}\nabstract: {summary}"


def _siliconflow_rerank_candidates(
    question: str,
    ranked_candidates: list[dict[str, Any]],
    candidate_window: int,
    output_count: int,
    summary_chars: int,
) -> list[dict[str, Any]] | None:
    if not _siliconflow_rerank_enabled() or not ranked_candidates or candidate_window <= 0:
        return None

    api_key = _siliconflow_api_key()
    if not api_key:
        return None

    shortlist = ranked_candidates[:candidate_window]
    documents = [
        _render_candidate_for_rerank(candidate, summary_chars=summary_chars)
        for candidate in shortlist
    ]
    top_n = max(1, min(output_count, len(documents)))
    route = rerank_model_route()
    payload: dict[str, Any] = {
        "model": route.model,
        "query": str(question or "").strip(),
        "documents": documents,
        "top_n": top_n,
        "return_documents": False,
    }
    if route.max_chunks_per_doc is not None:
        payload["max_chunks_per_doc"] = route.max_chunks_per_doc

    try:
        response = requests.post(
            f"{_siliconflow_api_base()}/rerank",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=route.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
    except Exception:
        return None

    results = data.get("results")
    if not isinstance(results, list):
        return None

    selected_indices: list[int] = []
    scores: dict[int, float] = {}
    seen: set[int] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        if not isinstance(index, int) or index < 0 or index >= len(shortlist) or index in seen:
            continue
        seen.add(index)
        selected_indices.append(index)
        try:
            scores[index] = float(item.get("relevance_score"))
        except (TypeError, ValueError):
            pass

    if not selected_indices:
        return None

    reordered: list[dict[str, Any]] = []
    for index in selected_indices:
        candidate = dict(shortlist[index])
        if index in scores:
            candidate["siliconflow_rerank_score"] = scores[index]
        reordered.append(candidate)

    remaining = [
        candidate
        for index, candidate in enumerate(shortlist)
        if index not in seen
    ]
    tail = ranked_candidates[candidate_window:]
    return reordered + remaining + tail


def _llm_rerank_candidates(
    question: str,
    filters: dict[str, Any],
    ranked_candidates: list[dict[str, Any]],
    output_count: int,
) -> list[dict[str, Any]]:
    if not ranked_candidates or output_count <= 0:
        return ranked_candidates
    force_large_rerank = _large_rerank_mode_enabled()
    if not force_large_rerank and not (
            _prefers_foundational_work(question)
            or _is_title_seeking_question(question)
            or bool(filters.get("latent_clues"))
            or len(str(question or "").split()) >= 11
            or "where can i find" in str(question or "").lower()
    ):
        return ranked_candidates

    rerank_target_count = _llm_rerank_output_count(output_count)
    prefers_foundational = _prefers_foundational_work(question)
    summary_chars = 520 if force_large_rerank else 220
    initial_window = min(len(ranked_candidates), _llm_rerank_window() if rerank_target_count >= 10 else 40)

    siliconflow_reranked = _siliconflow_rerank_candidates(
        question=question,
        ranked_candidates=ranked_candidates,
        candidate_window=initial_window,
        output_count=rerank_target_count,
        summary_chars=summary_chars,
    )
    if siliconflow_reranked is not None:
        return siliconflow_reranked

    reasoner = _make_retrieval_reasoner()
    if reasoner is None:
        return ranked_candidates

    if force_large_rerank:
        candidate_windows = _dedupe_ints([initial_window, 70, 50, 30], minimum=1, maximum=len(ranked_candidates))
    else:
        candidate_windows = [initial_window]

    payload: dict[str, Any] = {}
    candidate_window = candidate_windows[0]
    shortlist = ranked_candidates[:candidate_window]
    for window in candidate_windows:
        candidate_window = window
        shortlist = ranked_candidates[:candidate_window]
        rendered_candidates = [
            (
                f"{index}. title={candidate['title']} | year={candidate.get('year') or 'n/a'} | "
                f"source={candidate.get('source', 'unknown')} | overall={candidate.get('overall_score', 0.0):.3f} | "
                f"semantic={candidate.get('semantic_score', 0.0):.3f} | coverage={candidate.get('coverage_score', 0.0):.3f} | "
                f"title_overlap={candidate.get('title_overlap_score', 0.0):.3f} | "
                f"latent_clue={candidate.get('latent_clue_score', 0.0):.3f} | "
                f"summary_hint={_sanitize_query_term(str(candidate.get('summary', ''))[:summary_chars])}"
            )
            for index, candidate in enumerate(shortlist, start=1)
        ]
        prompt = (
            "You are reranking literature-search candidates for a research agent.\n"
            "Return JSON only with key ordered_indices.\n"
            f"ordered_indices must be a list of up to {min(rerank_target_count, candidate_window)} integers chosen only from the candidate numbers.\n"
            "Choose the candidates that most likely satisfy the user's actual request.\n"
            "Prioritize exact or foundational matches over broad surveys and generic benchmark papers.\n"
            "If the query asks which paper, what paper, where to find, or who first proved something, prefer the most specific likely target paper.\n"
            "Prefer candidates that align with rare inferred clue phrases when such clues are present.\n"
            "Use summary_hint to detect matching objectives, tasks, losses, evaluation setup, or training strategy when the title alone is not enough.\n"
            "Use the provided scores as hints, not as hard rules.\n"
            "This is a title+abstract rerank pass: do not reward a candidate unless its title or summary_hint supports the query.\n"
            f"Prefer earlier papers when foundational_preference={prefers_foundational}.\n\n"
            f"user_query: {question}\n"
            f"filters: {filters}\n"
            "candidates:\n"
            + "\n".join(rendered_candidates)
        )
        try:
            response = reasoner.invoke(prompt)
            payload, _ = validate_or_repair_json(
                reasoner,
                getattr(response, "content", response),
                CandidateRerankOutput,
                context=prompt,
                repair_guidance=(
                    "ordered_indices must contain only candidate numbers from the provided list, without duplicates."
                ),
            )
            if isinstance(payload.get("ordered_indices"), list):
                break
        except Exception:
            payload = {}
            continue
    else:
        return ranked_candidates

    raw_indices = payload.get("ordered_indices")
    if not isinstance(raw_indices, list):
        return ranked_candidates

    selected_indices: list[int] = []
    seen: set[int] = set()
    for value in raw_indices:
        if not isinstance(value, int):
            continue
        if value < 1 or value > candidate_window or value in seen:
            continue
        seen.add(value)
        selected_indices.append(value)
        if len(selected_indices) >= min(rerank_target_count, candidate_window):
            break

    if not selected_indices:
        return ranked_candidates

    reordered = [shortlist[index - 1] for index in selected_indices]
    remaining = [
        candidate
        for index, candidate in enumerate(shortlist, start=1)
        if index not in seen
    ]
    tail = ranked_candidates[candidate_window:]
    return reordered + remaining + tail


def _finalize_ranked_candidates(
    question: str,
    filters: dict[str, Any],
    ranked_candidates: list[dict[str, Any]],
    count: int,
) -> list[dict[str, Any]]:
    if not ranked_candidates:
        return []

    def passes_non_organization_filters(candidate: dict[str, Any]) -> bool:
        return all(
            [
                candidate.get("title_match") or not filters.get("paper_title"),
                candidate.get("author_match") or not filters.get("author"),
                candidate.get("category_match") or not filters.get("category") or not filters.get("category_strict"),
                candidate.get("year_match") or not filters.get("year"),
                candidate.get("citation_match") or int(filters.get("citation_count") or 0) <= 0,
            ]
        )

    def has_topic_alignment(candidate: dict[str, Any]) -> bool:
        if not (filters.get("topic") or filters.get("paper_title")):
            return True
        if filters.get("paper_title"):
            return bool(candidate.get("title_match"))
        semantic = float(candidate.get("semantic_score") or 0.0)
        coverage = float(candidate.get("coverage_score") or 0.0)
        title_overlap = float(candidate.get("title_overlap_score") or 0.0)
        focus = float(candidate.get("focus_phrase_score") or 0.0)
        variant_title = float(candidate.get("variant_title_score") or 0.0)
        latent = float(candidate.get("latent_clue_score") or 0.0)
        return (
            coverage >= 0.25
            or title_overlap >= 0.25
            or focus >= 0.20
            or variant_title >= 0.25
            or latent >= 0.20
            or semantic >= 0.52
        )

    if _retrieval_fast_mode():
        filtered = [candidate for candidate in ranked_candidates if candidate["passes_hard_filters"]]
        if filters.get("organization"):
            filtered = [candidate for candidate in filtered if has_topic_alignment(candidate)]
            relaxed = [
                candidate
                for candidate in ranked_candidates
                if candidate.get("organization_relaxed_fallback")
            ]
            relaxed_with_other_filters = [
                candidate
                for candidate in relaxed
                if passes_non_organization_filters(candidate) and has_topic_alignment(candidate)
            ]
            return (filtered or relaxed_with_other_filters)[:count]
        return (filtered or ranked_candidates)[:count]
    reranked = _llm_rerank_candidates(
        question,
        filters,
        ranked_candidates,
        output_count=_llm_rerank_output_count(max(count, 1)),
    )
    filtered = [candidate for candidate in reranked if candidate["passes_hard_filters"]]
    if filters.get("organization"):
        filtered = [candidate for candidate in filtered if has_topic_alignment(candidate)]
        relaxed = [
            candidate
            for candidate in reranked
            if candidate.get("organization_relaxed_fallback")
        ]
        relaxed_with_other_filters = [
            candidate
            for candidate in relaxed
            if passes_non_organization_filters(candidate) and has_topic_alignment(candidate)
        ]
        return (filtered or relaxed_with_other_filters)[:count]
    return (filtered or reranked)[:count]


def _rewrite_search_filters(
    question: str,
    current_filters: dict[str, Any],
    ranked_candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    rewritten = deepcopy(current_filters)
    heuristic_variants = _build_candidate_clue_queries(question, current_filters, ranked_candidates)
    latent_clues, latent_variants = _infer_latent_query_expansion(question, current_filters, ranked_candidates)
    llm_variants: list[str] = []
    reasoner = _make_retrieval_reasoner()
    if reasoner is not None:
        failures = [
            {
                "title": candidate["title"],
                "year": candidate["year"],
                "semantic_score": candidate["semantic_score"],
                "coverage_score": candidate.get("coverage_score", 0.0),
            }
            for candidate in ranked_candidates[:5]
        ]
        prompt = (
            "You are refining a paper search request after weak retrieval.\n"
            "Return JSON only with keys: topic, author, category, query_variants.\n"
            "query_variants must be a list of up to 3 short English search queries.\n"
            "Use near-miss titles only as weak clues about terminology.\n"
            "Do not invent exact paper titles, authors, or years.\n"
            "Preserve rare technical terms from the user question, including acronyms, kernels, metrics, and benchmark names.\n"
            "If you add new clue terms, do so only inside query_variants.\n\n"
            f"user_question: {question}\n"
            f"current_filters: {current_filters}\n"
            f"latent_clues: {latent_clues}\n"
            f"top_failed_candidates: {failures}\n"
        )
        try:
            response = reasoner.invoke(prompt)
            payload, _ = validate_or_repair_json(
                reasoner,
                getattr(response, "content", response),
                SearchFilterRewriteOutput,
                context=prompt,
                repair_guidance=(
                    "Only update topic, author, category, or query_variants when the evidence strongly supports it. "
                    "query_variants must stay short and search-friendly."
                ),
            )
        except Exception:
            payload = {}
    else:
        payload = {}

    changed = False
    for key in ("topic", "author", "category"):
        value = payload.get(key)
        if isinstance(value, str):
            cleaned = " ".join(value.split()).strip()
            if cleaned and cleaned != current_filters.get(key):
                rewritten[key] = cleaned
                changed = True
    if isinstance(payload.get("query_variants"), list):
        llm_variants = [str(value).strip() for value in payload["query_variants"] if str(value).strip()]

    merged_clues = _dedupe_preserve(list(current_filters.get("latent_clues") or []) + latent_clues, limit=4)
    if merged_clues != list(current_filters.get("latent_clues") or []):
        rewritten["latent_clues"] = merged_clues
        changed = True

    merged_variants = _dedupe_preserve(
        list(current_filters.get("query_variants") or []) + heuristic_variants + latent_variants + llm_variants,
        limit=_source_query_limit(),
    )
    if merged_variants != list(current_filters.get("query_variants") or []):
        rewritten["query_variants"] = merged_variants
        changed = True

    return rewritten if changed else current_filters


def _format_candidate(candidate: dict[str, Any], rank: int) -> str:
    authors = ", ".join(candidate["authors"][:3]) or "n/a"
    categories = ", ".join(candidate["categories"][:3]) or "n/a"
    citations = candidate["citation_count"] if candidate["citation_count"] is not None else "n/a"
    summary_hint = _sanitize_query_term(candidate.get("summary") or "")
    if len(summary_hint) > 260:
        summary_hint = summary_hint[:260].rstrip() + " ..."
    line = (
        f"{rank}. {candidate['title']} | source={candidate.get('source', 'unknown')} | year={candidate['year'] or 'n/a'} | "
        f"score={candidate['overall_score']:.3f} | semantic={candidate['semantic_score']:.3f} | "
        f"coverage={candidate.get('coverage_score', 0.0):.3f} | title_overlap={candidate.get('title_overlap_score', 0.0):.3f} | "
        f"variant_title={candidate.get('variant_title_score', 0.0):.3f} | "
        f"variant_source={candidate.get('variant_source') or 'unknown'} | "
        f"query_variant={_sanitize_query_term(candidate.get('query_variant') or '')} | "
        f"focus_phrase={candidate.get('focus_phrase_score', 0.0):.3f} | "
        f"latent_clue={candidate.get('latent_clue_score', 0.0):.3f} | "
        f"citations={citations} | authors={authors} | categories={categories}"
    )
    if candidate.get("organization_relaxed_fallback"):
        line += " | organization_match=unverified_relaxed_fallback"
    if summary_hint:
        line += f"\nsummary_hint: {summary_hint}"
    return line


def _backfill_missing_candidate_summaries_from_local_chunks(candidates: list[dict[str, Any]]) -> None:
    for candidate in candidates:
        if str(candidate.get("summary") or "").strip():
            continue
        title = str(candidate.get("title") or "").strip()
        if not title:
            continue
        chunks = _local_chunks_for_paper_title(title, limit=2)
        if not chunks:
            continue
        preview = " ".join(str(record.get("page_content") or "").split() for record in chunks)
        preview = " ".join(preview.split()).strip()
        if len(preview) < 120:
            continue
        candidate["summary"] = preview[:420].rstrip() + (" ..." if len(preview) > 420 else "")
        candidate["summary_source"] = "indexed_fulltext_excerpt"


@tool
def arxiv_research_tool(
    question: str,
    topic: str | None = None,
    paper_title: str | None = None,
    author: str | None = None,
    organization: str | None = None,
    year: int | None = None,
    category: str | None = None,
    category_strict: bool = False,
    citation_count: int = 0,
    count: int = 3,
    sort_mode: str = "relevance_then_recency",
    rewrite_limit: int = 1,
    min_relevance_score: float = DEFAULT_MIN_RELEVANCE,
) -> str:
    """Search arXiv with structured filters, rerank candidates, and ingest full-text semantic chunks."""

    bounded_count = max(1, min(max(int(count), _minimum_retrieval_count()), _maximum_retrieval_count()))
    bounded_rewrite_limit = (
        0
        if _retrieval_fast_mode() or _bool_env("RETRIEVAL_SKIP_LLM_REWRITE", default=False)
        else max(0, min(int(rewrite_limit), MAX_REWRITE_LIMIT))
    )
    min_relevance = float(min_relevance_score or DEFAULT_MIN_RELEVANCE)

    base_filters = {
        "question": (question or "").strip(),
        "topic": (topic or "").strip() or None,
        "paper_title": (paper_title or "").strip() or None,
        "author": (author or "").strip() or None,
        "organization": (organization or "").strip() or None,
        "year": int(year) if year else None,
        "category": (category or "").strip() or None,
        "category_strict": bool(category_strict),
        "citation_count": max(0, int(citation_count or 0)),
        "year_is_lower_bound": _year_filter_is_lower_bound(question),
        "count": bounded_count,
        "sort_mode": sort_mode or "relevance_then_recency",
        "rewrite_limit": bounded_rewrite_limit,
        "min_relevance_score": min_relevance,
        "query_variants": [],
        "latent_clues": [],
    }
    if (
        base_filters.get("topic")
        and re.fullmatch(
            r"\s*(?:多给我|再给我|给我|找|要)?\s*\d+\s*(?:篇|个|条)?\s*",
            base_filters["question"],
        )
    ):
        base_filters["question"] = base_filters["topic"]
    base_filters = _bootstrap_search_filters(base_filters)

    if not any([base_filters["topic"], base_filters["paper_title"], base_filters["author"], base_filters["organization"], base_filters["category"]]):
        return "No actionable search filters were provided."

    pool_size = _candidate_pool_size(bounded_count)
    if _is_title_seeking_question(base_filters["question"]):
        pool_size = max(pool_size, 24)
    attempt_logs: list[str] = []
    search_filters = deepcopy(base_filters)
    final_ranked: list[dict[str, Any]] = []

    for attempt in range(bounded_rewrite_limit + 1):
        query, candidates = _search_candidates(search_filters, pool_size)
        if not candidates and search_filters["category"] and not search_filters.get("category_strict"):
            relaxed_filters = deepcopy(search_filters)
            relaxed_category = relaxed_filters["category"]
            relaxed_filters["category"] = None
            query, candidates = _search_candidates(relaxed_filters, pool_size)
            if candidates:
                attempt_logs.append(
                    f"attempt={attempt + 1} relaxed_category={relaxed_category}"
                )
                search_filters = relaxed_filters

        if search_filters["citation_count"] > 0:
            _enrich_candidates_with_citations(candidates, limit=min(len(candidates), 10))

        ranked = _score_candidates(base_filters["question"], search_filters, candidates)
        top_semantic = ranked[0]["semantic_score"] if ranked else 0.0
        attempt_logs.append(
            f"attempt={attempt + 1} query={query} candidates={len(ranked)} top_semantic={top_semantic:.3f}"
        )

        final_ranked = ranked
        if not _should_rewrite(ranked, search_filters, min_relevance):
            break
        if attempt >= bounded_rewrite_limit:
            break

        rewritten_filters = _rewrite_search_filters(base_filters["question"], search_filters, ranked)
        if rewritten_filters == search_filters:
            break
        search_filters = rewritten_filters

    selected = _finalize_ranked_candidates(
        base_filters["question"],
        search_filters,
        final_ranked,
        bounded_count,
    )
    if not selected:
        if base_filters.get("organization"):
            return (
                f"No papers were found with author affiliation explicitly matching {base_filters['organization']}.\n"
                + "\n".join(attempt_logs)
            )
        return "No papers were found after structured retrieval and reranking.\n" + "\n".join(attempt_logs)

    if _fast_skip_fulltext_ingest():
        lines = [
            "Structured retrieval summary:",
            f"sort_mode={base_filters['sort_mode']}",
            "fast_mode=true",
            *attempt_logs,
            "ranked_results:",
            *[_format_candidate(candidate, index) for index, candidate in enumerate(selected, start=1)],
            "fulltext_ingestion=skipped_fast_mode",
        ]
        return "\n".join(lines)

    embeddings = get_embedding_provider()
    already_indexed: list[str] = []
    to_download: list[dict[str, Any]] = []
    no_pdf_available: list[str] = []
    for candidate in selected:
        candidate_id = str(candidate.get("arxiv_id") or "")
        if candidate_id and paper_already_indexed(candidate_id):
            already_indexed.append(candidate["title"])
        elif not candidate.get("pdf_url"):
            no_pdf_available.append(candidate["title"])
        else:
            to_download.append(candidate)

    downloaded_payloads: list[dict[str, Any]] = []
    if to_download:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(to_download))) as executor:
            futures = [executor.submit(download_pdf, candidate) for candidate in to_download]
            for future in concurrent.futures.as_completed(futures):
                payload = future.result()
                if payload:
                    downloaded_payloads.append(payload)

    existing_chunk_ids = {record["chunk_id"] for record in load_sparse_records()}
    indexed_titles: list[str] = []
    failed_ingestion: list[str] = []
    total_chunks = 0

    for payload in downloaded_payloads:
        documents, records = build_fulltext_documents(
            payload["candidate"],
            payload["path"],
            payload["safe_title"],
        )
        if not documents:
            failed_ingestion.append(payload["candidate"]["title"])
            continue

        records_to_add: list[dict[str, Any]] = []
        for record in records:
            chunk_id = record["chunk_id"]
            if chunk_id in existing_chunk_ids:
                continue
            records_to_add.append(record)
            existing_chunk_ids.add(chunk_id)

        if not records_to_add:
            already_indexed.append(payload["candidate"]["title"])
            continue

        try:
            append_sparse_records(records_to_add, embedding_provider=embeddings)
        except Exception:
            failed_ingestion.append(payload["candidate"]["title"])
            continue

        indexed_titles.append(payload["candidate"]["title"])
        total_chunks += len(records_to_add)

    _backfill_missing_candidate_summaries_from_local_chunks(selected)

    lines = [
        "Structured retrieval summary:",
        f"sort_mode={base_filters['sort_mode']}",
        *attempt_logs,
        "ranked_results:",
        *[_format_candidate(candidate, index) for index, candidate in enumerate(selected, start=1)],
    ]
    if indexed_titles:
        lines.append(f"indexed_fulltext_papers={', '.join(indexed_titles)}")
        lines.append(f"indexed_fulltext_chunks={total_chunks}")
    if already_indexed:
        lines.append(f"already_indexed={', '.join(already_indexed)}")
    if failed_ingestion:
        lines.append(f"failed_fulltext_ingestion={', '.join(failed_ingestion)}")
    if no_pdf_available:
        lines.append(f"no_open_access_pdf={', '.join(no_pdf_available)}")
    return "\n".join(lines)


@tool
def query_research_db(question: str) -> str:
    """Query the local research database with hybrid retrieval and reranking."""
    if not str(question or "").strip():
        return "Please provide a research question for local retrieval."
    if not load_sparse_records():
        return "No indexed full-text chunks were found in the local research database."

    docs = hybrid_retrieve(question)
    if not docs:
        return "No relevant local documents were found."
    return "\n\n".join(["Hybrid retrieval summary:"] + [format_retrieved_chunk(doc, index) for index, doc in enumerate(docs, start=1)])


def _local_chunks_for_paper_title(paper_title: str, limit: int = 4) -> list[dict[str, Any]]:
    matched_records: list[dict[str, Any]] = []
    normalized_title = str(paper_title or "").strip()
    if not normalized_title:
        return []

    for record in load_sparse_records():
        metadata = record.get("metadata", {}) if isinstance(record.get("metadata"), dict) else {}
        candidate_title = str(metadata.get("paper_title") or metadata.get("source") or "").strip()
        if not candidate_title:
            continue
        if _text_matches(normalized_title, candidate_title):
            matched_records.append(record)

    matched_records.sort(
        key=lambda item: int((item.get("metadata", {}) or {}).get("chunk_index") or 0)
    )
    return matched_records[:limit]


def _remote_candidate_for_title(paper_title: str) -> dict[str, Any] | None:
    filters = {
        "question": paper_title,
        "topic": None,
        "paper_title": paper_title,
        "author": None,
        "year": None,
        "category": None,
        "category_strict": False,
        "citation_count": 0,
        "count": 1,
        "sort_mode": "relevance_then_recency",
        "rewrite_limit": 0,
        "min_relevance_score": DEFAULT_MIN_RELEVANCE,
        "query_variants": [],
        "latent_clues": [],
    }
    _, candidates = _search_candidates(filters, pool_size=8)
    ranked = _score_candidates(paper_title, filters, candidates)
    if not ranked:
        return None
    top_candidate = ranked[0]
    if _text_matches(paper_title, top_candidate.get("title", "")):
        return top_candidate
    return None


@tool
def summarize_paper_tool(paper_title: str) -> str:
    """Summarize a paper using indexed full text when available, or metadata when not."""
    normalized_title = str(paper_title or "").strip()
    if not normalized_title:
        return "Please provide the paper title you want summarized."

    local_chunks = _local_chunks_for_paper_title(normalized_title, limit=4)
    reasoner = _make_retrieval_reasoner()

    if local_chunks:
        chunk_blocks: list[str] = []
        for index, record in enumerate(local_chunks, start=1):
            metadata = record.get("metadata", {}) if isinstance(record.get("metadata"), dict) else {}
            chunk_blocks.append(
                (
                    f"chunk_{index} | title={metadata.get('paper_title', normalized_title)} | "
                    f"year={metadata.get('year', 'n/a')} | chunk_index={metadata.get('chunk_index', 'n/a')}\n"
                    f"{record.get('page_content', '')[:1600]}"
                )
            )
        evidence = "\n\n".join(chunk_blocks)
        if reasoner is None:
            preview = " ".join(record.get("page_content", "") for record in local_chunks[:2]).strip()
            preview = preview[:900].rstrip() + (" ..." if len(preview) > 900 else "")
            return f"Paper: {normalized_title}\nGrounded summary from indexed chunks:\n{preview}"

        prompt = (
            "You are summarizing a research paper for a literature-search agent.\n"
            "Use only the provided paper chunks.\n"
            "Write a concise grounded summary with three parts:\n"
            "1. What the paper studies\n"
            "2. Main method or contribution\n"
            "3. Why it matters\n"
            "If the evidence is partial, say that the summary is based on indexed excerpts.\n\n"
            f"paper_title: {normalized_title}\n\n"
            f"paper_chunks:\n{evidence}"
        )
        try:
            response = reasoner.invoke(prompt)
            summary = _sanitize_query_term(getattr(response, "content", response))
        except Exception:
            summary = ""
        if summary:
            return summary

    candidate = _remote_candidate_for_title(normalized_title)
    if candidate is not None:
        title = candidate.get("title") or normalized_title
        authors = ", ".join(candidate.get("authors", [])[:4]) or "n/a"
        year = candidate.get("year") or "n/a"
        summary_hint = _sanitize_query_term(candidate.get("summary") or "")
        if summary_hint:
            return (
                f"Paper: {title}\n"
                f"Year: {year}\n"
                f"Authors: {authors}\n"
                f"Grounded summary from metadata/abstract:\n{summary_hint}"
            )
        return f"Paper: {title}\nYear: {year}\nAuthors: {authors}\nI found the paper, but only limited metadata was available for summarization."

    return "I could not find grounded paper content for that title. Try searching the paper first so it can be indexed, then ask for a summary."
