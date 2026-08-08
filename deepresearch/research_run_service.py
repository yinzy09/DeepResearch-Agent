"""Project-oriented research planning and execution service."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import socket
import threading
import unicodedata
from datetime import datetime, timezone
from functools import lru_cache
from time import perf_counter
from typing import Any, Callable
from uuid import uuid4

from deepresearch.application.citation_expansion import CitationExpansionOutcome, CitationExpansionService
from deepresearch.application.discovery import (
    DiscoveryOutcome,
    DiscoveryService,
    LlmScholarlyQueryPlanner,
    count_retrieval_routes,
    fuse_candidates,
    has_nonlexical_retrieval_signal,
    normalize_research_topic,
)
from deepresearch.application.synthesis import (
    ExtractiveClaimGenerator,
    SynthesisOutcome,
    SynthesisService,
    default_claim_entailment_verifier,
)
from deepresearch.application.review_composition import (
    ReviewCompositionOutcome,
    ReviewOutline,
    compose_verified_review,
    default_review_composer,
)
from deepresearch.domain import (
    DiscoveryQuery,
    EvidenceSpan,
    PaperRecord,
    ResearchPlan,
    ResearchScope,
    ResearchStep,
    RunStatus,
    SourceDocument,
)
from deepresearch.infrastructure.scholarly import ArxivConnector, CrossrefConnector, OpenAlexConnector, SemanticScholarConnector
from deepresearch.infrastructure.candidate_hybrid import DenseCandidateHybridRanker
from deepresearch.infrastructure.documents import AcquisitionPolicy, DocumentFetcher, EvidenceIngestionService, IngestionOutcome
from deepresearch.infrastructure.reranking import OpenAICompatiblePaperReranker

from .error_policy import public_error
from .credentials import api_credential
from .intent_planning import (
    IntentPlanningOutcome,
    ResearchIntentPlanner,
    default_research_intent_planner,
)
from .model_runtime import chat_model_transport_kwargs
from .model_providers import chat_model_route, rerank_model_route
from .research_harness import build_structured_request
from .observability import observe_run
from .research_projects import (
    append_run_event,
    claim_research_run,
    complete_research_run_step,
    fail_research_run_step,
    get_research_report_for_run,
    get_research_project_for_user,
    get_research_run_for_user,
    get_research_run_step,
    heartbeat_research_run,
    list_run_evidence,
    list_run_papers,
    mark_research_run_cancelled,
    replace_run_papers_and_evidence,
    replace_synthesis_artifacts,
    run_cancel_requested,
    start_research_run_step,
    update_research_run,
    upsert_research_report,
    upsert_source_documents_and_evidence,
)


LOGGER = logging.getLogger("deepresearch.research_run")
_DEFAULT_INTENT_PLANNER = object()


class _PersistedOutlineComposer:
    """Reapply deterministic rendering without another model call."""

    last_usage: dict[str, int] = {}

    def __init__(self, outline: ReviewOutline) -> None:
        self.outline = outline

    def plan(self, question: str, accepted_claims: list[Any]) -> ReviewOutline:
        del question, accepted_claims
        return self.outline.model_copy(deep=True)


def build_project_plan(
    query: str,
    *,
    intent_planner: ResearchIntentPlanner | None | object = _DEFAULT_INTENT_PLANNER,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a durable plan from an LLM-structured request or safe fallback.

    The model is the primary path whenever the configured chat route is
    available.  Its output is schema-checked and grounded by the intent
    planner.  Deterministic topic compaction remains only as an availability
    fallback, never as a second rewrite of a valid model topic.
    """

    protected_request = build_structured_request(query, {})
    resolved_planner = (
        default_research_intent_planner()
        if intent_planner is _DEFAULT_INTENT_PLANNER
        else intent_planner
    )
    planning_outcome: IntentPlanningOutcome | None = None
    if resolved_planner is not None:
        try:
            planning_outcome = resolved_planner.plan(query)
        except Exception as exc:
            planning_outcome = IntentPlanningOutcome(
                attempted=True,
                error=f"planner_exception_{type(exc).__name__}",
            )

    if planning_outcome is not None and planning_outcome.succeeded:
        planner_payload = dict(planning_outcome.payload)
        planner_payload["question"] = query.strip()
        planner_payload["_planner_consulted"] = True
        normalized = build_structured_request(query, planner_payload)
        risk_flags = list(normalized.get("risk_flags") or [])
        risk_flags.append("llm_intent_planner_used")
        if planning_outcome.repair_attempts:
            risk_flags.append("planner_json_repaired")
        risk_flags.extend(
            f"planner_ungrounded_{field}_rejected"
            for field in planning_outcome.rejected_fields
        )
        risk_flags.extend(
            f"planner_{field}_normalized"
            for field in planning_outcome.normalized_fields
        )
        normalized["risk_flags"] = list(dict.fromkeys(risk_flags))
        trace = list(normalized.get("normalization_trace") or [])
        trace.append(
            {
                "stage": "intent_planner",
                "decision": "llm_payload_accepted",
                "repair_attempts": planning_outcome.repair_attempts,
                "rejected_fields": list(planning_outcome.rejected_fields),
                "normalized_fields": list(planning_outcome.normalized_fields),
                "seconds": planning_outcome.seconds,
                "model": planning_outcome.model,
            }
        )
        normalized["normalization_trace"] = trace
    else:
        normalized = protected_request
        fallback_flags = list(normalized.get("risk_flags") or [])
        if resolved_planner is None:
            fallback_flags.append("intent_planner_unavailable")
        elif planning_outcome is not None:
            fallback_flags.append("intent_planner_fallback_used")
        normalized["risk_flags"] = list(dict.fromkeys(fallback_flags))
        if planning_outcome is not None:
            trace = list(normalized.get("normalization_trace") or [])
            trace.append(
                {
                    "stage": "intent_planner",
                    "decision": "deterministic_fallback",
                    "reason": planning_outcome.error or "planner_failed",
                    "repair_attempts": planning_outcome.repair_attempts,
                    "rejected_fields": list(planning_outcome.rejected_fields),
                    "normalized_fields": list(planning_outcome.normalized_fields),
                    "seconds": planning_outcome.seconds,
                    "model": planning_outcome.model,
                }
            )
            normalized["normalization_trace"] = trace

    if normalized.get("intent") == "search_papers" and not any(
        normalized.get(field)
        for field in ("topic", "paper_title", "author", "organization", "category")
    ):
        raw_topic = query.strip()
        normalized_topic = normalize_research_topic(raw_topic, max_terms=32)
        normalized["topic"] = normalized_topic or raw_topic
        normalized["risk_flags"] = list(normalized.get("risk_flags") or []) + [
            "project_runner_topic_fallback",
        ]
        if normalized["topic"] != raw_topic:
            normalized["risk_flags"].append("deterministic_topic_normalized")
            trace = list(normalized.get("normalization_trace") or [])
            trace.append(
                {
                    "stage": "normalizer.fallback",
                    "decision": "topic_compacted",
                    "before": raw_topic,
                    "after": normalized["topic"],
                }
            )
            normalized["normalization_trace"] = trace
    explicit_count = _explicit_requested_count(query)
    planner_count = (
        _safe_int(planning_outcome.payload.get("count"))
        if planning_outcome is not None and planning_outcome.succeeded
        else None
    )
    normalized["count"] = (
        explicit_count
        if explicit_count is not None
        else max(1, min(planner_count, 200)) if planner_count is not None else None
    )
    if normalized["count"] is not None:
        normalized["risk_flags"] = [
            flag
            for flag in normalized.get("risk_flags", [])
            if not str(flag).startswith("count_capped_to_")
        ]
    discovery_inputs = {
        key: value
        for key, value in {
            "topic": normalized.get("topic"),
            "paper_title": normalized.get("paper_title"),
            "author": normalized.get("author"),
            "organization": normalized.get("organization"),
            "year": normalized.get("year"),
            "year_from": normalized.get("year_from"),
            "year_to": normalized.get("year_to"),
            "year_is_lower_bound": normalized.get("year_is_lower_bound"),
            "category": normalized.get("category"),
            "citation_count": normalized.get("citation_count"),
            "count": normalized.get("count"),
        }.items()
        if value is not None
    }
    steps = [
        ResearchStep(step_id="discover", kind="discover", title="Discover and fuse scholarly candidates", inputs=discovery_inputs),
        ResearchStep(step_id="screen", kind="screen", title="Screen and rank candidates", depends_on=["discover"]),
        ResearchStep(
            step_id="citations",
            kind="expand_citations",
            title="Expand backward citations when enabled by scope",
            depends_on=["screen"],
        ),
        ResearchStep(
            step_id="ingest",
            kind="ingest",
            title="Ingest authorized full text when required by scope",
            depends_on=["citations"],
        ),
        ResearchStep(step_id="matrix", kind="build_matrix", title="Build the evidence matrix", depends_on=["ingest"]),
        ResearchStep(step_id="synthesize", kind="synthesize", title="Generate atomic evidence-grounded claims", depends_on=["matrix"]),
        ResearchStep(step_id="verify", kind="verify", title="Verify citations and render the report", depends_on=["synthesize"]),
    ]
    return normalized, [step.model_dump(mode="json") for step in steps]


def build_discovery_query(
    query: str,
    normalized: dict[str, Any],
    scope_payload: dict[str, Any] | None = None,
) -> DiscoveryQuery:
    raw_scope = dict(scope_payload or {})
    scope_fields = set(ResearchScope.model_fields)
    scope = ResearchScope.model_validate({key: value for key, value in raw_scope.items() if key in scope_fields})
    normalized_year = _safe_int(normalized.get("year"))
    normalized_year_from = _safe_int(normalized.get("year_from"))
    normalized_year_to = _safe_int(normalized.get("year_to"))
    year_from = scope.year_from
    year_to = scope.year_to
    if year_from is None and year_to is None and (
        normalized_year_from is not None or normalized_year_to is not None
    ):
        year_from = normalized_year_from
        year_to = normalized_year_to
    elif normalized_year and year_from is None and year_to is None:
        if normalized.get("year_is_lower_bound"):
            year_from = normalized_year
        else:
            year_from = normalized_year
            year_to = normalized_year
    elif year_from is None and year_to is None:
        recent_window = _safe_int(os.getenv("RECENT_RESEARCH_WINDOW_YEARS")) or 5
        year_from, year_to = infer_relative_year_window(
            query,
            default_years=recent_window,
        )
    raw_category = normalized.get("category")
    categories = [str(raw_category).strip()] if str(raw_category or "").strip() else []
    requested_count = _safe_int(normalized.get("count")) or scope.max_papers
    sort_mode = str(normalized.get("sort_mode") or "relevance").strip().casefold()
    if sort_mode not in {"relevance", "relevance_then_recency", "recency"}:
        sort_mode = "relevance"
    raw_topic = _clean_optional(normalized.get("topic"))
    structured_topic = bool(
        {
            "llm_intent_planner_used",
            "approved_plan_structured_intent_reused",
        }
        & set(normalized.get("risk_flags") or [])
    )
    topic = (
        raw_topic
        if raw_topic and structured_topic
        else normalize_research_topic(raw_topic, max_terms=32) if raw_topic else None
    )
    return DiscoveryQuery(
        query_text=query,
        topic=topic,
        paper_title=_clean_optional(normalized.get("paper_title")),
        author=_clean_optional(normalized.get("author")),
        organization=_clean_optional(normalized.get("organization")),
        year_from=year_from,
        year_to=year_to,
        categories=categories,
        max_results=min(requested_count, scope.max_papers, scope.budget.max_papers),
        include_preprints=scope.include_preprints,
        providers=scope.source_names,
        languages=scope.languages,
        inclusion_criteria=scope.inclusion_criteria,
        exclusion_criteria=scope.exclusion_criteria,
        max_query_variants=scope.budget.max_query_variants,
        allow_llm_query_planning=scope.budget.max_llm_calls > 0,
        sort_mode=sort_mode,
    )


def infer_relative_year_window(
    query: str,
    *,
    current_year: int | None = None,
    default_years: int = 5,
) -> tuple[int | None, int | None]:
    """Resolve category-level rolling-date language into an auditable window.

    Explicit years remain the responsibility of the structured request/scope
    contract.  This helper only handles relative expressions whose meaning
    would otherwise be lost before provider filtering (for example, "近三年"
    or "recent advances").  It deliberately contains no field-specific terms.
    """

    text = unicodedata.normalize("NFKC", str(query or "")).casefold()
    if not text.strip():
        return None, None
    resolved_year = int(current_year or datetime.now(timezone.utc).year)
    default_window = max(1, min(int(default_years), 25))

    rolling_patterns = (
        r"(?:最近|近|过去|近来)\s*([0-9一二两三四五六七八九十]+)\s*(?:个)?年",
        r"\b(?:past|last|previous)\s+(\d{1,2})\s+years?\b",
    )
    for pattern in rolling_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        years = _relative_year_count(match.group(1))
        if years is not None:
            return resolved_year - years + 1, resolved_year

    recent_intent = bool(
        re.search(r"(?:最近|近期|近年|近年来|最新|当前(?:的)?研究|前沿(?:研究|进展)?)", text)
        or re.search(
            r"\b(?:recent|recently|latest|current research|current advances|state[- ]of[- ]the[- ]art)\b",
            text,
            flags=re.IGNORECASE,
        )
    )
    if recent_intent:
        return resolved_year - default_window + 1, resolved_year
    return None, None


def _relative_year_count(value: str) -> int | None:
    cleaned = str(value or "").strip()
    if cleaned.isdigit():
        number = int(cleaned)
        return max(1, min(number, 25))
    digits = {
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    if cleaned == "十":
        return 10
    if "十" in cleaned:
        left, _, right = cleaned.partition("十")
        tens = digits.get(left, 1) if left else 1
        ones = digits.get(right, 0) if right else 0
        number = tens * 10 + ones
        return max(1, min(number, 25))
    return digits.get(cleaned)


@lru_cache(maxsize=1)
def default_discovery_service() -> DiscoveryService:
    connectors = [CrossrefConnector(), ArxivConnector()]
    if api_credential("OPENALEX_API_KEY"):
        connectors.insert(0, OpenAlexConnector())
    semantic_scholar_default = bool(api_credential("SEMANTIC_SCHOLAR_API_KEY"))
    if semantic_scholar_default and _bool_env("SEMANTIC_SCHOLAR_SEARCH_ENABLED", semantic_scholar_default):
        connectors.insert(1, SemanticScholarConnector())
    return DiscoveryService(
        connectors,
        max_workers=min(len(connectors), 4),
        query_planner=_default_query_planner(),
        max_query_variants=_safe_int(os.getenv("DISCOVERY_MAX_QUERY_VARIANTS")) or 3,
        provider_candidate_limit=_safe_int(os.getenv("DISCOVERY_PROVIDER_CANDIDATE_LIMIT")) or 50,
        candidate_hybrid_ranker=_default_candidate_hybrid_ranker(),
        reranker=_default_paper_reranker(),
    )


def _default_candidate_hybrid_ranker() -> DenseCandidateHybridRanker | None:
    """Enable bounded dense candidate fusion only when embeddings are configured."""

    return DenseCandidateHybridRanker.from_environment()


def _default_paper_reranker() -> OpenAICompatiblePaperReranker | None:
    route = rerank_model_route()
    if not _bool_env("DISCOVERY_MANAGED_RERANK_ENABLED", False) or not route.enabled:
        return None
    if not route.configured:
        return None
    return OpenAICompatiblePaperReranker(
        api_key=route.api_key,
        base_url=route.base_url or "",
        model=route.model,
        provider=route.provider,
        timeout_seconds=route.timeout_seconds,
        max_candidates=route.max_candidates,
        summary_chars=route.summary_chars,
        max_chunks_per_doc=route.max_chunks_per_doc,
    )


def _default_query_planner() -> LlmScholarlyQueryPlanner | None:
    route = chat_model_route(
        "QUERY_PLANNER_MODEL",
        ustc_model_env="USTC_QUERY_PLANNER_MODEL",
        default_model="gpt-4.1-mini",
    )
    if not route.configured or not _bool_env("DISCOVERY_LLM_QUERY_PLANNING_ENABLED", True):
        return None
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=route.model,
            api_key=route.api_key,
            base_url=route.base_url,
            temperature=0,
            **chat_model_transport_kwargs(),
        )
        return LlmScholarlyQueryPlanner(llm, max_variants=_safe_int(os.getenv("DISCOVERY_MAX_QUERY_VARIANTS")) or 3)
    except Exception:
        return None


def execute_research_run(
    run_id: str,
    user_id: str,
    *,
    discovery_service: DiscoveryService | None = None,
    ingestion_service: EvidenceIngestionService | None = None,
    synthesis_service: SynthesisService | None = None,
    review_composer: Any | None = None,
) -> None:
    run = get_research_run_for_user(run_id, user_id)
    if not run:
        return
    project = get_research_project_for_user(run["project_id"], user_id)
    if not project:
        return
    worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid4().hex[:8]}"
    if not claim_research_run(run_id, user_id, worker_id):
        refreshed = get_research_run_for_user(run_id, user_id)
        if refreshed and refreshed.get("cancel_requested") and refreshed.get("status") == RunStatus.QUEUED.value:
            mark_research_run_cancelled(run_id)
        return
    heartbeat_stop = threading.Event()
    heartbeat_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(run_id, worker_id, heartbeat_stop),
        name=f"research-heartbeat-{run_id[:8]}",
        daemon=True,
    )
    heartbeat_thread.start()
    started = perf_counter()
    try:
        effective_scope_payload = dict(run.get("scope") or project.get("scope") or {})
        scope = ResearchScope.model_validate({
            key: value for key, value in effective_scope_payload.items() if key in ResearchScope.model_fields
        })
        _check_budget(started, scope, "planning")
        update_research_run(run_id, status=RunStatus.PLANNING.value, started=True)
        planning = _checkpointed_step(
            run_id,
            user_id,
            worker_id,
            step_id="plan",
            sequence_no=1,
            step_kind="plan",
            input_payload={"query": run["query"], "scope": effective_scope_payload},
            operation=lambda: _planning_output(run["query"], effective_scope_payload, run.get("research_plan") or []),
        )
        normalized = dict(planning["normalized_request"])
        discovery_query = DiscoveryQuery.model_validate(planning["discovery_query"])
        _check_budget(started, scope, "discovery")
        update_research_run(run_id, status=RunStatus.DISCOVERING.value, normalized_request=normalized)

        service = discovery_service or default_discovery_service()
        discovery_payload = _checkpointed_step(
            run_id,
            user_id,
            worker_id,
            step_id="discover",
            sequence_no=2,
            step_kind="discover",
            input_payload={"discovery_query": discovery_query.model_dump(mode="json"), "providers": _provider_names(service)},
            operation=lambda: _discover_with_availability_gate(service, discovery_query),
        )
        outcome = DiscoveryOutcome.model_validate(discovery_payload)
        citation_expansion = CitationExpansionOutcome()
        if scope.citation_expansion_depth > 0 and scope.budget.max_citation_candidates > 0:
            _check_budget(started, scope, "citation_expansion")
            citation_payload = _checkpointed_step(
                run_id,
                user_id,
                worker_id,
                step_id="expand_citations",
                sequence_no=3,
                step_kind="expand_citations",
                input_payload={
                    "seed_count": len(outcome.papers),
                    "depth": scope.citation_expansion_depth,
                    "max_candidates": scope.budget.max_citation_candidates,
                },
                operation=lambda: CitationExpansionService(service.connectors).expand(
                    outcome.papers,
                    discovery_query,
                    depth=scope.citation_expansion_depth,
                    max_candidates=scope.budget.max_citation_candidates,
                    ranking_queries=outcome.metrics.planned_queries,
                ).model_dump(mode="json"),
            )
            citation_expansion = CitationExpansionOutcome.model_validate(citation_payload)
            if citation_expansion.papers:
                combined = fuse_candidates([*outcome.papers, *citation_expansion.papers])
                ranking_service = service if callable(getattr(service, "rank_records", None)) else DiscoveryService([])
                combined_ranking = ranking_service.rank_records(
                    combined,
                    discovery_query,
                    ranking_queries=outcome.metrics.planned_queries,
                    limit=discovery_query.max_results,
                )
                outcome.papers = combined_ranking.papers
                outcome.metrics.candidates_after_fusion = len(combined)
                outcome.metrics.candidates_after_topic_filter = combined_ranking.candidates_after_topic_filter
                outcome.metrics.retrieval_route_counts["citation"] = (
                    outcome.metrics.retrieval_route_counts.get("citation", 0)
                    + sum(citation_expansion.provider_counts.values())
                )
                outcome.metrics.retrieval_route_unique_counts = count_retrieval_routes(combined)
                outcome.metrics.zero_lexical_candidates_retained = sum(
                    1
                    for paper in outcome.papers
                    if float(paper.raw_metadata.get("lexical_topic_score") or 0.0) <= 0.0
                    and has_nonlexical_retrieval_signal(paper)
                )
                outcome.metrics.nonlexical_candidates_for_rerank = combined_ranking.nonlexical_candidates_for_rerank
                if combined_ranking.rerank_attempted:
                    outcome.metrics.rerank_attempted = True
                    outcome.metrics.rerank_succeeded = combined_ranking.rerank_succeeded
                    outcome.metrics.rerank_seconds += combined_ranking.rerank_seconds
                    outcome.metrics.rerank_error = combined_ranking.rerank_error
                    outcome.metrics.rerank_window_size = combined_ranking.rerank_window_size
                    outcome.metrics.rerank_route_counts = combined_ranking.rerank_route_counts
        _check_budget(started, scope, "materialize")
        update_research_run(run_id, status=RunStatus.EXTRACTING.value)

        assets = _checkpointed_step(
            run_id,
            user_id,
            worker_id,
            step_id="persist_discovery",
            sequence_no=4,
            step_kind="materialize",
            input_payload={"paper_count": len(outcome.papers)},
            operation=lambda: _persist_discovery_assets(run["project_id"], run_id, outcome),
        )
        ingestion = {
            "document_count": 0,
            "full_text_evidence_count": 0,
            "skipped": {},
            "errors": {},
            "budget_skipped_papers": 0,
        }
        if scope.require_full_text:
            _check_budget(started, scope, "ingestion")
            update_research_run(run_id, status=RunStatus.INGESTING.value)
            resolved_ingestion = ingestion_service or EvidenceIngestionService(
                fetcher=DocumentFetcher(policy=AcquisitionPolicy(max_bytes=scope.budget.max_document_bytes))
            )
            ingestion = _checkpointed_step(
                run_id,
                user_id,
                worker_id,
                step_id="ingest_full_text",
                sequence_no=5,
                step_kind="ingest",
                input_payload={
                    "paper_count": len(outcome.papers),
                    "require_full_text": True,
                    "max_documents": scope.budget.max_documents,
                    "max_document_bytes": scope.budget.max_document_bytes,
                },
                operation=lambda: _ingest_full_text(
                    run["project_id"],
                    run_id,
                    outcome.papers,
                    resolved_ingestion,
                    max_documents=scope.budget.max_documents,
                    budget_check=lambda: _check_budget(started, scope, "ingestion"),
                ),
            )
        evidence_models = _load_run_evidence(run_id, user_id)
        _check_budget(started, scope, "synthesis")
        update_research_run(run_id, status=RunStatus.SYNTHESIZING.value)
        resolved_synthesis = synthesis_service or SynthesisService(
            generator=ExtractiveClaimGenerator() if scope.budget.max_llm_calls < 2 else None,
            entailment_verifier=(
                default_claim_entailment_verifier()
                if scope.budget.max_llm_calls >= 3
                else None
            ),
        )
        synthesis_payload = _checkpointed_step(
            run_id,
            user_id,
            worker_id,
            step_id="synthesize_claims",
            sequence_no=6,
            step_kind="synthesize",
            input_payload={"paper_count": len(outcome.papers), "evidence_count": len(evidence_models)},
            operation=lambda: _synthesize_and_persist(
                run["project_id"],
                run_id,
                run["query"],
                outcome.papers,
                evidence_models,
                resolved_synthesis,
            ),
        )
        synthesis = SynthesisOutcome.model_validate(synthesis_payload)
        model_calls_before_composition = (
            int(outcome.metrics.model_calls)
            + int(synthesis.metrics.get("model_calls", 0))
        )
        resolved_review_composer = (
            review_composer
            if review_composer is not None
            else (
                default_review_composer()
                if model_calls_before_composition < scope.budget.max_llm_calls
                else None
            )
        )
        composition_payload = _checkpointed_step(
            run_id,
            user_id,
            worker_id,
            step_id="compose_review",
            sequence_no=7,
            step_kind="synthesize",
            input_payload={
                "claims_supported": synthesis.metrics.get("claims_supported", 0),
                "claims_partially_supported": synthesis.metrics.get("claims_partially_supported", 0),
                "review_type": scope.review_type.value,
                "year_from": planning["discovery_query"].get("year_from"),
                "year_to": planning["discovery_query"].get("year_to"),
            },
            operation=lambda: compose_verified_review(
                project["title"],
                run["query"],
                outcome.papers,
                evidence_models,
                synthesis,
                composer=resolved_review_composer,
                review_type=scope.review_type.value,
                year_from=planning["discovery_query"].get("year_from"),
                year_to=planning["discovery_query"].get("year_to"),
            ).model_dump(mode="json"),
        )
        composition = ReviewCompositionOutcome.model_validate(composition_payload)
        model_usage = _aggregate_model_usage(outcome, synthesis, composition)
        _check_budget(started, scope, "verification")
        update_research_run(run_id, status=RunStatus.VERIFYING.value)
        report = _checkpointed_step(
            run_id,
            user_id,
            worker_id,
            step_id="verified_report",
            sequence_no=8,
            step_kind="verify",
            input_payload={
                "paper_count": assets["paper_count"],
                "abstract_evidence_count": assets["evidence_count"],
                "full_text_evidence_count": ingestion["full_text_evidence_count"],
                "claims_total": synthesis.metrics.get("claims_total", 0),
            },
            operation=lambda: upsert_research_report(
                run["project_id"],
                run_id,
                "verified_review",
                composition.content,
                {
                    "paper_count": assets["paper_count"],
                    "candidate_paper_count": assets["paper_count"],
                    "evidence_count": assets["evidence_count"],
                    "abstract_evidence_count": assets["evidence_count"],
                    "full_text_evidence_count": ingestion["full_text_evidence_count"],
                    "available_evidence_count": assets["evidence_count"] + ingestion["full_text_evidence_count"],
                    "ingestion_errors": ingestion["errors"],
                    "provider_errors": outcome.metrics.provider_errors,
                    "provider_skipped_invalid_items": outcome.metrics.provider_skipped_invalid_items,
                    "candidate_hybrid": {
                        "attempted": outcome.metrics.candidate_hybrid_attempted,
                        "succeeded": outcome.metrics.candidate_hybrid_succeeded,
                        "seconds": outcome.metrics.candidate_hybrid_seconds,
                        "error": outcome.metrics.candidate_hybrid_error,
                        "window_size": outcome.metrics.candidate_hybrid_window_size,
                        "output_size": outcome.metrics.candidate_hybrid_output_size,
                        "embedding_requests": outcome.metrics.candidate_hybrid_embedding_requests,
                        "input_tokens": outcome.metrics.candidate_hybrid_input_tokens,
                        "model": outcome.metrics.candidate_hybrid_model,
                    },
                    "rerank": {
                        "attempted": outcome.metrics.rerank_attempted,
                        "succeeded": outcome.metrics.rerank_succeeded,
                        "seconds": outcome.metrics.rerank_seconds,
                        "error": outcome.metrics.rerank_error,
                    },
                    "citation_expansion": {
                        "paper_count": len(citation_expansion.papers),
                        "rounds": citation_expansion.rounds_completed,
                        "provider_counts": citation_expansion.provider_counts,
                        "provider_errors": citation_expansion.provider_errors,
                        "provider_skipped_invalid_items": citation_expansion.provider_skipped_invalid_items,
                    },
                    "verification": synthesis.metrics,
                    "composition": composition.metrics,
                    "model_usage": model_usage,
                    "warnings": list(dict.fromkeys([*synthesis.warnings, *composition.warnings])),
                },
                status=str(composition.metrics.get("quality_status") or "limited"),
            ),
        )
        elapsed = round(perf_counter() - started, 3)
        metrics = {
            "total_seconds": elapsed,
            "connector_seconds": outcome.metrics.provider_seconds,
            "paper_count": assets["paper_count"],
            "candidate_paper_count": assets["paper_count"],
            "evidence_count": assets["evidence_count"],
            "abstract_evidence_count": assets["evidence_count"],
            "full_text_evidence_count": ingestion["full_text_evidence_count"],
            "available_evidence_count": assets["evidence_count"] + ingestion["full_text_evidence_count"],
            "document_count": ingestion["document_count"],
            "budget_skipped_papers": ingestion["budget_skipped_papers"],
            "report_id": report["report_id"],
            "provider_errors": outcome.metrics.provider_errors,
            "provider_skipped_invalid_items": outcome.metrics.provider_skipped_invalid_items,
            "candidate_hybrid": {
                "attempted": outcome.metrics.candidate_hybrid_attempted,
                "succeeded": outcome.metrics.candidate_hybrid_succeeded,
                "seconds": outcome.metrics.candidate_hybrid_seconds,
                "error": outcome.metrics.candidate_hybrid_error,
                "window_size": outcome.metrics.candidate_hybrid_window_size,
                "output_size": outcome.metrics.candidate_hybrid_output_size,
                "embedding_requests": outcome.metrics.candidate_hybrid_embedding_requests,
                "input_tokens": outcome.metrics.candidate_hybrid_input_tokens,
                "model": outcome.metrics.candidate_hybrid_model,
            },
            "rerank": {
                "attempted": outcome.metrics.rerank_attempted,
                "succeeded": outcome.metrics.rerank_succeeded,
                "seconds": outcome.metrics.rerank_seconds,
                "error": outcome.metrics.rerank_error,
            },
            "citation_expansion": {
                "papers": len(citation_expansion.papers),
                "rounds": citation_expansion.rounds_completed,
                "provider_counts": citation_expansion.provider_counts,
                "provider_errors": citation_expansion.provider_errors,
                "provider_skipped_invalid_items": citation_expansion.provider_skipped_invalid_items,
            },
            "budget": scope.budget.model_dump(mode="json"),
            "budget_exhausted": False,
            "query_planning_seconds": outcome.metrics.query_planning_seconds,
            **synthesis.metrics,
            "review_quality_status": composition.metrics.get("quality_status"),
            "review_claim_coverage_rate": composition.metrics.get("claim_coverage_rate", 0.0),
            "review_citation_integrity_rate": composition.metrics.get("citation_integrity_rate", 0.0),
            "review_thematic_section_count": composition.metrics.get("thematic_section_count", 0),
            "review_reference_count": composition.metrics.get("reference_count", 0),
            "review_fully_supported_claims": composition.metrics.get("fully_supported_claims", 0),
            "review_partially_supported_claims": composition.metrics.get("partially_supported_claims", 0),
            "review_evidence_source_count": composition.metrics.get("evidence_source_count", 0),
            "review_cited_source_count": composition.metrics.get("cited_source_count", 0),
            "review_evidence_source_coverage_rate": composition.metrics.get("evidence_source_coverage_rate", 0.0),
            "review_source_diversity_sufficient": composition.metrics.get("source_diversity_sufficient", False),
            **model_usage,
        }
        update_research_run(run_id, status=RunStatus.COMPLETED.value, metrics=metrics, completed=True)
        append_run_event(run_id, RunStatus.COMPLETED.value, metrics)
        observe_run(RunStatus.COMPLETED.value, elapsed, assets["paper_count"])
    except ResearchRunCancelled:
        mark_research_run_cancelled(run_id, worker_id)
        observe_run(RunStatus.CANCELLED.value, perf_counter() - started)
    except Exception as exc:
        elapsed = round(perf_counter() - started, 3)
        disclosed = public_error(exc, operation="research run")
        LOGGER.error("research run failed run_id=%s error_type=%s", run_id, type(exc).__name__)
        metrics = {
            "total_seconds": elapsed,
            "budget_exhausted": isinstance(exc, ResearchBudgetExceeded),
        }
        update_research_run(
            run_id,
            status=RunStatus.FAILED.value,
            metrics=metrics,
            error_message=f"{disclosed.category}: {disclosed.detail}",
            completed=True,
        )
        append_run_event(
            run_id,
            RunStatus.FAILED.value,
            {
                "error_type": disclosed.category,
                "detail": disclosed.detail,
                "retryable": disclosed.retryable,
                **metrics,
            },
        )
        observe_run(RunStatus.FAILED.value, elapsed)
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=2.0)


def recompose_completed_review(run_id: str, user_id: str) -> dict[str, Any]:
    """Refresh presentation from persisted verified artifacts without rerunning research or a model."""

    run = get_research_run_for_user(run_id, user_id)
    if not run or str(run.get("status")) != RunStatus.COMPLETED.value:
        raise ValueError("a completed user-owned research run is required")
    project = get_research_project_for_user(str(run["project_id"]), user_id)
    synthesis_step = get_research_run_step(run_id, "synthesize_claims")
    composition_step = get_research_run_step(run_id, "compose_review")
    existing_report = get_research_report_for_run(run_id, user_id)
    if not project or not synthesis_step or not composition_step or not existing_report:
        raise ValueError("the completed run is missing persisted review artifacts")

    synthesis = SynthesisOutcome.model_validate(synthesis_step.get("output_payload") or {})
    previous_composition = ReviewCompositionOutcome.model_validate(
        composition_step.get("output_payload") or {}
    )
    scope = ResearchScope.model_validate(run.get("scope") or {})
    papers = [_persisted_paper_model(row) for row in list_run_papers(run_id, user_id)]
    evidence = _load_run_evidence(run_id, user_id)
    composition_input = dict(composition_step.get("input_payload") or {})
    composition = compose_verified_review(
        str(project.get("title") or previous_composition.outline.report_title),
        str(run.get("query") or ""),
        papers,
        evidence,
        synthesis,
        composer=_PersistedOutlineComposer(previous_composition.outline),
        review_type=scope.review_type.value,
        year_from=composition_input.get("year_from"),
        year_to=composition_input.get("year_to"),
    )

    metadata = dict(existing_report.get("metadata") or {})
    metadata["composition"] = composition.metrics
    metadata["warnings"] = list(
        dict.fromkeys([*synthesis.warnings, *composition.warnings])
    )
    report = upsert_research_report(
        str(run["project_id"]),
        run_id,
        "verified_review",
        composition.content,
        metadata,
        status=str(composition.metrics.get("quality_status") or "limited"),
    )
    complete_research_run_step(run_id, "compose_review", composition.model_dump(mode="json"))
    complete_research_run_step(run_id, "verified_report", report)

    metrics = dict(run.get("metrics") or {})
    metrics.update(
        {
            "report_id": report.get("report_id"),
            "review_quality_status": composition.metrics.get("quality_status"),
            "review_claim_coverage_rate": composition.metrics.get("claim_coverage_rate", 0.0),
            "review_citation_integrity_rate": composition.metrics.get("citation_integrity_rate", 0.0),
            "review_thematic_section_count": composition.metrics.get("thematic_section_count", 0),
            "review_reference_count": composition.metrics.get("reference_count", 0),
            "review_fully_supported_claims": composition.metrics.get("fully_supported_claims", 0),
            "review_partially_supported_claims": composition.metrics.get("partially_supported_claims", 0),
            "review_evidence_source_count": composition.metrics.get("evidence_source_count", 0),
            "review_cited_source_count": composition.metrics.get("cited_source_count", 0),
            "review_evidence_source_coverage_rate": composition.metrics.get("evidence_source_coverage_rate", 0.0),
            "review_source_diversity_sufficient": composition.metrics.get("source_diversity_sufficient", False),
        }
    )
    update_research_run(run_id, status=RunStatus.COMPLETED.value, metrics=metrics)
    return {"report": report, "composition": composition.model_dump(mode="json")}


class ResearchRunCancelled(RuntimeError):
    pass


class ResearchBudgetExceeded(RuntimeError):
    pass


class ScholarlyDiscoveryUnavailable(RuntimeError):
    pass


def _check_budget(started: float, scope: ResearchScope, stage: str) -> None:
    elapsed = perf_counter() - started
    if elapsed > scope.budget.max_wall_seconds:
        raise ResearchBudgetExceeded(
            f"max_wall_seconds exceeded before {stage}: elapsed={elapsed:.3f} limit={scope.budget.max_wall_seconds}"
        )


def _discover_with_availability_gate(
    service: DiscoveryService,
    query: DiscoveryQuery,
) -> dict[str, Any]:
    outcome = service.discover(query)
    if not outcome.papers and outcome.metrics.provider_errors:
        raise ScholarlyDiscoveryUnavailable(
            f"scholarly discovery returned no candidates after {len(outcome.metrics.provider_errors)} provider errors"
        )
    return outcome.model_dump(mode="json")


def _heartbeat_loop(run_id: str, worker_id: str, stop_event: threading.Event) -> None:
    try:
        interval = max(float(os.getenv("RESEARCH_WORKER_HEARTBEAT_SECONDS", "30")), 1.0)
    except ValueError:
        interval = 30.0
    while not stop_event.wait(interval):
        if not heartbeat_research_run(run_id, worker_id):
            return


def _checkpointed_step(
    run_id: str,
    user_id: str,
    worker_id: str,
    *,
    step_id: str,
    sequence_no: int,
    step_kind: str,
    input_payload: dict[str, Any],
    operation: Any,
    max_attempts: int = 3,
) -> dict[str, Any]:
    while True:
        if run_cancel_requested(run_id, user_id):
            raise ResearchRunCancelled()
        heartbeat_research_run(run_id, worker_id, step_id)
        step = start_research_run_step(
            run_id,
            step_id,
            sequence_no,
            step_kind,
            input_payload,
            max_attempts=max_attempts,
        )
        if step.get("status") == "completed":
            return dict(step.get("output_payload") or {})
        attempt = int(step.get("attempt") or 1)
        append_run_event(run_id, "step_started", {"step_id": step_id, "step_kind": step_kind, "attempt": attempt})
        try:
            output = operation()
            payload = output if isinstance(output, dict) else {"result": output}
            complete_research_run_step(run_id, step_id, payload)
            append_run_event(run_id, "step_completed", {"step_id": step_id, "attempt": attempt})
            return payload
        except (ResearchRunCancelled, ResearchBudgetExceeded):
            raise
        except Exception as exc:
            disclosed = public_error(exc, operation=f"{step_kind} step")
            LOGGER.warning(
                "research step failed run_id=%s step_id=%s attempt=%s error_type=%s",
                run_id,
                step_id,
                attempt,
                type(exc).__name__,
            )
            fail_research_run_step(run_id, step_id, f"{disclosed.category}: {disclosed.detail}")
            append_run_event(
                run_id,
                "step_failed",
                {
                    "step_id": step_id,
                    "attempt": attempt,
                    "error_type": disclosed.category,
                    "detail": disclosed.detail,
                    "retryable": disclosed.retryable,
                },
            )
            if attempt >= max_attempts:
                raise


def _planning_output(query: str, scope: dict[str, Any], approved_plan: list[dict[str, Any]]) -> dict[str, Any]:
    approved_inputs = _plan_discovery_overrides(approved_plan)
    if approved_plan and any(
        approved_inputs.get(field)
        for field in ("topic", "paper_title", "author", "organization", "category")
    ):
        normalized = build_structured_request(
            query,
            {
                "intent": "search_papers",
                "question": query,
                **approved_inputs,
                "_planner_consulted": True,
            },
        )
        normalized["count"] = _safe_int(approved_inputs.get("count"))
        normalized["risk_flags"] = list(
            dict.fromkeys(
                [
                    *normalized.get("risk_flags", []),
                    "approved_plan_structured_intent_reused",
                ]
            )
        )
        trace = list(normalized.get("normalization_trace") or [])
        trace.append(
            {
                "stage": "intent_planner",
                "decision": "approved_plan_payload_reused",
            }
        )
        normalized["normalization_trace"] = trace
        generated_plan = approved_plan
    else:
        normalized, generated_plan = build_project_plan(query)
    plan = approved_plan or generated_plan
    validate_project_execution_plan(plan)
    normalized.update(_plan_discovery_overrides(plan))
    if normalized.get("intent") != "search_papers":
        raise ValueError("The research run requires a scholarly discovery question.")
    discovery_query = build_discovery_query(query, normalized, scope)
    return {
        "normalized_request": normalized,
        "research_plan": plan,
        "discovery_query": discovery_query.model_dump(mode="json"),
    }


def validate_project_execution_plan(plan: list[dict[str, Any]]) -> None:
    if not isinstance(plan, list) or not plan:
        raise ValueError("research_plan must contain at least one step")
    typed_steps: list[ResearchStep] = []
    for index, step in enumerate(plan):
        if not isinstance(step, dict):
            raise ValueError(f"research_plan step {index} must be an object")
        args = step.get("args", step.get("inputs", {}))
        if not isinstance(args, dict):
            raise ValueError(f"research_plan step {index} args must be an object")
        if step.get("step_id") and step.get("kind"):
            typed_steps.append(ResearchStep.model_validate(step))
    if typed_steps:
        if len(typed_steps) != len(plan):
            raise ValueError("research_plan cannot mix typed and legacy steps")
        ResearchPlan(question="validated research plan", steps=typed_steps)
        kinds = {step.kind for step in typed_steps}
        missing = {"discover", "synthesize", "verify"} - kinds
        if missing:
            raise ValueError(f"research_plan is missing required step kinds: {sorted(missing)}")


def _plan_discovery_overrides(plan: list[dict[str, Any]]) -> dict[str, Any]:
    allowed = {
        "topic",
        "paper_title",
        "author",
        "organization",
        "year",
        "year_from",
        "year_to",
        "year_is_lower_bound",
        "category",
        "citation_count",
        "count",
    }
    for step in plan:
        kind = str(step.get("kind") or step.get("tool") or step.get("tool_name") or "").strip().lower()
        if kind in {"discover", "arxiv_research_tool", "scholarly_discovery"}:
            args = step.get("args", step.get("inputs", {}))
            return {key: value for key, value in args.items() if key in allowed and value is not None}
    return {}


def _persist_discovery_assets(project_id: str, run_id: str, outcome: DiscoveryOutcome) -> dict[str, Any]:
    paper_rows = [_paper_row(paper) for paper in outcome.papers]
    evidence_rows = _abstract_evidence_rows(outcome.papers)
    replace_run_papers_and_evidence(project_id, run_id, paper_rows, evidence_rows)
    return {
        "paper_count": len(paper_rows),
        "evidence_count": len(evidence_rows),
        "provider_counts": outcome.metrics.provider_counts,
        "provider_errors": outcome.metrics.provider_errors,
        "provider_skipped_invalid_items": outcome.metrics.provider_skipped_invalid_items,
        "rerank": {
            "attempted": outcome.metrics.rerank_attempted,
            "succeeded": outcome.metrics.rerank_succeeded,
            "seconds": outcome.metrics.rerank_seconds,
            "error": outcome.metrics.rerank_error,
        },
    }


def _ingest_full_text(
    project_id: str,
    run_id: str,
    papers: list[PaperRecord],
    service: EvidenceIngestionService,
    *,
    max_documents: int,
    budget_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    unavailable: dict[str, str] = {}
    acquirable: list[PaperRecord] = []
    for paper in papers:
        if not paper.pdf_url:
            unavailable[paper.paper_id] = "no_pdf_url"
            continue
        if paper.is_open_access is not True:
            unavailable[paper.paper_id] = "open_access_not_verified"
            continue
        acquirable.append(paper)

    document_limit = max(int(max_documents), 0)
    bounded_ingest = getattr(service, "ingest_bounded", None)
    if callable(bounded_ingest):
        batch = bounded_ingest(
            acquirable,
            max_documents=document_limit,
            max_workers=_document_ingest_worker_count(),
            budget_check=budget_check,
        )
        outcome = batch.outcome
        unattempted_ids = set(batch.unattempted_paper_ids)
        budget_excluded = [paper for paper in acquirable if paper.paper_id in unattempted_ids]
    else:
        accumulated_documents: list[SourceDocument] = []
        accumulated_evidence: list[EvidenceSpan] = []
        ingestion_skipped: dict[str, str] = {}
        ingestion_errors: dict[str, str] = {}
        budget_excluded: list[PaperRecord] = []

        for index, paper in enumerate(acquirable):
            if len(accumulated_documents) >= document_limit:
                budget_excluded = acquirable[index:]
                break
            if budget_check is not None:
                budget_check()
            try:
                single = service.ingest([paper])
            except (ResearchRunCancelled, ResearchBudgetExceeded):
                raise
            except Exception as exc:
                disclosed = public_error(exc, operation="full-text ingestion")
                ingestion_errors[paper.paper_id] = f"{disclosed.category}: {disclosed.detail}"
                continue
            if budget_check is not None:
                budget_check()

            ingestion_skipped.update(single.skipped)
            ingestion_errors.update(single.errors)
            remaining = document_limit - len(accumulated_documents)
            accepted_documents = list(single.documents[:remaining])
            accepted_document_ids = {document.document_id for document in accepted_documents}
            accepted_evidence = [
                span
                for span in single.evidence
                if span.document_id in accepted_document_ids
            ]
            if not accepted_documents:
                if paper.paper_id not in ingestion_skipped and paper.paper_id not in ingestion_errors:
                    ingestion_skipped[paper.paper_id] = "not_acquired"
                continue
            accumulated_documents.extend(accepted_documents)
            accumulated_evidence.extend(accepted_evidence)

        outcome = IngestionOutcome(
            documents=accumulated_documents,
            evidence=accumulated_evidence,
            skipped=ingestion_skipped,
            errors=ingestion_errors,
        )

    budget_skipped = {
        paper.paper_id: "document_budget_exceeded"
        for paper in budget_excluded
    }
    documents = [document.model_dump(mode="json") for document in outcome.documents]
    document_kinds = {document.document_id: document.kind.value for document in outcome.documents}
    evidence = [
        {**span.model_dump(mode="json"), "document_kind": document_kinds.get(span.document_id, "unknown")}
        for span in outcome.evidence
    ]
    if documents or evidence:
        upsert_source_documents_and_evidence(project_id, run_id, documents, evidence)
    return {
        "document_count": len(documents),
        "full_text_evidence_count": len(evidence),
        "skipped": {**unavailable, **budget_skipped, **outcome.skipped},
        "errors": outcome.errors,
        "budget_skipped_papers": len(budget_excluded),
    }


def _load_run_evidence(run_id: str, user_id: str) -> list[EvidenceSpan]:
    spans: list[EvidenceSpan] = []
    for row in list_run_evidence(run_id, user_id):
        spans.append(
            EvidenceSpan(
                evidence_id=row["evidence_id"],
                paper_id=row["paper_id"],
                document_id=row.get("document_id") or f"legacy:{row['evidence_id']}",
                text=row["text"],
                page_number=row.get("page_number"),
                section_name=row.get("section_name"),
                char_start=row.get("char_start"),
                char_end=row.get("char_end"),
                source_url=row.get("source_url"),
                extraction_method=row.get("extraction_method") or "unknown",
                confidence=float(row.get("confidence") or 0.5),
                is_full_text=bool(row.get("is_full_text")),
                provenance=row.get("provenance") or {},
            )
        )
    return spans


def _synthesize_and_persist(
    project_id: str,
    run_id: str,
    question: str,
    papers: list[PaperRecord],
    evidence: list[EvidenceSpan],
    service: SynthesisService,
) -> dict[str, Any]:
    outcome = _scope_synthesis_artifact_ids(service.synthesize(question, papers, evidence), run_id)
    replace_synthesis_artifacts(
        project_id,
        run_id,
        [row.model_dump(mode="json") for row in outcome.matrix],
        [claim.model_dump(mode="json") for claim in outcome.claims],
    )
    return outcome.model_dump(mode="json")


def _scope_synthesis_artifact_ids(outcome: SynthesisOutcome, run_id: str) -> SynthesisOutcome:
    """Keep retries deterministic while preventing primary-key collisions across runs."""

    def scoped(prefix: str, identifier: str) -> str:
        digest = hashlib.sha256(f"{run_id}|{identifier}".encode()).hexdigest()
        return f"{prefix}_{digest[:24]}"

    matrix = [row.model_copy(update={"row_id": scoped("matrix", row.row_id)}) for row in outcome.matrix]
    claims = []
    for claim in outcome.claims:
        citations = [
            citation.model_copy(update={"citation_id": scoped("cite", citation.citation_id)})
            for citation in claim.citations
        ]
        claims.append(
            claim.model_copy(
                update={
                    "claim_id": scoped("claim", claim.claim_id),
                    "citations": citations,
                }
            )
        )
    return outcome.model_copy(update={"matrix": matrix, "claims": claims})


def _persisted_paper_model(row: dict[str, Any]) -> PaperRecord:
    metadata = dict(row.get("metadata") or {})
    providers = [
        value.strip()
        for value in str(row.get("source_name") or "").split(",")
        if value.strip()
    ]
    identifiers = dict(metadata.get("identifiers") or {})
    provider = providers[0] if providers else "persisted"
    provider_id = str(identifiers.get(provider) or row.get("paper_id") or "persisted")
    return PaperRecord(
        provider=provider,
        provider_id=provider_id,
        paper_id=str(row["paper_id"]),
        canonical_key=str(row["canonical_key"]),
        title=str(row["title"]),
        abstract=str(row.get("abstract") or ""),
        year=row.get("year"),
        authors=list(row.get("authors") or []),
        venue=metadata.get("venue"),
        identifiers=identifiers,
        source_url=row.get("source_url"),
        pdf_url=row.get("pdf_url"),
        citation_count=metadata.get("citation_count"),
        categories=list(metadata.get("categories") or []),
        is_open_access=metadata.get("is_open_access"),
        source_rank=metadata.get("source_rank"),
        retrieval_score=float(metadata.get("retrieval_score") or 0.0),
        source_query=metadata.get("source_query"),
        raw_metadata={
            "source_queries": list(metadata.get("source_queries") or []),
            "retrieval_routes": list(metadata.get("retrieval_routes") or []),
            "rank_observations": list(metadata.get("rank_observations") or []),
        },
        merged_providers=providers or [provider],
        relevance_score=float(row.get("relevance_score") or 0.0),
        inclusion_status=str(row.get("inclusion_status") or "candidate"),
        inclusion_reason=metadata.get("inclusion_reason"),
    )


def _paper_row(paper: PaperRecord) -> dict[str, Any]:
    return {
        "paper_id": paper.paper_id,
        "canonical_key": paper.canonical_key,
        "title": paper.title,
        "year": paper.year,
        "authors": [author.model_dump(mode="json") for author in paper.authors],
        "abstract": paper.abstract,
        "source_name": ",".join(paper.merged_providers) or paper.provider,
        "source_url": paper.source_url,
        "pdf_url": paper.pdf_url,
        "relevance_score": paper.relevance_score,
        "inclusion_status": paper.inclusion_status,
        "metadata": {
            "identifiers": paper.identifiers,
            "venue": paper.venue,
            "categories": paper.categories,
            "citation_count": paper.citation_count,
            "is_open_access": paper.is_open_access,
            "merged_providers": paper.merged_providers,
            "inclusion_reason": paper.inclusion_reason,
            "source_rank": paper.source_rank,
            "retrieval_score": paper.retrieval_score,
            "source_query": paper.source_query,
            "source_queries": list(paper.raw_metadata.get("source_queries") or []),
            "retrieval_routes": list(paper.raw_metadata.get("retrieval_routes") or []),
            "rank_observations": list(paper.raw_metadata.get("rank_observations") or []),
        },
    }


def _abstract_evidence_rows(papers: list[PaperRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for paper in papers:
        if not paper.abstract:
            continue
        rows.append(
            {
                "evidence_id": uuid4().hex,
                "paper_id": paper.paper_id,
                "document_id": f"abstract:{paper.paper_id}",
                "text": paper.abstract,
                "document_kind": "abstract",
                "page_number": None,
                "section_name": "Abstract",
                "char_start": 0,
                "char_end": len(paper.abstract),
                "source_url": paper.source_url,
                "extraction_method": "provider_abstract",
                "is_full_text": False,
                "confidence": 0.55,
                "provenance": {
                    "evidence_scope": "abstract_only",
                    "providers": paper.merged_providers,
                    "canonical_key": paper.canonical_key,
                },
            }
        )
    return rows


def _provider_names(service: DiscoveryService | None) -> list[str]:
    resolved = service or default_discovery_service()
    return [connector.name for connector in resolved.connectors]


def _safe_int(value: Any) -> int | None:
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _document_ingest_worker_count() -> int:
    configured = _safe_int(os.getenv("DOCUMENT_INGEST_WORKERS")) or 3
    return max(1, min(configured, 8))


def _clean_optional(value: Any) -> str | None:
    cleaned = str(value or "").strip()
    return cleaned or None


def _usable_api_credential(name: str) -> bool:
    """Compatibility wrapper around the central credential policy."""

    return bool(api_credential(name))


def _explicit_requested_count(value: str) -> int | None:
    text = str(value or "")
    patterns = [
        r"(?i)\b(?:top\s*)?(\d{1,3})\s*(?:papers?|studies|articles|publications)\b",
        r"(?i)\b(?:find|show|give|return|list)\s+(\d{1,3})\b",
        r"(?:找|推荐|列出|给我)?\s*(\d{1,3})\s*(?:篇|个)\s*(?:论文|文献|研究)?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return max(1, min(int(match.group(1)), 200))
    return None


def _bool_env(name: str, default: bool) -> bool:
    value = str(os.getenv(name, str(default))).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _aggregate_model_usage(
    outcome: DiscoveryOutcome,
    synthesis: SynthesisOutcome,
    composition: ReviewCompositionOutcome | None = None,
) -> dict[str, Any]:
    composition_metrics = composition.metrics if composition is not None else {}
    attempted = (
        int(outcome.metrics.query_planner_attempted)
        + int(synthesis.metrics.get("model_calls_attempted", 0))
        + int(composition_metrics.get("model_calls_attempted", 0))
    )
    calls = (
        int(outcome.metrics.model_calls)
        + int(synthesis.metrics.get("model_calls", 0))
        + int(composition_metrics.get("model_calls", 0))
    )
    input_tokens = (
        int(outcome.metrics.model_input_tokens)
        + int(synthesis.metrics.get("model_input_tokens", 0))
        + int(composition_metrics.get("model_input_tokens", 0))
    )
    output_tokens = (
        int(outcome.metrics.model_output_tokens)
        + int(synthesis.metrics.get("model_output_tokens", 0))
        + int(composition_metrics.get("model_output_tokens", 0))
    )
    input_price = _optional_float_env("MODEL_INPUT_COST_PER_MILLION")
    output_price = _optional_float_env("MODEL_OUTPUT_COST_PER_MILLION")
    if calls == 0:
        estimated_cost: float | None = 0.0
        cost_status = "no_successful_model_calls"
    elif input_price is None or output_price is None:
        estimated_cost = None
        cost_status = "pricing_not_configured"
    else:
        estimated_cost = round((input_tokens * input_price + output_tokens * output_price) / 1_000_000, 8)
        cost_status = "estimated_from_reported_tokens"
    return {
        "model_calls_attempted": attempted,
        "model_calls": calls,
        "model_input_tokens": input_tokens,
        "model_output_tokens": output_tokens,
        "estimated_cost_usd": estimated_cost,
        "cost_tracking_status": cost_status,
    }


def _optional_float_env(name: str) -> float | None:
    raw = str(os.getenv(name, "")).strip()
    if not raw:
        return None
    try:
        return max(float(raw), 0.0)
    except ValueError:
        return None
