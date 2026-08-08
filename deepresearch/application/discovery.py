"""Provider-neutral paper discovery, fusion, screening, and ranking."""

from __future__ import annotations

import math
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from difflib import SequenceMatcher
from time import monotonic, perf_counter
from typing import Any, Iterable, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from deepresearch.domain import DiscoveryQuery, PaperCandidate, PaperRecord, ProviderSearchResult, canonical_paper_key
from deepresearch.domain.scholarly import normalize_person_name, normalize_title
from deepresearch.error_policy import redact_diagnostic
from deepresearch.infrastructure.candidate_hybrid import CandidateHybridRanker
from deepresearch.infrastructure.scholarly import ScholarlyConnector
from deepresearch.model_runtime import (
    model_error_disables_component,
    safe_model_error_label,
    safe_model_error_observation,
    structured_output_method,
)
from deepresearch.observability import observe_connector, observe_rerank
from deepresearch.application.model_usage import extract_model_usage


_RRF_RANK_CONSTANT = 60
_NONLEXICAL_RETRIEVAL_ROUTES = frozenset({"semantic", "citation", "identifier"})


class DiscoveryMetrics(BaseModel):
    total_seconds: float = Field(default=0.0, ge=0.0)
    provider_seconds: dict[str, float] = Field(default_factory=dict)
    provider_counts: dict[str, int] = Field(default_factory=dict)
    provider_errors: dict[str, str] = Field(default_factory=dict)
    provider_skipped_invalid_items: dict[str, int] = Field(default_factory=dict)
    candidates_before_fusion: int = Field(default=0, ge=0)
    candidates_after_fusion: int = Field(default=0, ge=0)
    candidates_after_screening: int = Field(default=0, ge=0)
    candidates_after_topic_filter: int = Field(default=0, ge=0)
    zero_lexical_candidates_retained: int = Field(default=0, ge=0)
    retrieval_route_counts: dict[str, int] = Field(default_factory=dict)
    retrieval_route_unique_counts: dict[str, int] = Field(default_factory=dict)
    retrieval_route_errors: dict[str, str] = Field(default_factory=dict)
    nonlexical_candidates_for_rerank: int = Field(default=0, ge=0)
    provider_candidate_limit: int = Field(default=0, ge=0)
    planned_query: str = ""
    planned_queries: list[str] = Field(default_factory=list)
    query_planning_seconds: float = Field(default=0.0, ge=0.0)
    query_planner_error: str | None = None
    query_planner_error_http_status: int | None = None
    query_planner_error_retryable: bool | None = None
    query_planner_attempted: bool = False
    model_calls: int = Field(default=0, ge=0)
    model_input_tokens: int = Field(default=0, ge=0)
    model_output_tokens: int = Field(default=0, ge=0)
    candidate_hybrid_attempted: bool = False
    candidate_hybrid_succeeded: bool = False
    candidate_hybrid_seconds: float = Field(default=0.0, ge=0.0)
    candidate_hybrid_error: str | None = None
    candidate_hybrid_window_size: int = Field(default=0, ge=0)
    candidate_hybrid_output_size: int = Field(default=0, ge=0)
    candidate_hybrid_embedding_requests: int = Field(default=0, ge=0)
    candidate_hybrid_input_tokens: int = Field(default=0, ge=0)
    candidate_hybrid_model: str | None = None
    rerank_attempted: bool = False
    rerank_succeeded: bool = False
    rerank_seconds: float = Field(default=0.0, ge=0.0)
    rerank_error: str | None = None
    rerank_window_size: int = Field(default=0, ge=0)
    rerank_route_counts: dict[str, int] = Field(default_factory=dict)
    cache_hit: bool = False


class DiscoveryOutcome(BaseModel):
    query: DiscoveryQuery
    papers: list[PaperRecord] = Field(default_factory=list)
    provider_results: list[ProviderSearchResult] = Field(default_factory=list)
    metrics: DiscoveryMetrics = Field(default_factory=DiscoveryMetrics)


class DiscoveryFunnelOutcome(BaseModel):
    """One discovery execution plus immutable snapshots of its funnel stages.

    The normal product path deliberately returns only the final papers.  Offline
    evaluation needs more evidence: it must distinguish a paper that was never
    retrieved from one that was retrieved but lost during fusion, screening, or
    ranking.  This opt-in result keeps that observability out of the normal API
    response while reusing exactly the same product implementation.
    """

    outcome: DiscoveryOutcome
    candidate_papers: list[PaperCandidate] = Field(default_factory=list)
    fused_papers: list[PaperRecord] = Field(default_factory=list)
    screened_papers: list[PaperRecord] = Field(default_factory=list)
    ranked_papers: list[PaperRecord] = Field(default_factory=list)


class PaperRankingOutcome(BaseModel):
    papers: list[PaperRecord] = Field(default_factory=list)
    # Evaluation-only snapshots of the actual product ranking path.  They make
    # it possible to distinguish source-pool coverage, local candidate ranking,
    # and the final bounded response without duplicating ranking logic in an
    # evaluator.  ``papers`` remains the normal final product result.
    candidate_papers: list[PaperRecord] = Field(default_factory=list)
    safe_fallback_papers: list[PaperRecord] = Field(default_factory=list)
    candidates_after_topic_filter: int = Field(default=0, ge=0)
    nonlexical_candidates_for_rerank: int = Field(default=0, ge=0)
    candidate_hybrid_attempted: bool = False
    candidate_hybrid_succeeded: bool = False
    candidate_hybrid_seconds: float = Field(default=0.0, ge=0.0)
    candidate_hybrid_error: str | None = None
    candidate_hybrid_window_size: int = Field(default=0, ge=0)
    candidate_hybrid_output_size: int = Field(default=0, ge=0)
    candidate_hybrid_embedding_requests: int = Field(default=0, ge=0)
    candidate_hybrid_input_tokens: int = Field(default=0, ge=0)
    candidate_hybrid_model: str | None = None
    rerank_window_size: int = Field(default=0, ge=0)
    rerank_route_counts: dict[str, int] = Field(default_factory=dict)
    rerank_attempted: bool = False
    rerank_succeeded: bool = False
    rerank_seconds: float = Field(default=0.0, ge=0.0)
    rerank_error: str | None = None


class QueryVariantPlan(BaseModel):
    queries: list[str] = Field(default_factory=list, max_length=5)


class ScholarlyQueryPlanner(Protocol):
    def plan(self, query: DiscoveryQuery) -> list[str]: ...


class PaperReranker(Protocol):
    def rerank(self, query: str, papers: list[PaperRecord], *, limit: int) -> Any: ...


class LlmScholarlyQueryPlanner:
    """Structured, provider-neutral query expansion with deterministic fallback."""

    def __init__(self, llm: Any, *, max_variants: int = 3) -> None:
        self.llm = llm
        self.max_variants = max(1, min(max_variants, 5))
        self.last_usage: dict[str, int] = {}
        self.last_error: dict[str, Any] = {}

    def plan(self, query: DiscoveryQuery) -> list[str]:
        # The planner instance is reused across ResearchRuns.  Reset per-call
        # observations before every early return or provider request so a
        # failed case cannot inherit the preceding case's token usage.
        self.last_usage = {}
        self.last_error = {}
        if query.paper_title:
            return [query.paper_title]
        prompt = (
            "Create concise bibliographic search queries for an academic literature search.\n"
            f"Return at most {self.max_variants} complementary queries, each at most 12 content terms.\n"
            "Use terminology and standard task names implied by the question, including useful synonyms.\n"
            "Do not invent paper titles, authors, findings, years, or organizations not present in the question.\n"
            "Do not include request phrases such as 'find papers' or 'can you suggest'.\n\n"
            'Return exactly one JSON object shaped as {"queries":["query one","query two"]}.\n\n'
            f"Research question:\n{query.query_text}"
        )
        structured = self.llm.with_structured_output(
            QueryVariantPlan,
            method=structured_output_method(),
            include_raw=True,
        )
        try:
            result = structured.invoke(prompt)
        except Exception as exc:
            self.last_error = safe_model_error_observation(exc)
            raise
        if isinstance(result, dict) and "parsed" in result:
            self.last_usage = extract_model_usage(result.get("raw"))
            parsed = result.get("parsed")
            if parsed is None:
                raise ValueError("query planner returned no parsed structured output")
            payload = parsed if isinstance(parsed, QueryVariantPlan) else QueryVariantPlan.model_validate(parsed)
        else:
            self.last_usage = {}
            payload = result if isinstance(result, QueryVariantPlan) else QueryVariantPlan.model_validate(result)
        return payload.queries[: self.max_variants]


class DiscoveryService:
    def __init__(
        self,
        connectors: Iterable[ScholarlyConnector],
        *,
        max_workers: int = 4,
        cache_ttl_seconds: float = 900.0,
        query_planner: ScholarlyQueryPlanner | None = None,
        max_query_variants: int = 3,
        provider_candidate_limit: int = 50,
        candidate_hybrid_ranker: CandidateHybridRanker | None = None,
        reranker: PaperReranker | None = None,
    ) -> None:
        self.connectors = list(connectors)
        self.max_workers = max(1, min(max_workers, max(len(self.connectors), 1)))
        self.cache_ttl_seconds = max(float(cache_ttl_seconds), 0.0)
        self._cache: dict[str, tuple[float, DiscoveryOutcome]] = {}
        self._cache_lock = threading.Lock()
        self.query_planner = query_planner
        self.max_query_variants = max(1, min(int(max_query_variants), 5))
        self.provider_candidate_limit = max(1, min(int(provider_candidate_limit), 200))
        self.candidate_hybrid_ranker = candidate_hybrid_ranker
        self.reranker = reranker
        self._query_planner_lock = threading.Lock()
        self._query_planner_disabled_reason: str | None = None
        self._query_planner_disabled_observation: dict[str, Any] = {}
        self._last_query_planner_error_observation: dict[str, Any] = {}

    def discover(self, query: DiscoveryQuery) -> DiscoveryOutcome:
        """Run the product discovery path and return its final ranking.

        The ordinary API intentionally preserves its compact historical shape.
        Evaluators that need each funnel stage should use
        :meth:`discover_with_funnel`, which calls this same implementation
        rather than a parallel ranking stack.
        """

        return self._discover(query, capture_funnel=False).outcome

    def discover_with_funnel(self, query: DiscoveryQuery) -> DiscoveryFunnelOutcome:
        """Run discovery and retain candidate/fused/screened/ranked snapshots.

        This is evaluation-only observability.  It deliberately bypasses the
        response cache: a cached final ranking does not retain the internal
        stages needed to diagnose where relevant literature was lost.
        """

        return self._discover(query, capture_funnel=True)

    def _discover(
        self,
        query: DiscoveryQuery,
        *,
        capture_funnel: bool,
    ) -> DiscoveryFunnelOutcome:
        cache_key = query.model_dump_json()
        if not capture_funnel:
            with self._cache_lock:
                cached = self._cache.get(cache_key)
                if cached and cached[0] > monotonic():
                    outcome = cached[1].model_copy(deep=True)
                    outcome.metrics.cache_hit = True
                    outcome.metrics.total_seconds = 0.0
                    return DiscoveryFunnelOutcome(outcome=outcome)
        started = perf_counter()
        planning_started = perf_counter()
        provider_queries, planner_error, planner_attempted, planner_usage = self._plan_queries(query)
        planning_seconds = perf_counter() - planning_started
        results = self._search_all(provider_queries)
        for result in results:
            observe_connector(
                result.provider,
                len(result.candidates),
                failed=bool(result.error_type or result.route_errors),
                skipped_invalid_items=result.skipped_invalid_items,
            )
        raw = [candidate for result in results for candidate in result.candidates]
        for candidate in raw:
            candidate.source_query = candidate.source_query or provider_queries[0].bibliographic_query
        candidate_snapshot = _candidate_stage_snapshot(raw) if capture_funnel else []
        fused = fuse_candidates(raw)
        fused_snapshot = [paper.model_copy(deep=True) for paper in fused] if capture_funnel else []
        screened = [paper for paper in fused if screen_paper(paper, query)[0]]
        screened_snapshot = [paper.model_copy(deep=True) for paper in screened] if capture_funnel else []
        ranking_queries = [item.bibliographic_query for item in provider_queries]
        ranking = self.rank_records(
            screened,
            query,
            ranking_queries=ranking_queries,
            limit=query.max_results,
        )
        ranked = ranking.papers
        provider_errors = {
            result.provider: redact_diagnostic(result.error_message or result.error_type or "unknown error")
            for result in results
            if result.error_type
        }
        requested = {_provider_key(value): value for value in query.providers}
        available = {_provider_key(connector.name) for connector in self.connectors}
        for key, display_name in requested.items():
            if key not in available:
                provider_errors[display_name] = "provider_not_configured_or_disabled"
        metrics = DiscoveryMetrics(
            total_seconds=perf_counter() - started,
            provider_seconds={result.provider: result.elapsed_seconds for result in results},
            provider_counts={result.provider: len(result.candidates) for result in results},
            provider_errors=provider_errors,
            provider_skipped_invalid_items={
                result.provider: result.skipped_invalid_items
                for result in results
                if result.skipped_invalid_items
            },
            candidates_before_fusion=len(raw),
            candidates_after_fusion=len(fused),
            candidates_after_screening=len(screened),
            candidates_after_topic_filter=ranking.candidates_after_topic_filter,
            zero_lexical_candidates_retained=sum(
                1
                for paper in ranked
                if float(paper.raw_metadata.get("lexical_topic_score") or 0.0) <= 0.0
                and has_nonlexical_retrieval_signal(paper)
            ),
            retrieval_route_counts=count_retrieval_routes(raw),
            retrieval_route_unique_counts=count_retrieval_routes(fused),
            retrieval_route_errors={
                f"{result.provider}:{route}": redact_diagnostic(message)
                for result in results
                for route, message in result.route_errors.items()
            },
            nonlexical_candidates_for_rerank=ranking.nonlexical_candidates_for_rerank,
            provider_candidate_limit=max(query.max_results, self.provider_candidate_limit),
            planned_query=provider_queries[0].bibliographic_query,
            planned_queries=[item.bibliographic_query for item in provider_queries],
            query_planning_seconds=planning_seconds,
            query_planner_error=planner_error,
            query_planner_error_http_status=(
                int(self._last_query_planner_error_observation["http_status"])
                if self._last_query_planner_error_observation.get("http_status") is not None
                else None
            ),
            query_planner_error_retryable=(
                bool(self._last_query_planner_error_observation["retryable"])
                if "retryable" in self._last_query_planner_error_observation
                else None
            ),
            query_planner_attempted=planner_attempted,
            model_calls=1 if planner_attempted and not planner_error else 0,
            model_input_tokens=planner_usage.get("input_tokens", 0),
            model_output_tokens=planner_usage.get("output_tokens", 0),
            candidate_hybrid_attempted=ranking.candidate_hybrid_attempted,
            candidate_hybrid_succeeded=ranking.candidate_hybrid_succeeded,
            candidate_hybrid_seconds=ranking.candidate_hybrid_seconds,
            candidate_hybrid_error=ranking.candidate_hybrid_error,
            candidate_hybrid_window_size=ranking.candidate_hybrid_window_size,
            candidate_hybrid_output_size=ranking.candidate_hybrid_output_size,
            candidate_hybrid_embedding_requests=ranking.candidate_hybrid_embedding_requests,
            candidate_hybrid_input_tokens=ranking.candidate_hybrid_input_tokens,
            candidate_hybrid_model=ranking.candidate_hybrid_model,
            rerank_attempted=ranking.rerank_attempted,
            rerank_succeeded=ranking.rerank_succeeded,
            rerank_seconds=ranking.rerank_seconds,
            rerank_error=ranking.rerank_error,
            rerank_window_size=ranking.rerank_window_size,
            rerank_route_counts=ranking.rerank_route_counts,
        )
        outcome = DiscoveryOutcome(query=query, papers=ranked, provider_results=results, metrics=metrics)
        if self.cache_ttl_seconds and not capture_funnel:
            effective_cache_ttl = self.cache_ttl_seconds
            degraded = bool(
                metrics.provider_errors
                or metrics.retrieval_route_errors
                or metrics.rerank_error
                or metrics.query_planner_error
                or not ranked
            )
            if degraded:
                effective_cache_ttl = min(effective_cache_ttl, 60.0)
            if not ranked:
                effective_cache_ttl = min(effective_cache_ttl, 30.0)
            with self._cache_lock:
                self._cache[cache_key] = (monotonic() + effective_cache_ttl, outcome.model_copy(deep=True))
                if len(self._cache) > 256:
                    oldest_key = min(self._cache, key=lambda key: self._cache[key][0])
                    self._cache.pop(oldest_key, None)
        return DiscoveryFunnelOutcome(
            outcome=outcome,
            candidate_papers=candidate_snapshot,
            fused_papers=fused_snapshot,
            screened_papers=screened_snapshot,
            ranked_papers=[paper.model_copy(deep=True) for paper in ranked] if capture_funnel else [],
        )

    def rank_records(
        self,
        papers: Iterable[PaperRecord],
        query: DiscoveryQuery,
        *,
        ranking_queries: Iterable[str] | None = None,
        limit: int | None = None,
    ) -> PaperRankingOutcome:
        """Apply one reusable candidate-fusion, safe-fallback, and rerank policy."""

        output_limit = max(1, min(int(limit or query.max_results), 200))
        paper_list = list(papers)
        candidates = rank_papers(
            paper_list,
            query,
            ranking_queries=ranking_queries,
            require_topic_match=True,
            allow_nonlexical_routes=(
                bool(self.reranker or self.candidate_hybrid_ranker)
                or any(has_finite_managed_rerank_score(paper) for paper in paper_list)
            ),
        )
        candidate_hybrid_attempted = False
        candidate_hybrid_succeeded = False
        candidate_hybrid_seconds = 0.0
        candidate_hybrid_error = None
        candidate_hybrid_window_size = 0
        candidate_hybrid_output_size = 0
        candidate_hybrid_embedding_requests = 0
        candidate_hybrid_input_tokens = 0
        candidate_hybrid_model = None
        if self.candidate_hybrid_ranker and candidates:
            try:
                hybrid = self.candidate_hybrid_ranker.rank(
                    managed_rerank_query(query, ranking_queries),
                    candidates,
                )
                candidate_hybrid_attempted = bool(hybrid.attempted)
                candidate_hybrid_succeeded = bool(hybrid.succeeded and hybrid.papers)
                candidate_hybrid_seconds = max(float(hybrid.elapsed_seconds), 0.0)
                candidate_hybrid_error = hybrid.error_type
                candidate_hybrid_window_size = max(int(hybrid.candidate_window_size), 0)
                candidate_hybrid_output_size = len(hybrid.papers) if candidate_hybrid_succeeded else 0
                candidate_hybrid_embedding_requests = max(int(hybrid.embedding_requests), 0)
                candidate_hybrid_input_tokens = max(int(hybrid.input_tokens), 0)
                candidate_hybrid_model = hybrid.model
                if candidate_hybrid_succeeded:
                    candidates = hybrid.papers
            except Exception as exc:
                candidate_hybrid_attempted = True
                candidate_hybrid_error = type(exc).__name__
        safe_fallback = [paper for paper in candidates if passes_safe_topic_gate(paper)]
        ranked = safe_fallback[:output_limit]
        nonlexical_count = sum(
            1
            for paper in candidates
            if float(paper.raw_metadata.get("lexical_topic_score") or 0.0) <= 0.0
            and has_nonlexical_retrieval_signal(paper)
        )
        rerank_attempted = False
        rerank_succeeded = False
        rerank_seconds = 0.0
        rerank_error = None
        rerank_window: list[PaperRecord] = []
        if self.reranker and candidates:
            try:
                configured_window = int(getattr(self.reranker, "max_candidates", len(candidates)))
            except (TypeError, ValueError):
                configured_window = len(candidates)
            window_limit = max(1, min(configured_window, len(candidates)))
            rerank_window = route_balanced_rerank_window(candidates, limit=window_limit)
            try:
                rerank_outcome = self.reranker.rerank(
                    managed_rerank_query(query, ranking_queries),
                    rerank_window,
                    limit=output_limit,
                )
                rerank_attempted = True
                rerank_seconds = float(rerank_outcome.elapsed_seconds)
                verified = [paper for paper in rerank_outcome.papers if is_verified_reranked_paper(paper)]
                rerank_succeeded = bool(rerank_outcome.succeeded and verified)
                rerank_error = rerank_outcome.error_type
                if rerank_succeeded:
                    ranked = merge_ranked_papers(verified, safe_fallback, limit=output_limit)
                elif rerank_outcome.succeeded and not rerank_error:
                    rerank_error = "UnverifiedRerankOutput"
            except Exception as exc:
                rerank_attempted = True
                rerank_error = type(exc).__name__
            observe_rerank(rerank_succeeded, rerank_seconds)
        return PaperRankingOutcome(
            papers=ranked,
            candidate_papers=[paper.model_copy(deep=True) for paper in candidates],
            safe_fallback_papers=[paper.model_copy(deep=True) for paper in safe_fallback],
            candidates_after_topic_filter=len(candidates),
            nonlexical_candidates_for_rerank=nonlexical_count,
            candidate_hybrid_attempted=candidate_hybrid_attempted,
            candidate_hybrid_succeeded=candidate_hybrid_succeeded,
            candidate_hybrid_seconds=candidate_hybrid_seconds,
            candidate_hybrid_error=candidate_hybrid_error,
            candidate_hybrid_window_size=candidate_hybrid_window_size,
            candidate_hybrid_output_size=candidate_hybrid_output_size,
            candidate_hybrid_embedding_requests=candidate_hybrid_embedding_requests,
            candidate_hybrid_input_tokens=candidate_hybrid_input_tokens,
            candidate_hybrid_model=candidate_hybrid_model,
            rerank_window_size=len(rerank_window),
            rerank_route_counts=count_rerank_lanes(rerank_window),
            rerank_attempted=rerank_attempted,
            rerank_succeeded=rerank_succeeded,
            rerank_seconds=rerank_seconds,
            rerank_error=rerank_error,
        )

    def _plan_queries(
        self,
        query: DiscoveryQuery,
    ) -> tuple[list[DiscoveryQuery], str | None, bool, dict[str, int]]:
        primary = plan_discovery_query(query)
        self._last_query_planner_error_observation = {}
        values = [primary.bibliographic_query]
        planner_error = None
        planner_attempted = False
        planner_usage: dict[str, int] = {}
        if self.query_planner and query.allow_llm_query_planning and not query.paper_title:
            with self._query_planner_lock:
                planner_error = self._query_planner_disabled_reason
                if planner_error:
                    self._last_query_planner_error_observation = dict(
                        self._query_planner_disabled_observation
                    )
                if not planner_error:
                    try:
                        planner_attempted = True
                        values.extend(self.query_planner.plan(query))
                        planner_usage = dict(getattr(self.query_planner, "last_usage", {}) or {})
                    except Exception as exc:
                        observation = dict(
                            getattr(self.query_planner, "last_error", {}) or {}
                        )
                        if not observation:
                            observation = safe_model_error_observation(exc)
                        self._last_query_planner_error_observation = observation
                        planner_error = f"{safe_model_error_label(exc)}:query_planner_unavailable"
                        if model_error_disables_component(exc):
                            self._query_planner_disabled_reason = planner_error
                            self._query_planner_disabled_observation = dict(observation)
        variant_limit = min(self.max_query_variants, query.max_query_variants)
        if not self.query_planner or not query.allow_llm_query_planning or planner_error or len(values) < variant_limit:
            values.extend(heuristic_query_variants(primary.bibliographic_query))
        compact_values: list[str] = []
        seen: set[str] = set()
        for value in values:
            compact = compact_scholarly_query(value, max_terms=16)
            key = normalize_title(compact)
            if not compact or key in seen:
                continue
            seen.add(key)
            compact_values.append(compact)
            if len(compact_values) >= variant_limit:
                break
        planned = [primary.model_copy(update={"topic": value}) for value in compact_values]
        return planned or [primary], planner_error, planner_attempted, planner_usage

    def _search_all(self, queries: list[DiscoveryQuery]) -> list[ProviderSearchResult]:
        connectors = self.connectors
        requested = {_provider_key(value) for value in queries[0].providers}
        unavailable: list[ProviderSearchResult] = []
        if requested:
            available = {_provider_key(connector.name) for connector in connectors}
            connectors = [connector for connector in connectors if _provider_key(connector.name) in requested]
            unavailable = [
                ProviderSearchResult(
                    provider=provider,
                    error_type="ProviderUnavailable",
                    error_message="requested provider is not configured",
                )
                for provider in sorted(requested - available)
            ]
        if not connectors:
            return unavailable
        results: dict[str, ProviderSearchResult] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="scholarly-source") as executor:
            futures = {
                executor.submit(
                    self._search_connector_variants,
                    connector,
                    queries,
                    self.provider_candidate_limit,
                ): connector
                for connector in connectors
            }
            for future in as_completed(futures):
                connector = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = ProviderSearchResult(
                        provider=connector.name,
                        error_type=type(exc).__name__,
                        error_message=redact_diagnostic(exc),
                    )
                results[connector.name] = result
        return [results[connector.name] for connector in connectors] + unavailable

    @staticmethod
    def _search_connector_variants(
        connector: ScholarlyConnector,
        queries: list[DiscoveryQuery],
        provider_candidate_limit: int,
    ) -> ProviderSearchResult:
        candidates: list[PaperCandidate] = []
        traces: list[str] = []
        errors: list[str] = []
        error_types: list[str] = []
        elapsed = 0.0
        skipped_invalid_items = 0
        route_errors: dict[str, str] = {}
        for variant_index, query in enumerate(queries):
            provider_query = query.model_copy(
                update={"max_results": max(query.max_results, min(provider_candidate_limit, 200))}
            )
            call_started = perf_counter()
            try:
                result = connector.search(provider_query)
            except Exception as exc:
                elapsed += perf_counter() - call_started
                error_types.append(type(exc).__name__)
                safe_error = f"{type(exc).__name__}: {redact_diagnostic(exc)}"[:500]
                errors.append(safe_error)
                route_errors[f"lexical:{variant_index}"] = safe_error
                break
            elapsed += result.elapsed_seconds
            skipped_invalid_items += result.skipped_invalid_items
            traces.extend(redact_diagnostic(value, limit=2000) for value in result.query_trace)
            route_errors.update(
                {
                    str(route)[:80]: redact_diagnostic(message)
                    for route, message in result.route_errors.items()
                }
            )
            if result.error_type:
                error_types.append(redact_diagnostic(result.error_type, limit=120))
                errors.append(redact_diagnostic(result.error_message or result.error_type))
            candidates.extend(
                annotate_retrieval_candidates(
                    result.candidates,
                    provider=connector.name,
                    route="lexical",
                    source_query=query.bibliographic_query,
                    query_variant_index=variant_index,
                )
            )
            if result.error_type and not result.candidates:
                break

        # A connector may expose a native semantic route in addition to its
        # normal bibliographic search.  Run it once for the original question,
        # not once per generated keyword variant: this preserves an independent
        # semantic result list while keeping provider cost and latency bounded.
        semantic_search = getattr(connector, "search_semantic", None)
        semantic_enabled = bool(getattr(connector, "semantic_search_enabled", True))
        if callable(semantic_search) and semantic_enabled and not queries[0].paper_title:
            semantic_query = queries[0].model_copy(
                update={
                    "query_text": semantic_retrieval_query(queries),
                    "topic": None,
                    "max_results": max(queries[0].max_results, min(provider_candidate_limit, 200)),
                }
            )
            try:
                result = semantic_search(semantic_query)
            except Exception as exc:
                route_errors["semantic"] = (
                    f"{type(exc).__name__}: {redact_diagnostic(exc)}"
                )[:500]
            else:
                elapsed += result.elapsed_seconds
                skipped_invalid_items += result.skipped_invalid_items
                traces.extend(redact_diagnostic(value, limit=2000) for value in result.query_trace)
                route_errors.update(
                    {
                        str(route)[:80]: redact_diagnostic(message)
                        for route, message in result.route_errors.items()
                    }
                )
                if result.error_type:
                    route_errors["semantic"] = redact_diagnostic(
                        result.error_message or result.error_type
                    )
                candidates.extend(
                    annotate_retrieval_candidates(
                        result.candidates,
                        provider=connector.name,
                        route="semantic",
                        source_query=semantic_query.query_text,
                        query_variant_index=None,
                    )
                )
        return ProviderSearchResult(
            provider=connector.name,
            candidates=candidates,
            elapsed_seconds=elapsed,
            query_trace=list(dict.fromkeys(traces)),
            skipped_invalid_items=skipped_invalid_items,
            route_errors=route_errors,
            error_type=("PartialProviderFailure" if candidates else error_types[0]) if error_types else None,
            error_message="; ".join(dict.fromkeys(errors))[:500] if errors else None,
        )


def semantic_retrieval_query(queries: Iterable[DiscoveryQuery]) -> str:
    """Preserve the user's question and add only already-audited query variants."""

    query_list = list(queries)
    if not query_list:
        return ""
    values = [query_list[0].query_text, *(query.bibliographic_query for query in query_list)]
    rendered = "\n".join(dict.fromkeys(value.strip() for value in values if value and value.strip()))
    return rendered[:2000]


def annotate_retrieval_candidates(
    candidates: Iterable[PaperCandidate],
    *,
    provider: str,
    route: str,
    source_query: str,
    query_variant_index: int | None,
) -> list[PaperCandidate]:
    """Attach one immutable rank observation to each provider result row."""

    annotated: list[PaperCandidate] = []
    for fallback_rank, original in enumerate(candidates, start=1):
        candidate = original.model_copy(deep=True)
        rank = candidate.source_rank or fallback_rank
        observation = {
            "provider": provider,
            "route": route,
            "query_variant_index": query_variant_index,
            "rank": rank,
        }
        candidate.source_query = source_query
        candidate.raw_metadata = {
            **candidate.raw_metadata,
            "retrieval_route": route,
            "query_variant_index": query_variant_index,
            "rank_observations": [observation],
        }
        annotated.append(candidate)
    return annotated


def fuse_candidates(candidates: Iterable[PaperCandidate]) -> list[PaperRecord]:
    records: list[PaperRecord] = []
    for candidate in candidates:
        match = next((record for record in records if same_paper(record, candidate)), None)
        if match is None:
            if isinstance(candidate, PaperRecord):
                record = candidate.model_copy(deep=True)
                record.merged_providers = list(dict.fromkeys([*record.merged_providers, record.provider]))
                records.append(record)
                continue
            records.append(
                PaperRecord(
                    **candidate.model_dump(),
                    paper_id=uuid4().hex,
                    canonical_key=canonical_paper_key(candidate),
                    merged_providers=[candidate.provider],
                )
            )
            continue
        _merge_candidate(match, candidate)
    return records


def _candidate_stage_snapshot(candidates: Iterable[PaperCandidate]) -> list[PaperCandidate]:
    """Return one pre-fusion representative for each discovered identity.

    Provider/query variants naturally return the same work more than once.  A
    raw event log may retain every one of those observations, but a ranking
    evaluation cannot: duplicate paper identities would make recall and effort
    ill-defined.  The candidate funnel stage therefore means *unique discovered
    works before metadata fusion*.  The first observation remains intact here;
    :func:`fuse_candidates` still owns the later canonical metadata merge.
    """

    snapshot: list[PaperCandidate] = []
    for candidate in candidates:
        if any(same_paper(existing, candidate) for existing in snapshot):
            continue
        snapshot.append(candidate.model_copy(deep=True))
    return snapshot


def same_paper(left: PaperCandidate, right: PaperCandidate) -> bool:
    for key in set(left.identifiers) & set(right.identifiers):
        if left.identifiers[key] == right.identifiers[key]:
            return True
    left_title = normalize_title(left.title)
    right_title = normalize_title(right.title)
    if not left_title or not right_title:
        return False
    if left.year and right.year and abs(left.year - right.year) > 1:
        return False
    title_score = SequenceMatcher(None, left_title, right_title).ratio()
    if title_score < 0.94:
        return False
    if not left.authors or not right.authors:
        return title_score >= 0.98
    left_author = normalize_person_name(left.authors[0].name)
    right_author = normalize_person_name(right.authors[0].name)
    return SequenceMatcher(None, left_author, right_author).ratio() >= 0.8


def screen_paper(paper: PaperRecord, query: DiscoveryQuery) -> tuple[bool, str]:
    if query.year_from and paper.year and paper.year < query.year_from:
        return False, "before_year_from"
    if query.year_to and paper.year and paper.year > query.year_to:
        return False, "after_year_to"
    if not query.include_preprints and _looks_like_preprint(paper):
        return False, "preprint_excluded"
    if query.author and paper.authors:
        expected = normalize_person_name(query.author)
        author_names = [normalize_person_name(author.name) for author in paper.authors]
        if not any(expected in name or name in expected for name in author_names):
            return False, "author_mismatch"
    if query.organization and paper.authors:
        expected = normalize_title(query.organization)
        affiliations = [normalize_title(value) for author in paper.authors for value in author.affiliations]
        if affiliations and not any(expected in value or value in expected for value in affiliations):
            return False, "organization_mismatch"
    if query.languages and paper.language:
        expected_languages = {normalize_title(value) for value in query.languages}
        if normalize_title(paper.language) not in expected_languages:
            return False, "language_mismatch"
    searchable = f"{paper.title}\n{paper.abstract}"
    for criterion in query.exclusion_criteria:
        if _criterion_matches(criterion, searchable):
            return False, "exclusion_criterion_match"
    if query.inclusion_criteria and not any(_criterion_matches(criterion, searchable) for criterion in query.inclusion_criteria):
        return False, "inclusion_criteria_not_met"
    return True, "included"


def _criterion_matches(criterion: str, content: str) -> bool:
    expected = lexical_terms(criterion)
    actual = lexical_terms(content)
    return bool(expected) and overlap(expected, actual) >= 0.75


def _provider_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", str(value or "")).casefold())


def rank_papers(
    papers: Iterable[PaperRecord],
    query: DiscoveryQuery,
    *,
    ranking_queries: Iterable[str] | None = None,
    require_topic_match: bool = False,
    allow_nonlexical_routes: bool = False,
    rrf_feature_weight: float = 0.12,
) -> list[PaperRecord]:
    """Rank a fused candidate set with an auditable, configurable RRF feature.

    The default preserves the production policy.  The explicit weight is useful
    for controlled offline ablations without maintaining a second ranking
    implementation that can silently drift from production.
    """

    if not math.isfinite(float(rrf_feature_weight)) or float(rrf_feature_weight) < 0.0:
        raise ValueError("rrf_feature_weight must be a finite non-negative number")
    effective_rrf_weight = float(rrf_feature_weight)
    query_term_sets = [lexical_terms(value) for value in ranking_query_values(query, ranking_queries)]
    query_term_sets = [terms for terms in query_term_sets if terms]
    exact_title = normalize_title(query.paper_title or "")
    paper_list = list(papers)
    max_citations = max((paper.citation_count or 0 for paper in paper_list), default=0)
    current_year = datetime.now(timezone.utc).year
    for paper in paper_list:
        title_terms = lexical_terms(paper.title)
        abstract_terms = lexical_terms(paper.abstract)
        lexical_relevance = max(
            (
                0.38 * overlap(query_terms, title_terms)
                + 0.18 * overlap(query_terms, abstract_terms)
                for query_terms in query_term_sets
            ),
            default=0.0,
        )
        title_similarity = SequenceMatcher(None, exact_title, normalize_title(paper.title)).ratio() if exact_title else 0.0
        rrf_score = reciprocal_rank_fusion_score(paper)
        # RRF itself remains available as a raw, auditable score.  The bounded
        # transform lets the existing local fallback ranker use cross-list
        # support without allowing a large number of near-duplicate variants
        # to overwhelm topical relevance.
        rrf_feature = 1.0 - math.exp(-_RRF_RANK_CONSTANT * rrf_score)
        citation_score = math.log1p(paper.citation_count or 0) / math.log1p(max_citations) if max_citations > 0 else 0.0
        diversity_score = min(len(set(paper.merged_providers)) / 3.0, 1.0)
        base_score = (
            lexical_relevance
            + 0.16 * title_similarity
            + effective_rrf_weight * rrf_feature
            + 0.08 * citation_score
            + 0.08 * diversity_score
        )
        age = max(current_year - paper.year, 0) if paper.year else None
        recency_score = 1.0 / (1.0 + (age / 3.0)) if age is not None else 0.0
        if query.sort_mode == "recency":
            score = 0.65 * base_score + 0.35 * recency_score
        elif query.sort_mode == "relevance_then_recency":
            score = base_score + 0.10 * recency_score
        else:
            score = base_score
        paper.relevance_score = round(score, 6)
        paper.retrieval_score = paper.relevance_score
        observations = rank_observations(paper)
        routes = sorted({str(item["route"]) for item in observations})
        paper.inclusion_reason = "lexical_semantic_rrf_fusion"
        paper.raw_metadata = {
            **paper.raw_metadata,
            "lexical_topic_score": round(lexical_relevance, 6),
            "rrf_score": round(rrf_score, 8),
            "rrf_support_count": len(observations),
            "retrieval_routes": routes,
            "recency_score": round(recency_score, 6),
            "sort_mode": query.sort_mode,
        }
    ranked = sorted(
        paper_list,
        key=lambda paper: (paper.relevance_score, len(paper.merged_providers), paper.citation_count or 0),
        reverse=True,
    )
    topic_constrained = bool(query.paper_title or query.topic or (query.query_text and not query.author and not query.organization))
    if require_topic_match and topic_constrained:
        return [
            paper
            for paper in ranked
            if float(paper.raw_metadata.get("lexical_topic_score") or 0.0) > 0.0
            or (allow_nonlexical_routes and has_nonlexical_retrieval_signal(paper))
        ]
    return ranked


def rank_observations(paper: PaperCandidate) -> list[dict[str, Any]]:
    """Return one best rank per independent provider/query/route result list."""

    raw_observations = paper.raw_metadata.get("rank_observations") or []
    observations: dict[tuple[str, str, int | None], dict[str, Any]] = {}
    for raw in raw_observations:
        if not isinstance(raw, dict):
            continue
        provider = str(raw.get("provider") or paper.provider).strip() or paper.provider
        route = str(raw.get("route") or paper.raw_metadata.get("retrieval_route") or "lexical").strip() or "lexical"
        variant = raw.get("query_variant_index")
        if variant is not None:
            try:
                variant = int(variant)
            except (TypeError, ValueError):
                variant = None
        try:
            rank = max(int(raw.get("rank") or paper.source_rank or 100), 1)
        except (TypeError, ValueError):
            rank = max(paper.source_rank or 100, 1)
        key = (provider, route, variant)
        current = observations.get(key)
        if current is None or rank < int(current["rank"]):
            observations[key] = {
                "provider": provider,
                "route": route,
                "query_variant_index": variant,
                "rank": rank,
            }
    if not observations:
        route = str(paper.raw_metadata.get("retrieval_route") or "lexical")
        observations[(paper.provider, route, None)] = {
            "provider": paper.provider,
            "route": route,
            "query_variant_index": None,
            "rank": max(paper.source_rank or 100, 1),
        }
    return sorted(
        observations.values(),
        key=lambda item: (
            str(item["provider"]),
            str(item["route"]),
            -1 if item["query_variant_index"] is None else int(item["query_variant_index"]),
        ),
    )


def reciprocal_rank_fusion_score(paper: PaperCandidate, *, rank_constant: int = _RRF_RANK_CONSTANT) -> float:
    constant = max(int(rank_constant), 1)
    return sum(1.0 / (constant + int(item["rank"])) for item in rank_observations(paper))


def has_nonlexical_retrieval_signal(paper: PaperCandidate) -> bool:
    return bool({str(item["route"]) for item in rank_observations(paper)} & _NONLEXICAL_RETRIEVAL_ROUTES)


def has_independent_retrieval_support(paper: PaperCandidate) -> bool:
    observations = rank_observations(paper)
    providers = {str(item["provider"]) for item in observations}
    routes = {str(item["route"]) for item in observations}
    return len(providers) >= 2 or len(routes) >= 2


def passes_safe_topic_gate(paper: PaperCandidate) -> bool:
    """Fail closed when semantic candidates could not be semantically reranked."""

    lexical_score = float(paper.raw_metadata.get("lexical_topic_score") or 0.0)
    return (
        lexical_score > 0.0
        or has_independent_retrieval_support(paper)
        or has_finite_managed_rerank_score(paper)
    )


def has_finite_managed_rerank_score(paper: PaperCandidate) -> bool:
    if paper.raw_metadata.get("managed_rerank_verified") is not True:
        return False
    try:
        score = float(paper.raw_metadata.get("managed_rerank_score"))
    except (TypeError, ValueError):
        return False
    return math.isfinite(score)


def is_verified_reranked_paper(paper: PaperRecord) -> bool:
    """Zero-lexical candidates require proof that the managed ranker scored them."""

    return passes_safe_topic_gate(paper) or has_finite_managed_rerank_score(paper)


def rerank_lanes(paper: PaperCandidate) -> set[str]:
    lanes = {str(item["route"]) for item in rank_observations(paper)}
    if has_independent_retrieval_support(paper):
        lanes.add("consensus")
    return lanes or {"lexical"}


def route_balanced_rerank_window(papers: Iterable[PaperRecord], *, limit: int) -> list[PaperRecord]:
    """Round-robin independent retrieval lanes before the bounded ranker window."""

    paper_list = list(papers)
    bounded_limit = max(0, min(int(limit), len(paper_list)))
    if bounded_limit <= 0:
        return []
    if bounded_limit >= len(paper_list):
        return paper_list
    lanes = sorted({lane for paper in paper_list for lane in rerank_lanes(paper)})
    lane_papers: dict[str, list[PaperRecord]] = {}
    for lane in lanes:
        values = [paper for paper in paper_list if lane in rerank_lanes(paper)]

        def lane_sort_key(paper: PaperRecord) -> tuple[float, float, float, str]:
            observations = rank_observations(paper)
            if lane == "consensus":
                primary = -float(len(observations))
            else:
                primary = float(
                    min(
                        (int(item["rank"]) for item in observations if str(item["route"]) == lane),
                        default=10_000,
                    )
                )
            return (
                primary,
                -reciprocal_rank_fusion_score(paper),
                -float(paper.relevance_score),
                paper.canonical_key,
            )

        lane_papers[lane] = sorted(values, key=lane_sort_key)
    selected: list[PaperRecord] = []
    selected_ids: set[str] = set()
    positions = {lane: 0 for lane in lanes}
    while len(selected) < bounded_limit:
        made_progress = False
        for lane in lanes:
            values = lane_papers[lane]
            while positions[lane] < len(values) and values[positions[lane]].paper_id in selected_ids:
                positions[lane] += 1
            if positions[lane] >= len(values):
                continue
            paper = values[positions[lane]]
            positions[lane] += 1
            selected.append(paper)
            selected_ids.add(paper.paper_id)
            made_progress = True
            if len(selected) >= bounded_limit:
                break
        if not made_progress:
            break
    for paper in paper_list:
        if len(selected) >= bounded_limit:
            break
        if paper.paper_id not in selected_ids:
            selected.append(paper)
            selected_ids.add(paper.paper_id)
    return selected


def count_rerank_lanes(papers: Iterable[PaperCandidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for paper in papers:
        for lane in rerank_lanes(paper):
            counts[lane] = counts.get(lane, 0) + 1
    return dict(sorted(counts.items()))


def merge_ranked_papers(
    primary: Iterable[PaperRecord],
    fallback: Iterable[PaperRecord],
    *,
    limit: int,
) -> list[PaperRecord]:
    merged: list[PaperRecord] = []
    for paper in [*primary, *fallback]:
        if any(same_paper(existing, paper) for existing in merged):
            continue
        merged.append(paper)
        if len(merged) >= max(int(limit), 0):
            break
    return merged


def count_retrieval_routes(papers: Iterable[PaperCandidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for paper in papers:
        routes = {str(item["route"]) for item in rank_observations(paper)}
        for route in routes:
            counts[route] = counts.get(route, 0) + 1
    return dict(sorted(counts.items()))


def ranking_query_values(query: DiscoveryQuery, ranking_queries: Iterable[str] | None = None) -> list[str]:
    """Return one shared, bounded query set for ranking every candidate.

    Planner variants are scored independently rather than merged into one token
    bag.  This preserves cross-language variants without diluting either script
    and keeps every candidate on the same relevance scale.
    """

    values = [query.paper_title or query.topic or query.query_text, *(ranking_queries or [])]
    compact_values: list[str] = []
    seen: set[str] = set()
    for value in values:
        compact = compact_scholarly_query(value, max_terms=24)
        key = normalize_title(compact)
        if not compact or not key or key in seen:
            continue
        seen.add(key)
        compact_values.append(compact)
        if len(compact_values) >= 6:
            break
    return compact_values or [str(query.query_text or "").strip()]


def managed_rerank_query(query: DiscoveryQuery, ranking_queries: Iterable[str] | None = None) -> str:
    """Build a bounded multilingual query for a managed cross-encoder."""

    values = [str(query.query_text or "").strip(), *ranking_query_values(query, ranking_queries)]
    rendered = "\n".join(dict.fromkeys(value for value in values if value))
    return rendered[:1200]


def lexical_terms(value: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    word_terms = set(re.findall(r"[a-z0-9][a-z0-9.+-]*", normalized))
    cjk_runs = re.findall(r"[\u3400-\u9fff]+", normalized)
    cjk_terms: set[str] = set()
    for run in cjk_runs:
        if len(run) == 1:
            cjk_terms.add(run)
        else:
            cjk_terms.update(run[index : index + 2] for index in range(len(run) - 1))
    return word_terms | cjk_terms


_QUERY_STOPWORDS = {
    "a", "about", "also", "an", "and", "any", "are", "as", "at", "be", "been", "by", "can",
    "could", "different", "discuss", "discussing", "do", "does", "explore", "explores", "for", "from",
    "give", "has", "have", "help", "how", "i", "idea", "in", "into", "is", "it", "literature", "me",
    "latest", "of", "on", "or", "other", "overview", "paper", "papers", "please", "point", "progress",
    "recent", "research", "review", "related", "regarding",
    "show", "some", "specifications", "studies", "study", "such", "suggest", "tell", "that", "the", "their",
    "there", "these", "this", "those", "to", "towards", "using", "what", "when", "where", "which", "who",
    "survey", "with", "would", "you", "advance", "advances",
}

_CJK_QUERY_BOILERPLATE = (
    # Search/request prefixes. Keep these as complete phrases so terms such
    # as ``搜索`` that are part of a genuine research topic are not removed
    # globally (for example, ``neural search``).
    "\u8bf7\u5e2e\u6211\u627e\u4e00\u4e9b",
    "\u8bf7\u5e2e\u6211\u67e5\u627e",
    "\u5e2e\u6211\u67e5\u627e",
    "\u8bf7\u5e2e\u6211\u627e",
    "\u5e2e\u6211\u627e",
    "\u627e\u627e",
    "\u67e5\u627e",
    "\u67e5\u4e00\u4e0b",
    "\u627e\u4e00\u4e9b",
    "帮我搜索调研一下",
    "帮我搜索一下",
    "帮我调研一下",
    "请帮我搜索",
    "请帮我调研",
    "最近的研究进展",
    "最新研究进展",
    "最近进展",
    "最新进展",
    "并且输出综述",
    "输出综述",
    "相关研究",
    "相关论文",
    "相关文献",
    "研究进展",
    "文献综述",
    "综述",
    "帮我",
    "请",
)

# Response/report instructions. They are removed only as phrases; a topical
# use such as ``text generation`` remains intact.
_CJK_REPORT_BOILERPLATE = (
    "\u7684\u76f8\u5173\u8bba\u6587",
    "\u7684\u76f8\u5173\u6587\u732e",
    "\u7684\u76f8\u5173\u7814\u7a76",
    "\u76f8\u5173\u7684\u8bba\u6587",
    "\u76f8\u5173\u7684\u6587\u732e",
    "\u76f8\u5173\u7684\u7814\u7a76",
    "\u5e76\u4e14\u751f\u6210",
    "\u5e76\u4e14\u8f93\u51fa",
    "\u5e76\u751f\u6210",
    "\u5e76\u8f93\u51fa",
    "\u7136\u540e\u751f\u6210",
    "\u7136\u540e\u8f93\u51fa",
    "\u5e76\u4e14\u7ed9\u6211\u5199\u4e00\u7bc7\u7efc\u8ff0",
    "\u5e76\u4e14\u7ed9\u6211\u5199\u4e00\u7bc7",
    "\u5e76\u7ed9\u6211\u5199\u4e00\u7bc7\u7efc\u8ff0",
    "\u5e76\u7ed9\u6211\u5199\u4e00\u7bc7",
    "\u7ed9\u6211\u5199\u4e00\u7bc7\u7efc\u8ff0",
    "\u7ed9\u6211\u5199\u4e00\u7bc7",
    "\u5e76\u4e14\u7ed9\u6211\u4e00\u7bc7",
    "\u5e76\u7ed9\u6211\u4e00\u7bc7",
    "\u5e76\u4e14\u751f\u6210\u7efc\u8ff0",
    "\u5e76\u751f\u6210\u7efc\u8ff0",
    "\u751f\u6210\u4e00\u7bc7\u7efc\u8ff0",
    "\u8f93\u51fa\u4e00\u7bc7\u7efc\u8ff0",
    "\u751f\u6210\u7efc\u8ff0",
    "\u8f93\u51fa\u7efc\u8ff0",
    "\u5199\u4e00\u7bc7\u7efc\u8ff0",
    "\u7ed9\u6211\u4e00\u7bc7",
)

_ENGLISH_REQUEST_PREFIX_PATTERN = re.compile(
    r"^\s*(?:(?:can|could|would)\s+you\s+|please\s+|help\s+me\s+)?"
    r"(?:find\b|look\s+for\b|search\s+for\b|show\s+me\b|"
    r"point\s+me\s+to\b|suggest\b|recommend\b)",
    re.IGNORECASE,
)
_ENGLISH_REPORT_SUFFIX_PATTERN = re.compile(
    r"(?:^|\s)(?:and|then)?\s*(?:please\s+)?"
    r"(?:write|generate|create|produce|provide|give)(?:\s+me)?\s+"
    r"(?:a|an|the)?\s*(?:(?:literature|research)\s+)?"
    r"(?:review|summary|overview|synthesis)\b",
    re.IGNORECASE,
)


def compact_scholarly_query(value: str, *, max_terms: int = 24) -> str:
    """Remove request boilerplate while retaining domain terminology.

    This is deliberately a category-level transformation: it knows common
    question language, but no paper titles, benchmark cases, or field-specific
    aliases. The original query is still used for audit and final ranking.
    """

    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    normalized = re.sub(r"https?://\S+", " ", normalized)
    normalized = _ENGLISH_REQUEST_PREFIX_PATTERN.sub(" ", normalized, count=1)
    normalized = _ENGLISH_REPORT_SUFFIX_PATTERN.sub(" ", normalized, count=1)
    normalized = re.sub(
        r"\b(?:relevant|related)\s+(?=(?:papers?|studies|literature|work|research)\b)",
        " ",
        normalized,
        flags=re.IGNORECASE,
    )
    english = re.findall(r"[a-z0-9][a-z0-9.+-]*", normalized)
    selected: list[str] = []
    seen: set[str] = set()
    for token in english:
        token = token.strip(".+-")
        if len(token) < 2 or token in _QUERY_STOPWORDS or token in seen:
            continue
        seen.add(token)
        selected.append(token)
    if len(selected) > max_terms:
        head_count = max_terms // 2
        selected = selected[:head_count] + selected[-(max_terms - head_count) :]
    cjk_runs = re.findall(r"[\u3400-\u9fff]+", normalized)
    cjk_text = " ".join(cjk_runs)
    for phrase in sorted((*_CJK_QUERY_BOILERPLATE, *_CJK_REPORT_BOILERPLATE), key=len, reverse=True):
        cjk_text = cjk_text.replace(phrase, " ")
    cjk_text = " ".join(cjk_text.split())
    # A request such as “优化的相关论文” can leave a dangling connective
    # after the generic “相关论文” phrase is removed.  It carries no topic
    # information and should not be sent to scholarly providers.
    cjk_text = re.sub(r"的$", "", cjk_text).strip()
    compact = " ".join(part for part in [" ".join(selected), cjk_text] if part).strip()
    return compact or str(value or "").strip()


def normalize_research_topic(value: str, *, max_terms: int = 24) -> str:
    """Normalize only request-shaped text while preserving ordinary topics.

    Durable ResearchRuns may reach this layer without an LLM structured
    planner payload.  In that deterministic fallback, stripping every English
    stop word would also rewrite a perfectly valid topic such as ``Compare
    \"causal inference\" with representation learning``.  Apply the compact
    provider form only when the input contains recognizable request/report
    boilerplate; otherwise retain the user's topic verbatim for auditability.
    """

    raw = " ".join(str(value or "").replace("\u3000", " ").split()).strip()
    if not raw:
        return ""
    normalized = unicodedata.normalize("NFKC", raw).casefold()
    if _ENGLISH_REQUEST_PREFIX_PATTERN.search(normalized) or _ENGLISH_REPORT_SUFFIX_PATTERN.search(normalized):
        return compact_scholarly_query(raw, max_terms=max_terms)
    if re.search(r"\b(?:papers?|studies|literature|research)\s+(?:about|on|regarding)\b", normalized):
        return compact_scholarly_query(raw, max_terms=max_terms)
    cjk = " ".join(re.findall(r"[\u3400-\u9fff]+", normalized))
    if any(phrase in cjk for phrase in (*_CJK_QUERY_BOILERPLATE, *_CJK_REPORT_BOILERPLATE)):
        return compact_scholarly_query(raw, max_terms=max_terms)
    return raw


def plan_discovery_query(query: DiscoveryQuery) -> DiscoveryQuery:
    if query.paper_title:
        return query.model_copy(deep=True)
    topic = compact_scholarly_query(query.topic or query.query_text)
    return query.model_copy(update={"topic": topic})


def heuristic_query_variants(value: str) -> list[str]:
    """Build field-agnostic contiguous windows without inventing terminology."""

    compact = compact_scholarly_query(value, max_terms=16)
    tokens = compact.split()
    if len(tokens) <= 4:
        return []
    window = max(4, min(8, (len(tokens) + 1) // 2))
    variants = [" ".join(tokens[:window]), " ".join(tokens[-window:])]
    return list(dict.fromkeys(variant for variant in variants if variant != compact))


def overlap(expected: set[str], actual: set[str]) -> float:
    if not expected:
        return 0.0
    return len(expected & actual) / len(expected)


def _merge_candidate(record: PaperRecord, candidate: PaperCandidate) -> None:
    record.merged_providers = list(dict.fromkeys([*record.merged_providers, candidate.provider]))
    record.identifiers.update({key: value for key, value in candidate.identifiers.items() if key not in record.identifiers})
    if len(candidate.abstract) > len(record.abstract):
        record.abstract = candidate.abstract
    # Open-access state and its selected document URL form one acquisition
    # decision.  A later provider that supplies a verified OA PDF must upgrade
    # both fields together, regardless of provider completion order.  Once a
    # verified OA source is known, an unverified/closed source must never
    # replace it or downgrade the paper-level OA state.
    candidate_has_verified_pdf = candidate.is_open_access is True and bool(candidate.pdf_url)
    record_has_verified_pdf = record.is_open_access is True and bool(record.pdf_url)
    if candidate_has_verified_pdf:
        record.pdf_url = candidate.pdf_url
        record.is_open_access = True
    elif not record_has_verified_pdf and not record.pdf_url and candidate.pdf_url:
        record.pdf_url = candidate.pdf_url
    if candidate.is_open_access is True:
        record.is_open_access = True
    elif record.is_open_access is None and candidate.is_open_access is False:
        record.is_open_access = False
    if not record.source_url and candidate.source_url:
        record.source_url = candidate.source_url
    if not record.venue and candidate.venue:
        record.venue = candidate.venue
    if record.citation_count is None or (candidate.citation_count or 0) > record.citation_count:
        record.citation_count = candidate.citation_count
    if candidate.source_rank and (record.source_rank is None or candidate.source_rank < record.source_rank):
        record.source_rank = candidate.source_rank
    source_queries = list(record.raw_metadata.get("source_queries") or [])
    for value in (record.source_query, candidate.source_query):
        if value and value not in source_queries:
            source_queries.append(value)
    observations = rank_observations(record)
    for observation in rank_observations(candidate):
        key = (
            str(observation["provider"]),
            str(observation["route"]),
            observation["query_variant_index"],
        )
        existing = next(
            (
                item
                for item in observations
                if (
                    str(item["provider"]),
                    str(item["route"]),
                    item["query_variant_index"],
                )
                == key
            ),
            None,
        )
        if existing is None:
            observations.append(observation)
        elif int(observation["rank"]) < int(existing["rank"]):
            existing["rank"] = int(observation["rank"])
    record.raw_metadata = {
        **record.raw_metadata,
        "source_queries": source_queries,
        "rank_observations": observations,
        "retrieval_routes": sorted({str(item["route"]) for item in observations}),
    }
    record.categories = list(dict.fromkeys([*record.categories, *candidate.categories]))
    known_authors = {normalize_person_name(author.name) for author in record.authors}
    for author in candidate.authors:
        if normalize_person_name(author.name) not in known_authors:
            record.authors.append(author)


def _looks_like_preprint(paper: PaperRecord) -> bool:
    if "arxiv" in paper.identifiers and not paper.venue:
        return True
    metadata_type = str(paper.raw_metadata.get("type") or "").casefold()
    return metadata_type in {"posted-content", "preprint"}
