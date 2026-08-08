"""Provider-neutral backward-citation expansion with bounded graph traversal."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Iterable

from pydantic import BaseModel, Field

from deepresearch.application.discovery import (
    annotate_retrieval_candidates,
    fuse_candidates,
    rank_papers,
    same_paper,
    screen_paper,
)
from deepresearch.domain import DiscoveryQuery, PaperCandidate, PaperRecord, ProviderSearchResult


class CitationExpansionOutcome(BaseModel):
    papers: list[PaperRecord] = Field(default_factory=list)
    provider_counts: dict[str, int] = Field(default_factory=dict)
    provider_errors: dict[str, str] = Field(default_factory=dict)
    provider_skipped_invalid_items: dict[str, int] = Field(default_factory=dict)
    rounds_completed: int = 0


class CitationExpansionService:
    def __init__(self, connectors: Iterable[Any], *, max_workers: int = 2) -> None:
        self.connectors = [connector for connector in connectors if callable(getattr(connector, "expand_citations", None))]
        self.max_workers = max(1, min(max_workers, max(len(self.connectors), 1)))

    def expand(
        self,
        seeds: list[PaperRecord],
        query: DiscoveryQuery,
        *,
        depth: int = 1,
        max_candidates: int = 50,
        ranking_queries: Iterable[str] | None = None,
    ) -> CitationExpansionOutcome:
        if depth <= 0 or max_candidates <= 0 or not seeds or not self.connectors:
            return CitationExpansionOutcome()
        known_records = list(seeds)
        frontier = list(seeds)
        expanded: list[PaperRecord] = []
        counts: dict[str, int] = {}
        errors: dict[str, str] = {}
        skipped_invalid_items: dict[str, int] = {}
        rounds_completed = 0
        for _ in range(min(depth, 2)):
            remaining = max_candidates - len(expanded)
            if remaining <= 0 or not frontier:
                break
            results = self._expand_all(frontier, query, remaining)
            raw: list[PaperCandidate] = []
            for result in results:
                counts[result.provider] = counts.get(result.provider, 0) + len(result.candidates)
                if result.error_type:
                    errors[result.provider] = result.error_message or result.error_type
                if result.skipped_invalid_items:
                    skipped_invalid_items[result.provider] = (
                        skipped_invalid_items.get(result.provider, 0) + result.skipped_invalid_items
                    )
                raw.extend(
                    annotate_retrieval_candidates(
                        result.candidates,
                        provider=result.provider,
                        route="citation",
                        source_query=query.bibliographic_query,
                        query_variant_index=None,
                    )
                )
            fused = fuse_candidates(raw)
            screened = [
                paper
                for paper in fused
                if not any(same_paper(known, paper) for known in known_records) and screen_paper(paper, query)[0]
            ]
            frontier = rank_papers(
                screened,
                query,
                ranking_queries=ranking_queries,
                require_topic_match=True,
                allow_nonlexical_routes=True,
            )[:remaining]
            for paper in frontier:
                known_records.append(paper)
                paper.inclusion_reason = "backward_citation_expansion"
            expanded.extend(frontier)
            rounds_completed += 1
        return CitationExpansionOutcome(
            papers=expanded,
            provider_counts=counts,
            provider_errors=errors,
            provider_skipped_invalid_items=skipped_invalid_items,
            rounds_completed=rounds_completed,
        )

    def _expand_all(
        self,
        seeds: list[PaperRecord],
        query: DiscoveryQuery,
        limit: int,
    ) -> list[ProviderSearchResult]:
        results: dict[str, ProviderSearchResult] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="citation-source") as executor:
            futures = {
                executor.submit(connector.expand_citations, seeds, query, limit): connector
                for connector in self.connectors
            }
            for future in as_completed(futures):
                connector = futures[future]
                try:
                    results[connector.name] = future.result()
                except Exception as exc:
                    results[connector.name] = ProviderSearchResult(
                        provider=connector.name,
                        error_type=type(exc).__name__,
                        error_message=f"{type(exc).__name__}: citation expansion failed",
                    )
        return [results[connector.name] for connector in self.connectors]
