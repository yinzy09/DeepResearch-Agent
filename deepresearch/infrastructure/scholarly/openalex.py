"""OpenAlex Works API connector."""

from __future__ import annotations

import os
from time import perf_counter
from typing import Any

import requests

from deepresearch.credentials import api_credential
from deepresearch.domain import AuthorRef, DiscoveryQuery, PaperCandidate, PaperRecord, ProviderSearchResult

from .base import (
    RequestRateLimiter,
    compact_error,
    get_with_backoff,
    invalid_payload_error,
    map_candidate_items,
    reconstruct_inverted_abstract,
    redact_url,
)


class OpenAlexConnector:
    name = "openalex"

    def __init__(self, *, session: requests.Session | None = None, timeout_seconds: float = 12.0) -> None:
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.api_key = api_credential("OPENALEX_API_KEY")
        self.mailto = os.getenv("OPENALEX_MAILTO", "").strip()
        self.rate_limiter = RequestRateLimiter(float(os.getenv("OPENALEX_MIN_INTERVAL_SECONDS", "0.2")))
        self.semantic_search_enabled = _bool_env("OPENALEX_SEMANTIC_SEARCH_ENABLED", True)
        self.semantic_rate_limiter = RequestRateLimiter(
            float(os.getenv("OPENALEX_SEMANTIC_MIN_INTERVAL_SECONDS", "1.0"))
        )

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return self._search_works(
            query,
            search_parameter="search",
            search_value=query.bibliographic_query,
            result_limit=100,
            route="lexical",
            limiter=self.rate_limiter,
        )

    def search_semantic(self, query: DiscoveryQuery) -> ProviderSearchResult:
        """Run one native OpenAlex embedding search for a natural-language query."""

        if not self.semantic_search_enabled or query.paper_title:
            return ProviderSearchResult(provider=self.name)
        return self._search_works(
            query,
            search_parameter="search.semantic",
            search_value=query.query_text[:2000],
            result_limit=50,
            route="semantic",
            limiter=self.semantic_rate_limiter,
        )

    def _search_works(
        self,
        query: DiscoveryQuery,
        *,
        search_parameter: str,
        search_value: str,
        result_limit: int,
        route: str,
        limiter: RequestRateLimiter,
    ) -> ProviderSearchResult:
        started = perf_counter()
        params: dict[str, Any] = {
            search_parameter: search_value,
            "per-page": min(query.max_results, result_limit),
            "select": ",".join(
                [
                    "id",
                    "doi",
                    "display_name",
                    "publication_year",
                    "language",
                    "authorships",
                    "topics",
                    "concepts",
                    "abstract_inverted_index",
                    "cited_by_count",
                    "primary_location",
                    "best_oa_location",
                    "open_access",
                    "ids",
                    "referenced_works",
                    "relevance_score",
                ]
            ),
        }
        if self.api_key:
            params["api_key"] = self.api_key
        if self.mailto:
            params["mailto"] = self.mailto
        filters: list[str] = []
        if query.year_from:
            filters.append(f"from_publication_date:{query.year_from}-01-01")
        if query.year_to:
            filters.append(f"to_publication_date:{query.year_to}-12-31")
        institution_ids = self._resolve_institution_ids(query.organization) if query.organization else []
        if institution_ids:
            filters.append(f"authorships.institutions.id:{'|'.join(institution_ids)}")
        if not query.include_preprints:
            filters.append("type:!preprint")
        if filters:
            params["filter"] = ",".join(filters)
        try:
            response = get_with_backoff(
                self.session,
                "https://api.openalex.org/works",
                params=params,
                timeout=self.timeout_seconds,
                limiter=limiter,
            )
            response.raise_for_status()
            items = (response.json() or {}).get("results", []) or []
            candidates, skipped_invalid_items = map_candidate_items(items, self.map_work)
            for candidate in candidates:
                candidate.raw_metadata = {**candidate.raw_metadata, "retrieval_route": route}
            error_type, error_message = invalid_payload_error(candidates, skipped_invalid_items)
            return ProviderSearchResult(
                provider=self.name,
                candidates=candidates,
                elapsed_seconds=perf_counter() - started,
                query_trace=[redact_url(response.url)],
                skipped_invalid_items=skipped_invalid_items,
                error_type=error_type,
                error_message=error_message,
            )
        except Exception as exc:
            return ProviderSearchResult(
                provider=self.name,
                elapsed_seconds=perf_counter() - started,
                query_trace=[search_value],
                error_type=type(exc).__name__,
                error_message=compact_error(exc),
            )

    def expand_citations(
        self,
        seeds: list[PaperRecord],
        query: DiscoveryQuery,
        limit: int,
    ) -> ProviderSearchResult:
        started = perf_counter()
        referenced: list[str] = []
        for paper in seeds:
            for value in paper.raw_metadata.get("referenced_works", []) or []:
                work_id = str(value or "").rstrip("/").split("/")[-1]
                if work_id and work_id not in referenced:
                    referenced.append(work_id)
                if len(referenced) >= limit:
                    break
        if not referenced:
            return ProviderSearchResult(provider=self.name, elapsed_seconds=perf_counter() - started)
        params: dict[str, Any] = {
            "filter": f"openalex:{'|'.join(referenced[:limit])}",
            "per-page": min(limit, 100),
            "select": "id,doi,display_name,publication_year,language,authorships,topics,concepts,abstract_inverted_index,cited_by_count,primary_location,best_oa_location,open_access,ids,referenced_works",
            "api_key": self.api_key,
        }
        if self.mailto:
            params["mailto"] = self.mailto
        try:
            response = get_with_backoff(
                self.session,
                "https://api.openalex.org/works",
                params=params,
                timeout=self.timeout_seconds,
                limiter=self.rate_limiter,
            )
            response.raise_for_status()
            items = (response.json() or {}).get("results", []) or []
            candidates, skipped_invalid_items = map_candidate_items(items, self.map_work)
            for candidate in candidates:
                candidate.raw_metadata = {**candidate.raw_metadata, "citation_direction": "backward"}
            error_type, error_message = invalid_payload_error(candidates, skipped_invalid_items)
            return ProviderSearchResult(
                provider=self.name,
                candidates=candidates,
                elapsed_seconds=perf_counter() - started,
                query_trace=[redact_url(response.url)],
                skipped_invalid_items=skipped_invalid_items,
                error_type=error_type,
                error_message=error_message,
            )
        except Exception as exc:
            return ProviderSearchResult(
                provider=self.name,
                elapsed_seconds=perf_counter() - started,
                error_type=type(exc).__name__,
                error_message=compact_error(exc),
            )

    def _resolve_institution_ids(self, organization: str) -> list[str]:
        try:
            params = {"search": organization, "per-page": 3, "select": "id,display_name"}
            if self.api_key:
                params["api_key"] = self.api_key
            if self.mailto:
                params["mailto"] = self.mailto
            response = get_with_backoff(
                self.session,
                "https://api.openalex.org/institutions",
                params=params,
                timeout=self.timeout_seconds,
                limiter=self.rate_limiter,
            )
            response.raise_for_status()
            results = (response.json() or {}).get("results", []) or []
            return [str(item.get("id") or "").rstrip("/").split("/")[-1] for item in results if item.get("id")][:3]
        except Exception:
            return []

    @classmethod
    def map_work(cls, item: dict[str, Any], *, rank: int) -> PaperCandidate:
        authors: list[AuthorRef] = []
        for authorship in item.get("authorships", []) or []:
            author = authorship.get("author") or {}
            name = str(author.get("display_name") or "").strip()
            if not name:
                continue
            affiliations = [
                str(institution.get("display_name") or "").strip()
                for institution in authorship.get("institutions", []) or []
                if str(institution.get("display_name") or "").strip()
            ]
            authors.append(AuthorRef(name=name, orcid=author.get("orcid"), affiliations=affiliations))
        ids = item.get("ids") or {}
        identifiers = {
            key: value
            for key, value in {
                "doi": item.get("doi") or ids.get("doi"),
                "arxiv": ids.get("arxiv"),
                "openalex": item.get("id"),
                "pmid": ids.get("pmid"),
                "pmcid": ids.get("pmcid"),
            }.items()
            if value
        }
        topics = item.get("topics") or item.get("concepts") or []
        categories = [str(topic.get("display_name") or "").strip() for topic in topics if topic.get("display_name")]
        best_oa = item.get("best_oa_location") or {}
        primary = item.get("primary_location") or {}
        open_access = item.get("open_access") or {}
        source_url = primary.get("landing_page_url") or best_oa.get("landing_page_url") or item.get("id")
        pdf_url = best_oa.get("pdf_url")
        return PaperCandidate(
            provider=cls.name,
            provider_id=str(item.get("id") or "unknown"),
            title=str(item.get("display_name") or "").strip(),
            abstract=reconstruct_inverted_abstract(item.get("abstract_inverted_index")),
            year=item.get("publication_year"),
            language=item.get("language"),
            authors=authors,
            venue=str(((primary.get("source") or {}).get("display_name")) or "").strip() or None,
            identifiers=identifiers,
            source_url=source_url,
            pdf_url=pdf_url,
            citation_count=item.get("cited_by_count"),
            categories=categories,
            is_open_access=bool(open_access.get("is_oa")) if "is_oa" in open_access else None,
            source_rank=rank,
            source_query=None,
            raw_metadata={
                "type": item.get("type"),
                "referenced_works": item.get("referenced_works") or [],
                "provider_relevance_score": item.get("relevance_score"),
            },
        )


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}
