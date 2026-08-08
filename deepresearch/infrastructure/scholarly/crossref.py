"""Crossref REST API connector."""

from __future__ import annotations

import os
from time import perf_counter
from typing import Any

import requests

from deepresearch.domain import AuthorRef, DiscoveryQuery, PaperCandidate, ProviderSearchResult

from .base import RequestRateLimiter, compact_error, first_year, get_with_backoff, invalid_payload_error, map_candidate_items, redact_url


class CrossrefConnector:
    name = "crossref"

    def __init__(self, *, session: requests.Session | None = None, timeout_seconds: float = 12.0) -> None:
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.mailto = (os.getenv("CROSSREF_MAILTO") or os.getenv("OPENALEX_MAILTO") or "").strip()
        default_interval = "0.35" if self.mailto else "1.1"
        self.rate_limiter = RequestRateLimiter(float(os.getenv("CROSSREF_MIN_INTERVAL_SECONDS", default_interval)))

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        started = perf_counter()
        params: dict[str, Any] = {"rows": min(query.max_results, 100)}
        if self.mailto:
            params["mailto"] = self.mailto
        if query.paper_title:
            params["query.title"] = query.paper_title
        else:
            params["query.bibliographic"] = query.bibliographic_query
        if query.author:
            params["query.author"] = query.author
        filters: list[str] = []
        if query.year_from:
            filters.append(f"from-pub-date:{query.year_from}-01-01")
        if query.year_to:
            filters.append(f"until-pub-date:{query.year_to}-12-31")
        if filters:
            params["filter"] = ",".join(filters)
        agent_suffix = f" (mailto:{self.mailto})" if self.mailto else ""
        headers = {"User-Agent": f"DeepResearch/2.0{agent_suffix}"}
        try:
            response = get_with_backoff(
                self.session,
                "https://api.crossref.org/works",
                params=params,
                headers=headers,
                timeout=self.timeout_seconds,
                limiter=self.rate_limiter,
            )
            response.raise_for_status()
            items = ((response.json() or {}).get("message") or {}).get("items", []) or []
            candidates, skipped_invalid_items = map_candidate_items(items, self.map_work)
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
                query_trace=[query.bibliographic_query],
                error_type=type(exc).__name__,
                error_message=compact_error(exc),
            )

    @classmethod
    def map_work(cls, item: dict[str, Any], *, rank: int) -> PaperCandidate:
        title_values = item.get("title") or []
        title = str(title_values[0] if title_values else "").strip()
        authors = []
        for author in item.get("author", []) or []:
            name = " ".join(part for part in [author.get("given"), author.get("family")] if part).strip()
            if name:
                authors.append(AuthorRef(name=name, orcid=author.get("ORCID"), affiliations=[
                    str(affiliation.get("name") or "").strip()
                    for affiliation in author.get("affiliation", []) or []
                    if str(affiliation.get("name") or "").strip()
                ]))
        doi = item.get("DOI")
        links = item.get("link") or []
        pdf_url = next((link.get("URL") for link in links if "pdf" in str(link.get("content-type") or "").lower()), None)
        return PaperCandidate(
            provider=cls.name,
            provider_id=str(doi or item.get("URL") or title),
            title=title,
            abstract=str(item.get("abstract") or "").strip(),
            year=first_year(item, "published-print", "published-online", "issued", "created"),
            language=str(item.get("language") or "").strip() or None,
            authors=authors,
            venue=str((item.get("container-title") or [""])[0] or "").strip() or None,
            identifiers={"doi": doi} if doi else {},
            source_url=item.get("URL") or (f"https://doi.org/{doi}" if doi else None),
            pdf_url=pdf_url,
            citation_count=item.get("is-referenced-by-count"),
            categories=[str(value) for value in item.get("subject", []) or [] if value],
            source_rank=rank,
            raw_metadata={"type": item.get("type"), "publisher": item.get("publisher")},
        )
