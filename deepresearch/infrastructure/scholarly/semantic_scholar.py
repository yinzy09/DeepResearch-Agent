"""Semantic Scholar Graph API connector."""

from __future__ import annotations

import os
from time import perf_counter
from typing import Any
from urllib.parse import quote

import requests

from deepresearch.credentials import api_credential
from deepresearch.domain import AuthorRef, DiscoveryQuery, PaperCandidate, PaperRecord, ProviderSearchResult

from .base import RequestRateLimiter, compact_error, get_with_backoff, invalid_payload_error, map_candidate_items, redact_url


class SemanticScholarConnector:
    name = "semantic_scholar"

    def __init__(self, *, session: requests.Session | None = None, timeout_seconds: float = 12.0) -> None:
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        default_interval = "0.1" if api_credential("SEMANTIC_SCHOLAR_API_KEY") else "1.0"
        self.rate_limiter = RequestRateLimiter(float(os.getenv("SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS", default_interval)))

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        started = perf_counter()
        params: dict[str, Any] = {
            "query": query.bibliographic_query,
            "limit": min(query.max_results, 100),
            "fields": "paperId,title,abstract,year,citationCount,authors,venue,fieldsOfStudy,externalIds,url,openAccessPdf,publicationTypes",
        }
        if query.year_from or query.year_to:
            if query.year_from and query.year_to and query.year_from == query.year_to:
                params["year"] = str(query.year_from)
            else:
                params["year"] = f"{query.year_from or ''}-{query.year_to or ''}"
        headers = {}
        api_key = api_credential("SEMANTIC_SCHOLAR_API_KEY")
        if api_key:
            headers["x-api-key"] = api_key
        try:
            response = get_with_backoff(
                self.session,
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params=params,
                headers=headers,
                timeout=self.timeout_seconds,
                limiter=self.rate_limiter,
            )
            response.raise_for_status()
            items = (response.json() or {}).get("data", []) or []
            candidates, skipped_invalid_items = map_candidate_items(items, self.map_paper)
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

    def expand_citations(
        self,
        seeds: list[PaperRecord],
        query: DiscoveryQuery,
        limit: int,
    ) -> ProviderSearchResult:
        started = perf_counter()
        candidates: list[PaperCandidate] = []
        traces: list[str] = []
        errors: list[str] = []
        skipped_invalid_items = 0
        headers = {}
        api_key = api_credential("SEMANTIC_SCHOLAR_API_KEY")
        if api_key:
            headers["x-api-key"] = api_key
        seed_ids = [identifier for paper in seeds if (identifier := self._paper_identifier(paper))]
        per_seed = max(1, min(100, (max(limit, 1) + max(len(seed_ids), 1) - 1) // max(len(seed_ids), 1)))
        for identifier in seed_ids[:10]:
            if len(candidates) >= limit:
                break
            try:
                response = get_with_backoff(
                    self.session,
                    f"https://api.semanticscholar.org/graph/v1/paper/{quote(identifier, safe='')}/references",
                    params={
                        "limit": per_seed,
                        "fields": "paperId,title,abstract,year,citationCount,authors,venue,fieldsOfStudy,externalIds,url,openAccessPdf",
                    },
                    headers=headers,
                    timeout=self.timeout_seconds,
                    limiter=self.rate_limiter,
                )
                response.raise_for_status()
                traces.append(redact_url(response.url))
                payloads = [row.get("citedPaper") or {} for row in (response.json() or {}).get("data", []) or []]
                mapped, skipped = map_candidate_items(
                    payloads,
                    self.map_paper,
                    start_rank=len(candidates) + 1,
                )
                skipped_invalid_items += skipped
                for candidate in mapped:
                    candidate.raw_metadata = {**candidate.raw_metadata, "citation_direction": "backward"}
                    candidates.append(candidate)
                    if len(candidates) >= limit:
                        break
            except Exception as exc:
                errors.append(compact_error(exc))
        invalid_error_type, invalid_error_message = invalid_payload_error(candidates, skipped_invalid_items)
        error_type = ("PartialProviderFailure" if candidates else "CitationExpansionError") if errors else invalid_error_type
        error_message = "; ".join(dict.fromkeys(errors))[:500] if errors else invalid_error_message
        return ProviderSearchResult(
            provider=self.name,
            candidates=candidates,
            elapsed_seconds=perf_counter() - started,
            query_trace=traces,
            skipped_invalid_items=skipped_invalid_items,
            error_type=error_type,
            error_message=error_message,
        )

    @staticmethod
    def _paper_identifier(paper: PaperRecord) -> str | None:
        if paper.identifiers.get("semantic_scholar"):
            return paper.identifiers["semantic_scholar"]
        for kind, prefix in (("doi", "DOI"), ("arxiv", "ARXIV"), ("pmid", "PMID"), ("pmcid", "PMCID")):
            if paper.identifiers.get(kind):
                return f"{prefix}:{paper.identifiers[kind]}"
        return None

    @classmethod
    def map_paper(cls, item: dict[str, Any], *, rank: int) -> PaperCandidate:
        external_ids = item.get("externalIds") or {}
        identifiers = {
            key: value
            for key, value in {
                "doi": external_ids.get("DOI"),
                "arxiv": external_ids.get("ArXiv"),
                "semantic_scholar": item.get("paperId"),
                "pmid": external_ids.get("PubMed"),
            }.items()
            if value
        }
        open_pdf = item.get("openAccessPdf") or {}
        authors = [
            AuthorRef(name=str(author.get("name") or "").strip())
            for author in item.get("authors", []) or []
            if str(author.get("name") or "").strip()
        ]
        return PaperCandidate(
            provider=cls.name,
            provider_id=str(item.get("paperId") or "unknown"),
            title=str(item.get("title") or "").strip(),
            abstract=str(item.get("abstract") or "").strip(),
            year=item.get("year"),
            authors=authors,
            venue=str(item.get("venue") or "").strip() or None,
            identifiers=identifiers,
            source_url=item.get("url"),
            pdf_url=open_pdf.get("url") if isinstance(open_pdf, dict) else None,
            citation_count=item.get("citationCount"),
            categories=[str(value) for value in item.get("fieldsOfStudy", []) or [] if value],
            is_open_access=bool(open_pdf.get("url")) if isinstance(open_pdf, dict) else None,
            source_rank=rank,
            raw_metadata={"corpus_id": external_ids.get("CorpusId")},
        )
