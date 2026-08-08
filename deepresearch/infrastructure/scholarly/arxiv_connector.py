"""arXiv Atom API connector without a third-party API wrapper."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

import requests
from defusedxml import ElementTree

from deepresearch.domain import AuthorRef, DiscoveryQuery, PaperCandidate, ProviderSearchResult

from .base import RequestRateLimiter, compact_error, get_with_backoff, invalid_payload_error, map_candidate_items, redact_url


ATOM = "http://www.w3.org/2005/Atom"
ARXIV = "http://arxiv.org/schemas/atom"


class ArxivConnector:
    name = "arxiv"

    def __init__(self, *, session: requests.Session | None = None, timeout_seconds: float = 20.0) -> None:
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.rate_limiter = RequestRateLimiter(float(os.getenv("ARXIV_MIN_INTERVAL_SECONDS", "3.0")))

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        """Run the strict query, then one bounded same-terms fallback if needed.

        The phrase-based expression remains the production default.  arXiv's
        Atom endpoint can legitimately return no rows for an otherwise useful
        topic when several exact phrases are combined with ``AND``.  In that
        case we issue at most one term-level query, preserving title, author,
        category and year filters, and merge the two result lists locally.
        """

        primary_expression = self._expression(query)
        primary = self.search_expression(
            primary_expression,
            max_results=query.max_results,
            year_from=query.year_from,
            year_to=query.year_to,
        )
        # A transport or payload failure is not a signal to broaden the
        # search.  The caller gets the original provider failure unchanged.
        if primary.error_type:
            return primary

        bounded_results = max(1, min(int(query.max_results), 200))
        if len(primary.candidates) >= _fallback_threshold(bounded_results):
            return primary

        fallback_expression = _term_level_expression(query)
        # Title-only (and other already term-level) expressions have no useful
        # alternate route.  This guard also makes the second request bound
        # explicit when a future expression builder changes.
        if not fallback_expression or fallback_expression == primary_expression:
            return primary

        fallback = self.search_expression(
            fallback_expression,
            max_results=query.max_results,
            year_from=query.year_from,
            year_to=query.year_to,
        )
        traces = _query_route_traces("primary", primary_expression, primary.query_trace)
        traces.extend(_query_route_traces("fallback", fallback_expression, fallback.query_trace))
        traces = list(dict.fromkeys(traces))

        if fallback.error_type:
            # Keep usable strict-query results.  The failed fallback is
            # observable through route_errors, but does not turn a successful
            # provider call into a reported provider failure.
            return primary.model_copy(
                update={
                    "elapsed_seconds": primary.elapsed_seconds + fallback.elapsed_seconds,
                    "query_trace": traces,
                    "skipped_invalid_items": primary.skipped_invalid_items
                    + fallback.skipped_invalid_items,
                    "route_errors": {
                        **primary.route_errors,
                        "arxiv_fallback": f"{fallback.error_type}: {fallback.error_message or fallback.error_type}"[:500],
                    },
                }
            )

        return ProviderSearchResult(
            provider=self.name,
            candidates=_deduplicate_candidates(
                [*primary.candidates, *fallback.candidates],
                limit=bounded_results,
            ),
            elapsed_seconds=primary.elapsed_seconds + fallback.elapsed_seconds,
            query_trace=traces,
            skipped_invalid_items=primary.skipped_invalid_items + fallback.skipped_invalid_items,
            route_errors={**primary.route_errors, **fallback.route_errors},
        )

    def search_expression(
        self,
        expression: str,
        *,
        max_results: int,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> ProviderSearchResult:
        """Execute an already-structured arXiv expression through the same safe transport."""

        started = perf_counter()
        bounded_results = max(1, min(int(max_results), 200))
        params = {
            "search_query": expression,
            "start": 0,
            "max_results": min(bounded_results * 2, 200),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        try:
            response = get_with_backoff(
                self.session,
                "https://export.arxiv.org/api/query",
                params=params,
                timeout=self.timeout_seconds,
                limiter=self.rate_limiter,
                headers={"User-Agent": "DeepResearch/2.0 scholarly-discovery"},
            )
            response.raise_for_status()
            if len(response.content) > 10 * 1024 * 1024:
                raise ValueError("arXiv response exceeds the 10 MB metadata limit")
            root = ElementTree.fromstring(response.content)
            mapped, skipped_invalid_items = map_candidate_items(
                root.findall(f"{{{ATOM}}}entry"),
                self.map_entry,
            )
            candidates: list[PaperCandidate] = []
            for candidate in mapped:
                if year_from and candidate.year and candidate.year < year_from:
                    continue
                if year_to and candidate.year and candidate.year > year_to:
                    continue
                candidates.append(candidate)
                if len(candidates) >= bounded_results:
                    break
            error_type, error_message = invalid_payload_error(mapped, skipped_invalid_items)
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
                query_trace=[expression],
                error_type=type(exc).__name__,
                error_message=compact_error(exc),
            )

    @staticmethod
    def _expression(query: DiscoveryQuery) -> str:
        clauses: list[str] = []
        if query.paper_title:
            clauses.append(f'ti:"{_escape(query.paper_title)}"')
        else:
            clauses.extend(f'all:"{_escape(phrase)}"' for phrase in _concept_phrases(query.topic or query.query_text))
        if query.author:
            clauses.append(f'au:"{_escape(query.author)}"')
        if query.categories:
            category_clause = " OR ".join(f"cat:{_escape(value)}" for value in query.categories[:10])
            clauses.append(f"({category_clause})")
        return " AND ".join(clauses)

    @classmethod
    def map_entry(cls, entry: Any, *, rank: int) -> PaperCandidate:
        entry_id = _text(entry, ATOM, "id")
        arxiv_id = urlparse(entry_id).path.rstrip("/").split("/")[-1]
        published = _text(entry, ATOM, "published")
        year = None
        try:
            year = datetime.fromisoformat(published.replace("Z", "+00:00")).year if published else None
        except ValueError:
            year = None
        authors = [
            AuthorRef(name=name)
            for node in entry.findall(f"{{{ATOM}}}author")
            if (name := _text(node, ATOM, "name"))
        ]
        categories = [str(node.attrib.get("term") or "") for node in entry.findall(f"{{{ATOM}}}category") if node.attrib.get("term")]
        pdf_url = None
        for link in entry.findall(f"{{{ATOM}}}link"):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href")
                break
        doi = _text(entry, ARXIV, "doi")
        return PaperCandidate(
            provider=cls.name,
            provider_id=arxiv_id or entry_id,
            title=_text(entry, ATOM, "title"),
            abstract=_text(entry, ATOM, "summary"),
            year=year,
            authors=authors,
            venue=_text(entry, ARXIV, "journal_ref") or None,
            identifiers={key: value for key, value in {"arxiv": arxiv_id, "doi": doi}.items() if value},
            source_url=entry_id or None,
            pdf_url=pdf_url,
            categories=categories,
            is_open_access=True,
            source_rank=rank,
            raw_metadata={"comment": _text(entry, ARXIV, "comment") or None},
        )


def _text(node: Any, namespace: str, name: str) -> str:
    child = node.find(f"{{{namespace}}}{name}")
    return " ".join(str(child.text or "").split()) if child is not None else ""


def _escape(value: str) -> str:
    return str(value).replace('"', " ").strip()


def _concept_phrases(value: str) -> list[str]:
    tokens = [token for token in str(value or "").split() if token][:6]
    if not tokens:
        return [str(value or "").strip()]
    if len(tokens) <= 3:
        return [" ".join(tokens)]
    phrases: list[str] = []
    index = 0
    if len(tokens) % 2 == 1:
        phrases.append(" ".join(tokens[:3]))
        index = 3
    while index < len(tokens):
        phrases.append(" ".join(tokens[index : index + 2]))
        index += 2
    return phrases


def _term_level_expression(query: DiscoveryQuery) -> str:
    """Render the bounded A/B term-level alternative for a discovery query.

    This deliberately changes only multi-token concept phrase adjacency.  All
    bibliographic constraints accepted by :meth:`ArxivConnector._expression`
    remain intact, so the fallback cannot silently widen a title, author,
    category or year-filtered request.
    """

    clauses: list[str] = []
    if query.paper_title:
        clauses.append(f'ti:"{_escape(query.paper_title)}"')
    else:
        tokens = [token for token in str(query.topic or query.query_text or "").split() if token][:6]
        clauses.extend(f'all:"{_escape(token)}"' for token in tokens)
    if query.author:
        clauses.append(f'au:"{_escape(query.author)}"')
    if query.categories:
        category_clause = " OR ".join(f"cat:{_escape(value)}" for value in query.categories[:10])
        clauses.append(f"({category_clause})")
    return " AND ".join(clauses)


def _fallback_threshold(max_results: int) -> int:
    """Number of strict results considered sufficient for the primary route."""

    bounded = max(1, min(int(max_results), 200))
    # For the normal 20-paper route this is three papers; small requests still
    # require at least one strict result before skipping the fallback.
    return max(1, min(3, bounded // 4))


def _deduplicate_candidates(
    candidates: list[PaperCandidate], *, limit: int
) -> list[PaperCandidate]:
    seen: set[str] = set()
    merged: list[PaperCandidate] = []
    for candidate in candidates:
        identity = candidate.identity_key
        if identity in seen:
            continue
        seen.add(identity)
        merged.append(candidate)
        if len(merged) >= limit:
            break
    return merged


def _query_route_traces(route: str, expression: str, traces: list[str]) -> list[str]:
    """Expose route provenance without persisting raw search expressions."""

    digest = hashlib.sha256(expression.encode("utf-8")).hexdigest()[:16]
    rendered = [f"arxiv_query_route={route}; expression_sha256={digest}"]
    # Keep the provider endpoint useful for diagnostics while redacting the
    # search expression itself.  Error paths may contain a plain expression;
    # those are intentionally omitted from the durable trace.
    for value in traces:
        parsed = urlparse(str(value or ""))
        if parsed.scheme not in {"http", "https"}:
            continue
        rendered.append(
            redact_url(
                str(value),
                sensitive_parameters={
                    "search_query",
                    "query",
                    "q",
                    "api_key",
                    "apikey",
                    "key",
                    "mailto",
                    "token",
                    "access_token",
                },
            )
        )
    return rendered
