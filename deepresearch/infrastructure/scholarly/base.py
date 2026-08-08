"""Shared connector protocol and mapping helpers."""

from __future__ import annotations

import threading
import time
from datetime import date, datetime
from typing import Any, Callable, Iterable, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from deepresearch.domain import DiscoveryQuery, PaperCandidate, ProviderSearchResult
from deepresearch.error_policy import redact_diagnostic


class ScholarlyConnector(Protocol):
    name: str

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult: ...


class RequestRateLimiter:
    """Process-local spacing for public scholarly APIs.

    It does not pretend to be a distributed quota manager.  Its purpose is to
    prevent a single worker from accidentally bursting repeated list queries.
    """

    def __init__(self, minimum_interval_seconds: float) -> None:
        self.minimum_interval_seconds = max(float(minimum_interval_seconds), 0.0)
        self._lock = threading.Lock()
        self._last_request_at = 0.0

    def wait(self) -> None:
        with self._lock:
            remaining = self.minimum_interval_seconds - (time.monotonic() - self._last_request_at)
            if remaining > 0:
                time.sleep(remaining)
            self._last_request_at = time.monotonic()


def map_candidate_items(
    items: Iterable[Any],
    mapper: Callable[..., PaperCandidate],
    *,
    start_rank: int = 1,
) -> tuple[list[PaperCandidate], int]:
    """Map untrusted provider rows without allowing one bad row to poison a batch."""

    candidates: list[PaperCandidate] = []
    skipped_invalid_items = 0
    for offset, item in enumerate(items):
        try:
            candidate = mapper(item, rank=start_rank + offset)
        except Exception:
            skipped_invalid_items += 1
            continue
        if not candidate.title.strip():
            skipped_invalid_items += 1
            continue
        candidates.append(candidate)
    return candidates, skipped_invalid_items


def invalid_payload_error(
    candidates: list[PaperCandidate],
    skipped_invalid_items: int,
) -> tuple[str | None, str | None]:
    """Treat an entirely malformed non-empty batch as a provider failure."""

    if skipped_invalid_items > 0 and not candidates:
        return "InvalidProviderPayload", f"provider returned {skipped_invalid_items} invalid scholarly records"
    return None, None


def get_with_backoff(
    session: Any,
    url: str,
    *,
    limiter: RequestRateLimiter | None = None,
    max_attempts: int = 3,
    **kwargs: Any,
) -> Any:
    """Issue a GET with bounded Retry-After/exponential backoff.

    Only transient 429 and 5xx responses are retried.  The final response is
    returned so each connector keeps ownership of normal status handling.
    """

    response = None
    for attempt in range(max(1, max_attempts)):
        if limiter:
            limiter.wait()
        response = session.get(url, **kwargs)
        if response.status_code != 429 and response.status_code < 500:
            return response
        if attempt + 1 >= max_attempts:
            return response
        retry_after = response.headers.get("Retry-After") if getattr(response, "headers", None) else None
        try:
            delay = float(retry_after) if retry_after is not None else 0.5 * (2**attempt)
        except (TypeError, ValueError):
            delay = 0.5 * (2**attempt)
        time.sleep(min(max(delay, 0.1), 5.0))
    return response


def reconstruct_inverted_abstract(value: dict[str, list[int]] | None) -> str:
    if not value:
        return ""
    max_position = max((position for positions in value.values() for position in positions), default=-1)
    if max_position < 0:
        return ""
    tokens = [""] * (max_position + 1)
    for token, positions in value.items():
        for position in positions:
            if 0 <= position < len(tokens):
                tokens[position] = token
    return " ".join(token for token in tokens if token).strip()


def first_year(payload: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, (date, datetime)):
            return value.year
        if isinstance(value, dict):
            date_parts = value.get("date-parts") or []
            if date_parts and date_parts[0] and isinstance(date_parts[0][0], int):
                return date_parts[0][0]
        if isinstance(value, str) and len(value) >= 4 and value[:4].isdigit():
            return int(value[:4])
    return None


def compact_error(exc: Exception, limit: int = 500) -> str:
    return redact_diagnostic(str(exc).strip() or type(exc).__name__, limit=limit)


def redact_url(value: str, sensitive_parameters: set[str] | None = None) -> str:
    """Redact credentials and contact identifiers before persisting traces."""

    sensitive = sensitive_parameters or {"api_key", "apikey", "key", "mailto", "token", "access_token"}
    parts = urlsplit(str(value or ""))
    query = [
        (name, "[REDACTED]" if name.casefold() in sensitive else item)
        for name, item in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
