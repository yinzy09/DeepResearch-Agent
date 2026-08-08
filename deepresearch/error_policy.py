"""Category-level error disclosure policy for API and durable run boundaries."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PublicError:
    category: str
    detail: str
    retryable: bool


def redact_diagnostic(value: object, *, limit: int = 500) -> str:
    """Redact common credential forms before a diagnostic crosses a trust boundary."""

    message = str(value or "").strip()
    message = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", message)
    message = re.sub(r"(?i)(https?://)[^\s/@:]+:[^\s/@]+@", r"\1[REDACTED]@", message)
    message = re.sub(
        r"(?i)([\"']?\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|passwd|secret|mailto)\b[\"']?\s*[=:]\s*)"
        r"(?:\"[^\"]*\"|'[^']*'|[^&\s,;}]+)",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(r"\b(?:sk|pk)-[A-Za-z0-9_-]{12,}\b", "[REDACTED_KEY]", message)
    return message[: max(1, int(limit))]


def public_error(exc: BaseException, *, operation: str = "operation") -> PublicError:
    """Classify an exception without exposing provider messages, URLs, or secrets."""

    type_name = type(exc).__name__
    normalized = type_name.casefold()
    safe_operation = " ".join(str(operation or "operation").split())[:80] or "operation"

    if type_name == "ResearchBudgetExceeded":
        return PublicError("budget_exhausted", str(exc)[:500], False)
    if type_name == "ResearchRunCancelled":
        return PublicError("cancelled", "The research run was cancelled.", False)
    if "timeout" in normalized:
        return PublicError("upstream_timeout", f"{safe_operation} timed out; retry is safe.", True)
    if any(token in normalized for token in ("authentication", "unauthorized", "permission", "forbidden")):
        return PublicError(
            "upstream_authentication_failed",
            f"{safe_operation} could not authenticate with an upstream service.",
            False,
        )
    if any(token in normalized for token in ("connection", "network", "dns", "socket", "http", "unavailable")):
        return PublicError("upstream_unavailable", f"{safe_operation} could not reach an upstream service.", True)
    if any(token in normalized for token in ("validation", "value", "json", "parse")):
        return PublicError("invalid_upstream_response", f"{safe_operation} received an invalid response.", False)
    return PublicError("internal_error", f"{safe_operation} failed. Use the request or run ID for support.", False)
