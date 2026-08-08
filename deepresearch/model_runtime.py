"""Shared runtime settings for OpenAI-compatible chat models."""

from __future__ import annotations

import os
from typing import Any, Literal, cast

from deepresearch.model_providers import chat_provider_name


StructuredOutputMethod = Literal["function_calling", "json_mode", "json_schema"]
_STRUCTURED_OUTPUT_METHODS = {"function_calling", "json_mode", "json_schema"}
_RETRYABLE_HTTP_STATUSES = {408, 409, 425, 429}
_RETRYABLE_ERROR_TYPES = {
    "APIConnectionError",
    "APITimeoutError",
    "ConnectionError",
    "InternalServerError",
    "RateLimitError",
    "TimeoutError",
}
_PERMANENT_ERROR_TYPES = {
    "AuthenticationError",
    "BadRequestError",
    "NotFoundError",
    "PermissionDeniedError",
    "UnprocessableEntityError",
}


def structured_output_method() -> StructuredOutputMethod:
    """Return the configured LangChain structured-output transport."""
    if chat_provider_name() == "ustc":
        value = os.getenv("USTC_STRUCTURED_OUTPUT_METHOD", "json_mode").strip().lower()
    else:
        value = os.getenv("STRUCTURED_OUTPUT_METHOD", "function_calling").strip().lower()
    if value not in _STRUCTURED_OUTPUT_METHODS:
        value = "function_calling"
    return cast(StructuredOutputMethod, value)


def model_request_timeout_seconds() -> float:
    """Bound a single model request so a provider cannot stall a run indefinitely."""
    if chat_provider_name() == "ustc":
        return _bounded_float_env(
            "USTC_MODEL_REQUEST_TIMEOUT_SECONDS", default=90.0, minimum=5.0, maximum=300.0
        )
    return _bounded_float_env("MODEL_REQUEST_TIMEOUT_SECONDS", default=60.0, minimum=5.0, maximum=300.0)


def model_max_retries() -> int:
    """Keep provider retries bounded at the application boundary."""
    if chat_provider_name() == "ustc":
        raw = os.getenv("USTC_MODEL_MAX_RETRIES", "1").strip()
    else:
        raw = os.getenv("MODEL_MAX_RETRIES", "1").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 1
    return max(0, min(value, 5))


def chat_model_transport_kwargs() -> dict[str, object]:
    kwargs: dict[str, object] = {
        "timeout": model_request_timeout_seconds(),
        "max_retries": model_max_retries(),
    }
    ustc = chat_provider_name() == "ustc"
    enable_thinking = _optional_bool_env(
        "USTC_MODEL_ENABLE_THINKING" if ustc else "MODEL_ENABLE_THINKING"
    )
    extra_body: dict[str, object] = {}
    if enable_thinking is not None:
        extra_body["enable_thinking"] = enable_thinking
    if ustc:
        # These are LiteLLM gateway controls exposed by the USTC OpenAPI.  They
        # remain independent from the client's small bounded retry allowance.
        # Keeping gateway retries at zero prevents nested retry multiplication,
        # while one client retry can absorb a transient HTTP 429/5xx response.
        extra_body["num_retries"] = _bounded_int_env(
            "USTC_GATEWAY_NUM_RETRIES", default=0, minimum=0, maximum=5
        )
        extra_body["caching"] = _bool_env("USTC_GATEWAY_CACHING", default=False)
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs


def chat_model_transport_public_configuration() -> dict[str, object]:
    """Return the active chat transport policy without credentials or URLs."""

    kwargs = chat_model_transport_kwargs()
    extra_body = dict(kwargs.get("extra_body") or {})
    return {
        "provider": chat_provider_name(),
        "request_timeout_seconds": float(kwargs["timeout"]),
        "client_max_retries": int(kwargs["max_retries"]),
        "gateway_num_retries": (
            int(extra_body["num_retries"]) if "num_retries" in extra_body else None
        ),
        "gateway_caching": (
            bool(extra_body["caching"]) if "caching" in extra_body else None
        ),
    }


def model_http_status(exc: BaseException) -> int | None:
    """Extract an HTTP status without inspecting or exposing response content."""

    for candidate in (exc, getattr(exc, "response", None)):
        if candidate is None:
            continue
        raw_status = getattr(candidate, "status_code", None)
        try:
            status = int(raw_status)
        except (TypeError, ValueError):
            continue
        if 100 <= status <= 599:
            return status
    return None


def model_error_retryable(exc: BaseException) -> bool:
    """Apply the bounded transport retry policy to a provider exception.

    OpenAI-compatible clients receive ``max_retries`` from
    :func:`chat_model_transport_kwargs`.  This classifier mirrors the statuses
    that are safe to retry for telemetry and component lifecycle decisions.
    Billing/authentication failures such as HTTP 402 are deliberately not
    retryable; rate limits and server-side 5xx failures remain retryable only
    within that configured transport bound.
    """

    status = model_http_status(exc)
    if status is not None:
        return status in _RETRYABLE_HTTP_STATUSES or 500 <= status <= 599
    return type(exc).__name__ in _RETRYABLE_ERROR_TYPES


def model_error_disables_component(exc: BaseException) -> bool:
    """Return whether repeated calls would be predictably futile for this run."""

    status = model_http_status(exc)
    if status is not None:
        return 400 <= status <= 499 and not model_error_retryable(exc)
    return type(exc).__name__ in _PERMANENT_ERROR_TYPES


def safe_model_error_observation(exc: BaseException) -> dict[str, Any]:
    """Return serializable provider-error telemetry with no prompt, body, or key."""

    return {
        "exception_type": type(exc).__name__,
        "http_status": model_http_status(exc),
        "retryable": model_error_retryable(exc),
    }


def safe_model_error_label(exc: BaseException) -> str:
    """Format a stable diagnostic label that cannot contain provider payloads."""

    observation = safe_model_error_observation(exc)
    status = observation["http_status"]
    status_label = f"http_{status}" if status is not None else "http_unknown"
    retry_label = "retryable" if observation["retryable"] else "non_retryable"
    return f"{observation['exception_type']}:{status_label}:{retry_label}"


def _bounded_float_env(name: str, *, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError:
        value = default
    return max(minimum, min(value, maximum))


def _bounded_int_env(name: str, *, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError:
        value = default
    return max(minimum, min(value, maximum))


def _bool_env(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _optional_bool_env(name: str) -> bool | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() in {"1", "true", "yes", "on"}
