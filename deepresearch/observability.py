"""Low-cardinality operational metrics with no user/query labels."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest


HTTP_REQUESTS = Counter(
    "deepresearch_http_requests_total",
    "HTTP requests by route, method, and status.",
    ("route", "method", "status"),
)
HTTP_DURATION = Histogram(
    "deepresearch_http_request_duration_seconds",
    "HTTP request duration by route and method.",
    ("route", "method"),
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
CONNECTOR_REQUESTS = Counter(
    "deepresearch_connector_requests_total",
    "Scholarly connector result batches by provider and outcome.",
    ("provider", "outcome"),
)
CONNECTOR_CANDIDATES = Counter(
    "deepresearch_connector_candidates_total",
    "Candidates returned by scholarly providers.",
    ("provider",),
)
CONNECTOR_SKIPPED_INVALID = Counter(
    "deepresearch_connector_skipped_invalid_records_total",
    "Invalid scholarly records skipped at provider boundaries.",
    ("provider",),
)
RERANK_REQUESTS = Counter(
    "deepresearch_rerank_requests_total",
    "Managed rerank requests by outcome.",
    ("outcome",),
)
RERANK_DURATION = Histogram(
    "deepresearch_rerank_duration_seconds",
    "Managed rerank request duration.",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 60),
)
RUNS = Counter(
    "deepresearch_runs_total",
    "Durable research runs by terminal outcome.",
    ("status",),
)
RUN_DURATION = Histogram(
    "deepresearch_run_duration_seconds",
    "Durable research run duration by terminal outcome.",
    ("status",),
    buckets=(0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 900, 1800, 3600),
)
RUN_PAPERS = Histogram(
    "deepresearch_run_papers",
    "Papers materialized by completed runs.",
    buckets=(0, 1, 3, 5, 10, 20, 50, 100, 200),
)
WORKER_IN_FLIGHT = Gauge("deepresearch_worker_in_flight", "Research runs currently held by this worker process.")


def observe_http(route: str, method: str, status: int, duration_seconds: float) -> None:
    safe_route = route if route.startswith("/") else "unmatched"
    HTTP_REQUESTS.labels(safe_route, method, str(status)).inc()
    HTTP_DURATION.labels(safe_route, method).observe(max(duration_seconds, 0.0))


def observe_connector(
    provider: str,
    candidate_count: int,
    *,
    failed: bool,
    skipped_invalid_items: int = 0,
) -> None:
    safe_provider = provider[:80] or "unknown"
    CONNECTOR_REQUESTS.labels(safe_provider, "error" if failed else "success").inc()
    CONNECTOR_CANDIDATES.labels(safe_provider).inc(max(candidate_count, 0))
    CONNECTOR_SKIPPED_INVALID.labels(safe_provider).inc(max(skipped_invalid_items, 0))


def observe_run(status: str, duration_seconds: float, paper_count: int = 0) -> None:
    outcome = status if status in {"completed", "failed", "cancelled"} else "other"
    RUNS.labels(outcome).inc()
    RUN_DURATION.labels(outcome).observe(max(duration_seconds, 0.0))
    if outcome == "completed":
        RUN_PAPERS.observe(max(paper_count, 0))


def observe_rerank(succeeded: bool, duration_seconds: float) -> None:
    RERANK_REQUESTS.labels("success" if succeeded else "error").inc()
    RERANK_DURATION.observe(max(duration_seconds, 0.0))


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
