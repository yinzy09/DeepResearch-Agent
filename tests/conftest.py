"""Hermetic defaults for the unit and component test suite."""

from __future__ import annotations

import os
from collections.abc import Iterator

import httpx
import pytest
import requests


_EXTERNAL_CREDENTIALS = (
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "EMBED_API_KEY",
    "OPENALEX_API_KEY",
    "SEMANTIC_SCHOLAR_API_KEY",
    "SILICONFLOW_API_KEY",
    "USTC_LLM_API_KEY",
)
_EXTERNAL_NETWORK_CONFIGURATION = (
    "DOCUMENT_TRUSTED_DNS_PROXY_NETWORKS",
    "DOCUMENT_CONNECT_TIMEOUT_SECONDS",
    "DOCUMENT_READ_TIMEOUT_SECONDS",
    "DOCUMENT_REQUEST_ATTEMPTS",
    "DOCUMENT_RETRY_BACKOFF_SECONDS",
    "DOCUMENT_INGEST_WORKERS",
)
_LOCAL_HTTP_HOSTS = {"testserver", "localhost", "127.0.0.1", "::1"}


def pytest_sessionstart(session: pytest.Session) -> None:
    """Remove real credentials before test modules are collected and imported."""

    for name in _EXTERNAL_CREDENTIALS:
        os.environ.pop(name, None)
    for name in _EXTERNAL_NETWORK_CONFIGURATION:
        os.environ.pop(name, None)
    os.environ.pop("QUERY_ALIAS_CONFIG", None)
    os.environ["DISCOVERY_LLM_QUERY_PLANNING_ENABLED"] = "false"
    os.environ["QUERY_ALIAS_ENABLE_CONFIG"] = "false"
    os.environ["EVIDENCE_DENSE_RETRIEVAL_ENABLED"] = "false"
    os.environ["SEMANTIC_SCHOLAR_SEARCH_ENABLED"] = "false"
    os.environ["SILICONFLOW_RERANK_ENABLED"] = "false"
    os.environ["MODEL_PROVIDER"] = "openai"
    os.environ["EMBED_PROVIDER"] = "openai"
    os.environ["RERANK_PROVIDER"] = "siliconflow"


@pytest.fixture(autouse=True)
def hermetic_external_runtime(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[None]:
    """Prevent ordinary tests from consuming credentials, quota, or the public network."""

    if request.node.get_closest_marker("external_network"):
        yield
        return

    for name in _EXTERNAL_CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    for name in _EXTERNAL_NETWORK_CONFIGURATION:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("QUERY_ALIAS_CONFIG", raising=False)
    monkeypatch.setenv("DISCOVERY_LLM_QUERY_PLANNING_ENABLED", "false")
    monkeypatch.setenv("QUERY_ALIAS_ENABLE_CONFIG", "false")
    monkeypatch.setenv("EVIDENCE_DENSE_RETRIEVAL_ENABLED", "false")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_SEARCH_ENABLED", "false")
    monkeypatch.setenv("SILICONFLOW_RERANK_ENABLED", "false")
    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.setenv("RERANK_PROVIDER", "siliconflow")

    original_httpx_send = httpx.Client.send
    original_httpx_async_send = httpx.AsyncClient.send

    def guarded_requests_request(self, method, url, *args, **kwargs):
        raise RuntimeError(f"external HTTP blocked during hermetic test: {method}")

    def guarded_httpx_send(self, request_value, *args, **kwargs):
        if request_value.url.host in _LOCAL_HTTP_HOSTS:
            return original_httpx_send(self, request_value, *args, **kwargs)
        raise RuntimeError(f"external HTTP blocked during hermetic test: {request_value.method}")

    async def guarded_httpx_async_send(self, request_value, *args, **kwargs):
        if request_value.url.host in _LOCAL_HTTP_HOSTS:
            return await original_httpx_async_send(self, request_value, *args, **kwargs)
        raise RuntimeError(f"external HTTP blocked during hermetic test: {request_value.method}")

    monkeypatch.setattr(requests.sessions.Session, "request", guarded_requests_request)
    monkeypatch.setattr(httpx.Client, "send", guarded_httpx_send)
    monkeypatch.setattr(httpx.AsyncClient, "send", guarded_httpx_async_send)
    _clear_runtime_caches()
    try:
        yield
    finally:
        _clear_runtime_caches()


def _clear_runtime_caches() -> None:
    from deepresearch.application.review_composition import default_review_composer
    from deepresearch.application.synthesis import default_claim_entailment_verifier, default_claim_generator
    from deepresearch.database import get_embedding_provider
    from deepresearch.research_run_service import default_discovery_service

    default_claim_generator.cache_clear()
    default_claim_entailment_verifier.cache_clear()
    default_review_composer.cache_clear()
    default_discovery_service.cache_clear()
    get_embedding_provider.cache_clear()
