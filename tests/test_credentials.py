from __future__ import annotations

from deepresearch.credentials import api_credential, api_credential_status, is_usable_credential
from deepresearch.tools import (
    _isolated_candidate_search,
    _semantic_scholar_headers,
    _semantic_scholar_search_enabled,
)


def test_natural_language_and_common_placeholders_are_not_credentials(monkeypatch) -> None:
    for value in ("your_api_key", "replace-me", "你的 API 密钥", "pending", "..."):
        assert not is_usable_credential(value)

    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "你的 Semantic Scholar 密钥")
    assert api_credential("SEMANTIC_SCHOLAR_API_KEY") == ""
    assert api_credential_status("SEMANTIC_SCHOLAR_API_KEY") == "invalid"
    assert _semantic_scholar_headers() == {}


def test_explicit_semantic_scholar_disable_wins_over_configured_key(monkeypatch) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "valid-ascii-key-123")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_SEARCH_ENABLED", "false")
    assert _semantic_scholar_headers() == {"x-api-key": "valid-ascii-key-123"}
    assert not _semantic_scholar_search_enabled()


def test_first_usable_credential_is_selected_without_exposing_invalid_value(monkeypatch) -> None:
    monkeypatch.setenv("PRIMARY_API_KEY", "placeholder")
    monkeypatch.setenv("SECONDARY_API_KEY", "valid-secondary-456")
    assert api_credential("PRIMARY_API_KEY", "SECONDARY_API_KEY") == "valid-secondary-456"


def test_one_provider_runtime_failure_is_isolated() -> None:
    def fail():
        raise UnicodeEncodeError("latin-1", "配置错误", 0, 1, "invalid header")

    trace, candidates = _isolated_candidate_search("fixture", fail)
    assert trace == "provider_error:UnicodeEncodeError"
    assert candidates == []
