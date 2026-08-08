"""Provider-selectable model routes without overwriting legacy configuration.

The product historically used the ``OPENAI_*`` variables for OpenAI-compatible
chat and embedding traffic, and ``SILICONFLOW_*`` for managed reranking.  A
provider switch must not require copying or deleting those credentials.  This
module resolves the active route from explicit provider selectors while keeping
the legacy environment contract as the default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from deepresearch.credentials import api_credential, api_credential_status


USTC_API_BASE_DEFAULT = "https://api.llm.ustc.edu.cn/v1"


@dataclass(frozen=True)
class ModelRoute:
    provider: str
    api_key: str
    base_url: str | None
    model: str
    credential_env: str

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    @property
    def credential_status(self) -> str:
        return api_credential_status(self.credential_env)

    def public_configuration(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url_configured": bool(self.base_url),
            "credential_status": self.credential_status,
        }


@dataclass(frozen=True)
class EmbeddingRoute(ModelRoute):
    timeout_seconds: float


@dataclass(frozen=True)
class RerankRoute(ModelRoute):
    enabled: bool
    timeout_seconds: float
    max_candidates: int
    summary_chars: int
    max_chunks_per_doc: int | None


def chat_provider_name() -> str:
    return _provider_name(("CHAT_MODEL_PROVIDER", "MODEL_PROVIDER"), default="openai")


def embedding_provider_name() -> str:
    return _provider_name(("EMBED_PROVIDER",), default="openai")


def rerank_provider_name() -> str:
    return _provider_name(("RERANK_PROVIDER",), default="siliconflow")


def chat_model_route(
    *legacy_model_envs: str,
    ustc_model_env: str | None = None,
    default_model: str = "gpt-4.1-mini",
) -> ModelRoute:
    provider = chat_provider_name()
    if provider == "ustc":
        model_names = tuple(name for name in (ustc_model_env, "USTC_CHAT_MODEL") if name)
        return ModelRoute(
            provider="ustc",
            api_key=api_credential("USTC_LLM_API_KEY"),
            base_url=_base_url("USTC_LLM_API_BASE", USTC_API_BASE_DEFAULT),
            model=_first_env(*model_names) or "deepseek-v4-flash",
            credential_env="USTC_LLM_API_KEY",
        )

    credential_env, key = _first_credential("OPENAI_API_KEY", "DEEPSEEK_API_KEY")
    return ModelRoute(
        provider=provider,
        api_key=key,
        base_url=_base_url("OPENAI_API_BASE", os.getenv("OPENAI_BASE_URL") or None),
        model=_first_env(*legacy_model_envs, "OPENAI_MODEL") or default_model,
        credential_env=credential_env,
    )


def embedding_model_route() -> EmbeddingRoute:
    provider = embedding_provider_name()
    if provider == "ustc":
        return EmbeddingRoute(
            provider="ustc",
            api_key=api_credential("USTC_LLM_API_KEY"),
            base_url=_base_url("USTC_LLM_API_BASE", USTC_API_BASE_DEFAULT),
            model=_first_env("USTC_EMBED_MODEL") or "qwen3-embedding",
            credential_env="USTC_LLM_API_KEY",
            timeout_seconds=_bounded_float_env(
                "USTC_EMBED_TIMEOUT_SECONDS", default=45.0, minimum=1.0, maximum=120.0
            ),
        )

    credential_env, key = _first_credential("EMBED_API_KEY", "OPENAI_API_KEY")
    return EmbeddingRoute(
        provider=provider,
        api_key=key,
        base_url=_base_url("EMBED_API_BASE", os.getenv("OPENAI_API_BASE") or None),
        model=_first_env("EMBED_MODEL") or "BAAI/bge-m3",
        credential_env=credential_env,
        timeout_seconds=_bounded_float_env(
            "EMBED_TIMEOUT_SECONDS", default=45.0, minimum=1.0, maximum=120.0
        ),
    )


def rerank_model_route(provider_override: str | None = None) -> RerankRoute:
    """Resolve a reranker route, optionally without changing the product selector.

    The optional override allows an operator to construct a specific provider
    route without changing the process-wide ``RERANK_PROVIDER`` selector.
    """

    provider = (
        rerank_provider_name()
        if provider_override is None
        else str(provider_override or "").strip().casefold()
    )
    if provider == "legacy":
        provider = "siliconflow"
    if provider not in {"ustc", "siliconflow"}:
        raise ValueError(f"unsupported rerank provider: {provider or 'empty'}")
    if provider == "ustc":
        return RerankRoute(
            provider="ustc",
            api_key=api_credential("USTC_LLM_API_KEY"),
            base_url=_base_url("USTC_LLM_API_BASE", USTC_API_BASE_DEFAULT),
            model=_first_env("USTC_RERANK_MODEL") or "qwen3-reranker",
            credential_env="USTC_LLM_API_KEY",
            enabled=_bool_env("USTC_RERANK_ENABLED", default=True),
            timeout_seconds=_bounded_float_env(
                "USTC_RERANK_TIMEOUT_SECONDS", default=30.0, minimum=1.0, maximum=120.0
            ),
            max_candidates=_bounded_int_env(
                "USTC_RERANK_CANDIDATE_LIMIT", default=60, minimum=1, maximum=100
            ),
            summary_chars=_bounded_int_env(
                "USTC_RERANK_SUMMARY_CHARS", default=1600, minimum=200, maximum=4000
            ),
            # The USTC qwen3-reranker route returns HTTP 500 when it receives
            # SiliconFlow's max_chunks_per_doc extension.  It is omitted unless
            # an operator explicitly configures a future compatible deployment.
            max_chunks_per_doc=_optional_bounded_int_env(
                "USTC_RERANK_MAX_CHUNKS_PER_DOC", minimum=1, maximum=32
            ),
        )

    key = api_credential("SILICONFLOW_API_KEY")
    credential_env = "SILICONFLOW_API_KEY"
    if not key and _bool_env("SILICONFLOW_USE_OPENAI_API_KEY", default=False):
        credential_env, key = _first_credential("OPENAI_API_KEY")
    return RerankRoute(
        provider=provider,
        api_key=key,
        base_url=_base_url("SILICONFLOW_API_BASE", "https://api.siliconflow.cn/v1"),
        model=_first_env("SILICONFLOW_RERANK_MODEL") or "BAAI/bge-reranker-v2-m3",
        credential_env=credential_env,
        enabled=_bool_env("SILICONFLOW_RERANK_ENABLED", default=False),
        timeout_seconds=_bounded_float_env(
            "SILICONFLOW_RERANK_TIMEOUT_SECONDS", default=20.0, minimum=1.0, maximum=120.0
        ),
        max_candidates=_bounded_int_env(
            "SILICONFLOW_RERANK_CANDIDATE_LIMIT", default=60, minimum=1, maximum=100
        ),
        summary_chars=_bounded_int_env(
            "SILICONFLOW_RERANK_SUMMARY_CHARS", default=1600, minimum=200, maximum=4000
        ),
        max_chunks_per_doc=_bounded_int_env(
            "SILICONFLOW_RERANK_MAX_CHUNKS_PER_DOC", default=8, minimum=1, maximum=32
        ),
    )


def _provider_name(names: tuple[str, ...], *, default: str) -> str:
    value = _first_env(*names).casefold()
    if not value:
        return default
    aliases = {
        "legacy": default,
        "ustc": "ustc",
        "openai": "openai",
        "siliconflow": "siliconflow",
        "deepseek": "deepseek",
    }
    return aliases.get(value, value)


def _first_env(*names: str) -> str:
    for name in names:
        value = str(os.getenv(name, "") or "").strip()
        if value:
            return value
    return ""


def _first_credential(*names: str) -> tuple[str, str]:
    for name in names:
        value = api_credential(name)
        if value:
            return name, value
    return (names[0] if names else "", "")


def _base_url(name: str, default: str | None) -> str | None:
    value = str(os.getenv(name, "") or default or "").strip().rstrip("/")
    return value or None


def _bool_env(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().casefold() in {"1", "true", "yes", "on"}


def _bounded_float_env(name: str, *, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(value, maximum))


def _bounded_int_env(name: str, *, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(value, maximum))


def _optional_bounded_int_env(name: str, *, minimum: int, maximum: int) -> int | None:
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return max(minimum, min(value, maximum))


__all__ = [
    "EmbeddingRoute",
    "ModelRoute",
    "RerankRoute",
    "USTC_API_BASE_DEFAULT",
    "chat_model_route",
    "chat_provider_name",
    "embedding_model_route",
    "embedding_provider_name",
    "rerank_model_route",
    "rerank_provider_name",
]
