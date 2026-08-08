from __future__ import annotations

from unittest.mock import patch

from deepresearch.model_providers import (
    chat_model_route,
    embedding_model_route,
    rerank_model_route,
)


def test_ustc_routes_are_selected_without_overwriting_legacy_configuration() -> None:
    environment = {
        "MODEL_PROVIDER": "ustc",
        "EMBED_PROVIDER": "ustc",
        "RERANK_PROVIDER": "ustc",
        "USTC_LLM_API_KEY": "ustc-test-key",
        "USTC_LLM_API_BASE": "https://api.llm.ustc.edu.cn/v1",
        "USTC_CHAT_MODEL": "deepseek-v4-flash",
        "USTC_EMBED_MODEL": "qwen3-embedding",
        "USTC_RERANK_MODEL": "qwen3-reranker",
        "USTC_RERANK_ENABLED": "true",
        "OPENAI_API_KEY": "legacy-chat-key",
        "OPENAI_API_BASE": "https://legacy-chat.invalid/v1",
        "OPENAI_MODEL": "legacy-chat-model",
        "EMBED_API_KEY": "legacy-embed-key",
        "EMBED_API_BASE": "https://legacy-embed.invalid/v1",
        "EMBED_MODEL": "legacy-embed-model",
        "SILICONFLOW_API_KEY": "legacy-rerank-key",
        "SILICONFLOW_API_BASE": "https://legacy-rerank.invalid/v1",
        "SILICONFLOW_RERANK_MODEL": "legacy-rerank-model",
        "SILICONFLOW_RERANK_ENABLED": "true",
    }
    with patch.dict("os.environ", environment, clear=True):
        chat = chat_model_route("OPENAI_MODEL", default_model="fallback")
        embedding = embedding_model_route()
        rerank = rerank_model_route()
        explicit_legacy_rerank = rerank_model_route("siliconflow")

        assert (chat.provider, chat.model, chat.api_key) == (
            "ustc",
            "deepseek-v4-flash",
            "ustc-test-key",
        )
        assert (embedding.provider, embedding.model) == ("ustc", "qwen3-embedding")
        assert (rerank.provider, rerank.model, rerank.max_chunks_per_doc) == (
            "ustc",
            "qwen3-reranker",
            None,
        )
        assert (
            explicit_legacy_rerank.provider,
            explicit_legacy_rerank.model,
            explicit_legacy_rerank.max_chunks_per_doc,
        ) == ("siliconflow", "legacy-rerank-model", 8)
        assert "ustc-test-key" not in str(chat.public_configuration())

        # Switching selectors restores the untouched legacy values.
        with patch.dict(
            "os.environ",
            {
                "MODEL_PROVIDER": "openai",
                "EMBED_PROVIDER": "openai",
                "RERANK_PROVIDER": "siliconflow",
            },
            clear=False,
        ):
            assert chat_model_route("OPENAI_MODEL").model == "legacy-chat-model"
            assert embedding_model_route().model == "legacy-embed-model"
            legacy_rerank = rerank_model_route()
            assert legacy_rerank.model == "legacy-rerank-model"
            assert legacy_rerank.max_chunks_per_doc == 8


def test_ustc_role_override_precedes_shared_chat_model() -> None:
    with patch.dict(
        "os.environ",
        {
            "MODEL_PROVIDER": "ustc",
            "USTC_LLM_API_KEY": "ustc-test-key",
            "USTC_CHAT_MODEL": "deepseek-v4-flash",
            "USTC_SYNTHESIS_MODEL": "deepseek-v4-pro",
        },
        clear=True,
    ):
        route = chat_model_route(
            "SYNTHESIS_MODEL",
            ustc_model_env="USTC_SYNTHESIS_MODEL",
        )

    assert route.model == "deepseek-v4-pro"
