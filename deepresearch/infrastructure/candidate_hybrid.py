"""Bounded dense hybrid ranking for live scholarly candidate pools.

The production discovery service receives a dynamic candidate union from
metadata providers.  It must never use an evaluation corpus as a hidden
provider.  This adapter therefore works only on the papers already returned
by those providers: it keeps the existing product order as one ranking lane,
adds a dense embedding lane over at most a fixed number of title/abstract
records, and applies reciprocal-rank fusion (RRF).

This is deliberately a *candidate-pool ranking* feature, not a claim that a
local index can discover papers absent from every provider response.  The
bounded window makes its latency, token use, and fallback behavior explicit.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol, Sequence

from deepresearch.domain import PaperRecord
from deepresearch.model_providers import embedding_model_route


@dataclass
class CandidateHybridOutcome:
    """Observed result of one bounded candidate-pool hybrid ranking attempt."""

    papers: list[PaperRecord]
    elapsed_seconds: float = 0.0
    attempted: bool = False
    succeeded: bool = False
    error_type: str | None = None
    candidate_window_size: int = 0
    embedding_requests: int = 0
    input_tokens: int = 0
    model: str | None = None


class CandidateHybridRanker(Protocol):
    """Application boundary for an optional candidate-pool hybrid ranker."""

    def rank(self, query: str, papers: list[PaperRecord]) -> CandidateHybridOutcome: ...


class DenseCandidateHybridRanker:
    """Fuse the existing candidate order with provider-selected dense similarity.

    The incoming sequence is already the product's label-blind lexical and
    provider-route ranking.  It becomes the first RRF lane.  The BGE-M3
    document/query similarity becomes the independent dense lane.  We embed
    only ``max_candidates`` records, so a transient provider expansion cannot
    silently turn into an unbounded embedding request.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str = "BAAI/bge-m3",
        provider: str = "openai_compatible",
        max_candidates: int = 100,
        batch_size: int = 32,
        timeout_seconds: float = 45.0,
        document_char_limit: int = 4000,
        query_char_limit: int = 2000,
        rrf_k: int = 60,
        client: Any | None = None,
    ) -> None:
        self.api_key = str(api_key or "").strip()
        self.base_url = str(base_url or "").strip().rstrip("/")
        self.model = str(model or "BAAI/bge-m3").strip() or "BAAI/bge-m3"
        self.provider = str(provider or "openai_compatible").strip() or "openai_compatible"
        self.max_candidates = max(1, min(int(max_candidates), 100))
        self.batch_size = max(1, min(int(batch_size), 64))
        self.timeout_seconds = max(1.0, min(float(timeout_seconds), 120.0))
        self.document_char_limit = max(256, min(int(document_char_limit), 12000))
        self.query_char_limit = max(128, min(int(query_char_limit), 4000))
        self.rrf_k = max(1, min(int(rrf_k), 1000))
        self._client = client

    @classmethod
    def from_environment(cls) -> "DenseCandidateHybridRanker | None":
        """Construct the live adapter only when a usable embedding route exists.

        The feature defaults to enabled when the application already has an
        embedding endpoint.  ``DISCOVERY_BGE_HYBRID_ENABLED=false`` disables
        it explicitly; missing credentials/configuration simply preserve the
        original discovery path.
        """

        enabled_name = (
            "DISCOVERY_DENSE_HYBRID_ENABLED"
            if os.getenv("DISCOVERY_DENSE_HYBRID_ENABLED") is not None
            else "DISCOVERY_BGE_HYBRID_ENABLED"
        )
        if not _bool_env(enabled_name, default=True):
            return None
        route = embedding_model_route()
        if not route.configured:
            return None
        return cls(
            api_key=route.api_key,
            base_url=route.base_url or "",
            model=(
                os.getenv("DISCOVERY_DENSE_HYBRID_MODEL")
                or os.getenv("DISCOVERY_BGE_HYBRID_MODEL")
                or route.model
            ),
            provider=route.provider,
            max_candidates=_positive_int_env("DISCOVERY_BGE_HYBRID_MAX_CANDIDATES", 100),
            batch_size=_positive_int_env("DISCOVERY_BGE_HYBRID_BATCH_SIZE", 32),
            timeout_seconds=_positive_float_env(
                "DISCOVERY_BGE_HYBRID_TIMEOUT_SECONDS", route.timeout_seconds
            ),
            document_char_limit=_positive_int_env("DISCOVERY_BGE_HYBRID_DOCUMENT_CHARS", 4000),
            query_char_limit=_positive_int_env("DISCOVERY_BGE_HYBRID_QUERY_CHARS", 2000),
            rrf_k=_positive_int_env("DISCOVERY_BGE_HYBRID_RRF_K", 60),
        )

    def public_configuration(self) -> dict[str, Any]:
        """Return configuration safe to bind into an execution manifest."""

        return {
            "algorithm": "existing_order_plus_dense_embedding_rrf_v1",
            "provider": self.provider,
            "model": self.model,
            "base_url_configured": bool(self.base_url),
            "max_candidates": self.max_candidates,
            "batch_size": self.batch_size,
            "timeout_seconds": self.timeout_seconds,
            "document_char_limit": self.document_char_limit,
            "query_char_limit": self.query_char_limit,
            "rrf_k": self.rrf_k,
        }

    def rank(self, query: str, papers: list[PaperRecord]) -> CandidateHybridOutcome:
        """Return a dense+existing-order RRF ranking or the unmodified fallback.

        A failed external embedding call does not drop papers or alter their
        prior order.  A successful call deliberately returns only the fixed
        candidate window, which is the product's bounded downstream pool.
        """

        started = perf_counter()
        original = list(papers)
        window = original[: self.max_candidates]
        if not window:
            return CandidateHybridOutcome(papers=[], elapsed_seconds=perf_counter() - started)
        cleaned_query = _compact_text(query, self.query_char_limit)
        if not cleaned_query:
            return CandidateHybridOutcome(
                papers=original,
                elapsed_seconds=perf_counter() - started,
                attempted=False,
                succeeded=False,
                error_type="CandidateHybridQueryEmpty",
                candidate_window_size=len(window),
                model=self.model,
            )

        texts = [_render_paper(paper, self.document_char_limit) for paper in window]
        if not any(texts):
            return CandidateHybridOutcome(
                papers=original,
                elapsed_seconds=perf_counter() - started,
                attempted=False,
                succeeded=False,
                error_type="CandidateHybridDocumentsEmpty",
                candidate_window_size=len(window),
                model=self.model,
            )

        request_count = 0
        input_tokens = 0
        response_models: list[str] = []
        try:
            query_vectors, tokens, response_model = self._embed([cleaned_query])
            request_count += 1
            input_tokens += tokens
            response_models.append(response_model)
            query_vector = query_vectors[0]
            document_vectors: list[list[float] | None] = [None] * len(window)
            for start in range(0, len(window), self.batch_size):
                end = min(start + self.batch_size, len(window))
                batch_positions = [index for index in range(start, end) if texts[index]]
                if not batch_positions:
                    continue
                vectors, tokens, response_model = self._embed([texts[index] for index in batch_positions])
                request_count += 1
                input_tokens += tokens
                response_models.append(response_model)
                if len(vectors) != len(batch_positions):
                    raise ValueError("CandidateHybridEmbeddingCountMismatch")
                for index, vector in zip(batch_positions, vectors):
                    document_vectors[index] = vector

            dense_scores = [
                _dot_product(query_vector, vector) if vector is not None else -1.0
                for vector in document_vectors
            ]
            dense_order = sorted(
                range(len(window)),
                key=lambda index: (-dense_scores[index], _stable_paper_key(window[index]), index),
            )
            dense_rank = {index: rank for rank, index in enumerate(dense_order, start=1)}
            ranked_indices = sorted(
                range(len(window)),
                key=lambda index: (
                    -(
                        1.0 / (self.rrf_k + index + 1)
                        + 1.0 / (self.rrf_k + dense_rank[index])
                    ),
                    -dense_scores[index],
                    index,
                    _stable_paper_key(window[index]),
                ),
            )
            output_model = next((value for value in response_models if value), self.model)
            ranked: list[PaperRecord] = []
            for output_rank, index in enumerate(ranked_indices, start=1):
                paper = window[index].model_copy(deep=True)
                rrf_score = 1.0 / (self.rrf_k + index + 1) + 1.0 / (
                    self.rrf_k + dense_rank[index]
                )
                paper.raw_metadata = {
                    **paper.raw_metadata,
                    "candidate_hybrid_algorithm": "existing_order_plus_dense_embedding_rrf_v1",
                    "candidate_hybrid_model": output_model,
                    "candidate_hybrid_base_rank": index + 1,
                    "candidate_hybrid_dense_rank": dense_rank[index],
                    "candidate_hybrid_dense_score": round(dense_scores[index], 8),
                    "candidate_hybrid_rrf_score": round(rrf_score, 8),
                    "candidate_hybrid_output_rank": output_rank,
                }
                ranked.append(paper)
            return CandidateHybridOutcome(
                papers=ranked,
                elapsed_seconds=perf_counter() - started,
                attempted=True,
                succeeded=True,
                candidate_window_size=len(window),
                embedding_requests=request_count,
                input_tokens=input_tokens,
                model=output_model,
            )
        except Exception as exc:
            return CandidateHybridOutcome(
                papers=original,
                elapsed_seconds=perf_counter() - started,
                attempted=True,
                succeeded=False,
                error_type=type(exc).__name__,
                candidate_window_size=len(window),
                embedding_requests=request_count,
                input_tokens=input_tokens,
                model=self.model,
            )

    def _embed(self, texts: Sequence[str]) -> tuple[list[list[float]], int, str]:
        if not texts:
            return [], 0, self.model
        response = self._client_or_create().embeddings.create(
            model=self.model,
            input=list(texts),
            encoding_format="float",
        )
        rows = sorted(list(getattr(response, "data", []) or []), key=lambda item: int(getattr(item, "index", -1)))
        if [int(getattr(item, "index", -1)) for item in rows] != list(range(len(texts))):
            raise ValueError("CandidateHybridEmbeddingIndicesInvalid")
        vectors = [_unit_vector(getattr(item, "embedding", None)) for item in rows]
        dimensions = len(vectors[0]) if vectors else 0
        if not dimensions or any(len(vector) != dimensions for vector in vectors):
            raise ValueError("CandidateHybridEmbeddingDimensionsInvalid")
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        response_model = str(getattr(response, "model", "") or self.model)
        return vectors, max(input_tokens, 0), response_model

    def _client_or_create(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                max_retries=0,
                timeout=self.timeout_seconds,
            )
        return self._client


def _compact_text(value: str | None, maximum: int) -> str:
    return " ".join(str(value or "").split())[:maximum]


def _render_paper(paper: PaperRecord, maximum: int) -> str:
    title = _compact_text(paper.title, maximum)
    remaining = max(maximum - len(title) - 12, 0)
    abstract = _compact_text(paper.abstract, remaining)
    if title and abstract:
        return f"Title: {title}\nAbstract: {abstract}"
    return title or abstract


def _unit_vector(value: Any) -> list[float]:
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError("CandidateHybridEmbeddingVectorInvalid")
    try:
        vector = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError("CandidateHybridEmbeddingVectorInvalid") from exc
    if not vector or len(vector) > 65536 or not all(math.isfinite(item) for item in vector):
        raise ValueError("CandidateHybridEmbeddingVectorInvalid")
    norm = math.sqrt(sum(item * item for item in vector))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("CandidateHybridEmbeddingVectorInvalid")
    return [item / norm for item in vector]


def _dot_product(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("CandidateHybridEmbeddingDimensionsInvalid")
    value = sum(first * second for first, second in zip(left, right))
    if not math.isfinite(value):
        raise ValueError("CandidateHybridDenseScoreInvalid")
    return float(value)


def _stable_paper_key(paper: PaperRecord) -> str:
    return str(paper.canonical_key or paper.paper_id or paper.provider_id or paper.title).casefold()


def _bool_env(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(value, 1)


def _positive_float_env(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(value, 0.1)


# Backwards-compatible import for callers that used the original model-specific
# class name. New product code should use the provider-neutral class name.
BgeM3CandidateHybridRanker = DenseCandidateHybridRanker


__all__ = [
    "BgeM3CandidateHybridRanker",
    "CandidateHybridOutcome",
    "CandidateHybridRanker",
    "DenseCandidateHybridRanker",
]
