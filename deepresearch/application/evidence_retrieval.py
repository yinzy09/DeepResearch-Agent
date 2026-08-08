"""Provider-independent hybrid retrieval over persisted evidence spans."""

from __future__ import annotations

import math
import os
import re
import unicodedata
from collections import Counter
from typing import Any, Protocol

from pydantic import BaseModel, Field

from deepresearch.domain import EvidenceSpan


class EmbeddingProvider(Protocol):
    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class EvidenceSearchHit(BaseModel):
    evidence: EvidenceSpan
    lexical_score: float = Field(default=0.0, ge=0.0)
    dense_score: float = 0.0
    fusion_score: float = Field(default=0.0, ge=0.0)


class HybridEvidenceRetriever:
    def __init__(self, embeddings: EmbeddingProvider | None = None, *, rrf_k: int = 60) -> None:
        self.embeddings = embeddings
        self.rrf_k = max(rrf_k, 1)

    def search(self, query: str, evidence: list[EvidenceSpan], limit: int = 20) -> list[EvidenceSearchHit]:
        if not evidence:
            return []
        lexical_scores = bm25_scores(query, evidence)
        dense_scores = self._dense_scores(query, evidence)
        lexical_order = sorted(range(len(evidence)), key=lambda index: lexical_scores[index], reverse=True)
        dense_order = sorted(range(len(evidence)), key=lambda index: dense_scores[index], reverse=True) if dense_scores else []
        fused = [0.0] * len(evidence)
        for rank, index in enumerate(lexical_order, start=1):
            fused[index] += 1.0 / (self.rrf_k + rank)
        for rank, index in enumerate(dense_order, start=1):
            fused[index] += 1.0 / (self.rrf_k + rank)
        ranked = sorted(range(len(evidence)), key=lambda index: fused[index], reverse=True)
        return [
            EvidenceSearchHit(
                evidence=evidence[index],
                lexical_score=round(lexical_scores[index], 8),
                dense_score=round(dense_scores[index], 8) if dense_scores else 0.0,
                fusion_score=round(fused[index], 8),
            )
            for index in ranked[: max(1, min(limit, len(evidence)))]
        ]

    def _dense_scores(self, query: str, evidence: list[EvidenceSpan]) -> list[float]:
        if self.embeddings is None:
            return []
        try:
            query_vector = self.embeddings.embed_query(query)
            document_vectors = self.embeddings.embed_documents([span.text for span in evidence])
        except Exception:
            return []
        if len(document_vectors) != len(evidence):
            return []
        return [_cosine_similarity(query_vector, vector) for vector in document_vectors]


def bm25_scores(query: str, evidence: list[EvidenceSpan], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    query_tokens = tokenize(query)
    documents = [tokenize(span.text) for span in evidence]
    if not query_tokens or not documents:
        return [0.0] * len(evidence)
    avg_length = sum(len(tokens) for tokens in documents) / len(documents) or 1.0
    document_frequency = Counter(token for tokens in documents for token in set(tokens))
    corpus_size = len(documents)
    scores: list[float] = []
    for tokens in documents:
        frequencies = Counter(tokens)
        score = 0.0
        for token in query_tokens:
            frequency = frequencies.get(token, 0)
            if not frequency:
                continue
            df = document_frequency.get(token, 0)
            idf = math.log(1.0 + (corpus_size - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (1.0 - b + b * len(tokens) / avg_length)
            score += idf * (frequency * (k1 + 1.0)) / denominator
        scores.append(max(score, 0.0))
    return scores


def tokenize(value: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    tokens = re.findall(r"[a-z0-9][a-z0-9.+-]*", normalized)
    for run in re.findall(r"[\u3400-\u9fff]+", normalized):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def legacy_embedding_provider() -> Any | None:
    """Optional bridge to the configured embedding service, not the legacy index."""
    enabled = str(os.getenv("EVIDENCE_DENSE_RETRIEVAL_ENABLED", "false")).lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return None
    try:
        from deepresearch.database import get_embedding_provider

        return get_embedding_provider()
    except Exception:
        return None
