"""Managed OpenAI-compatible paper reranking behind a typed boundary."""

from __future__ import annotations

import math
from time import perf_counter

import requests
from pydantic import BaseModel, Field

from deepresearch.domain import PaperRecord


class PaperRerankOutcome(BaseModel):
    papers: list[PaperRecord] = Field(default_factory=list)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    attempted: bool = False
    succeeded: bool = False
    error_type: str | None = None


class OpenAICompatiblePaperReranker:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.siliconflow.cn/v1",
        model: str = "BAAI/bge-reranker-v2-m3",
        provider: str = "siliconflow",
        session: requests.Session | None = None,
        timeout_seconds: float = 20.0,
        max_candidates: int = 60,
        summary_chars: int = 1600,
        max_chunks_per_doc: int | None = 8,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider = str(provider or "openai_compatible").strip()
        self.session = session or requests.Session()
        self.timeout_seconds = max(1.0, min(float(timeout_seconds), 120.0))
        self.max_candidates = max(1, min(int(max_candidates), 100))
        self.summary_chars = max(200, min(int(summary_chars), 4000))
        self.max_chunks_per_doc = (
            max(1, min(int(max_chunks_per_doc), 32))
            if max_chunks_per_doc is not None
            else None
        )

    def public_configuration(self) -> dict[str, object]:
        """Return the immutable, credential-free rerank contract."""

        return {
            "provider": self.provider,
            "model": self.model,
            "base_url_configured": bool(self.base_url),
            "timeout_seconds": self.timeout_seconds,
            "max_candidates": self.max_candidates,
            "summary_chars": self.summary_chars,
            "max_chunks_per_doc": self.max_chunks_per_doc,
        }

    def rerank(self, query: str, papers: list[PaperRecord], *, limit: int) -> PaperRerankOutcome:
        started = perf_counter()
        if not papers or limit <= 0:
            return PaperRerankOutcome(papers=[], elapsed_seconds=perf_counter() - started)
        shortlist = papers[: self.max_candidates]
        output_count = min(max(int(limit), 1), len(shortlist))
        if not self.api_key:
            return PaperRerankOutcome(
                papers=[],
                elapsed_seconds=perf_counter() - started,
                error_type="RerankCredentialsMissing",
            )
        payload: dict[str, object] = {
            "model": self.model,
            "query": str(query or "").strip(),
            "documents": [self._render(paper) for paper in shortlist],
            "top_n": output_count,
            "return_documents": False,
        }
        if self.max_chunks_per_doc is not None:
            payload["max_chunks_per_doc"] = self.max_chunks_per_doc
        try:
            response = self.session.post(
                f"{self.base_url}/rerank",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            results = (response.json() or {}).get("results")
            if not isinstance(results, list):
                raise ValueError("reranker response does not contain a result list")
            selected: list[PaperRecord] = []
            selected_indices: set[int] = set()
            for item in results:
                if not isinstance(item, dict):
                    continue
                index = item.get("index")
                if not isinstance(index, int) or index < 0 or index >= len(shortlist) or index in selected_indices:
                    continue
                paper = shortlist[index].model_copy(deep=True)
                try:
                    numeric_score = float(item.get("relevance_score"))
                except (TypeError, ValueError):
                    numeric_score = math.nan
                if not math.isfinite(numeric_score):
                    continue
                selected_indices.add(index)
                paper.retrieval_score = numeric_score
                paper.raw_metadata = {
                    **paper.raw_metadata,
                    "managed_rerank_score": numeric_score,
                    "managed_rerank_verified": True,
                }
                selected.append(paper)
                if len(selected) >= output_count:
                    break
            if not selected:
                raise ValueError("reranker returned no valid candidate indices")
            return PaperRerankOutcome(
                papers=selected,
                elapsed_seconds=perf_counter() - started,
                attempted=True,
                succeeded=True,
            )
        except Exception as exc:
            return PaperRerankOutcome(
                papers=[],
                elapsed_seconds=perf_counter() - started,
                attempted=True,
                succeeded=False,
                error_type=type(exc).__name__,
            )

    def _render(self, paper: PaperRecord) -> str:
        abstract = " ".join(str(paper.abstract or "").split())[: self.summary_chars]
        return (
            f"title: {' '.join(paper.title.split())}\n"
            f"year: {paper.year or 'n/a'}\n"
            f"venue: {paper.venue or 'unknown'}\n"
            f"abstract: {abstract}"
        )


# Preserve the public import used by historical SiliconFlow experiments.  The
# implementation is now provider-neutral and only emits provider extensions
# when its route explicitly declares them.
SiliconFlowPaperReranker = OpenAICompatiblePaperReranker


__all__ = [
    "OpenAICompatiblePaperReranker",
    "PaperRerankOutcome",
    "SiliconFlowPaperReranker",
]
