from __future__ import annotations

import unittest

from deepresearch.application.discovery import DiscoveryService
from deepresearch.domain import DiscoveryQuery, PaperCandidate, PaperRecord, ProviderSearchResult
from deepresearch.infrastructure.reranking import (
    OpenAICompatiblePaperReranker,
    PaperRerankOutcome,
    SiliconFlowPaperReranker,
)


class FakeResponse:
    def __init__(self, payload, *, failing: bool = False) -> None:
        self.payload = payload
        self.failing = failing

    def raise_for_status(self) -> None:
        if self.failing:
            raise RuntimeError("provider failure")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.request = None

    def post(self, url, **kwargs):
        self.request = {"url": url, **kwargs}
        return self.response


def record(index: int) -> PaperRecord:
    return PaperRecord(
        provider="fixture",
        provider_id=str(index),
        paper_id=f"paper-{index}",
        canonical_key=f"fixture:{index}",
        title=f"Paper {index}",
        abstract=f"Abstract {index}",
        merged_providers=["fixture"],
    )


class FixtureConnector:
    name = "fixture"

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                PaperCandidate(provider=self.name, provider_id=str(index), title=f"Paper {index}")
                for index in range(3)
            ],
        )


class FixedReranker:
    def rerank(self, query: str, papers: list[PaperRecord], *, limit: int) -> PaperRerankOutcome:
        return PaperRerankOutcome(
            papers=[papers[2], papers[0]][:limit],
            attempted=True,
            succeeded=True,
            elapsed_seconds=0.01,
        )


class ManagedRerankingTests(unittest.TestCase):
    def test_provider_without_chunk_extension_omits_siliconflow_field(self) -> None:
        session = FakeSession(
            FakeResponse({"results": [{"index": 0, "relevance_score": 0.8}]})
        )
        outcome = OpenAICompatiblePaperReranker(
            api_key="test-key",
            base_url="https://api.llm.ustc.edu.cn/v1",
            model="qwen3-reranker",
            provider="ustc",
            max_chunks_per_doc=None,
            session=session,
        ).rerank("target query", [record(0)], limit=1)

        self.assertTrue(outcome.succeeded)
        self.assertNotIn("max_chunks_per_doc", session.request["json"])
        self.assertEqual(session.request["url"], "https://api.llm.ustc.edu.cn/v1/rerank")

    def test_managed_reranker_returns_only_valid_finitely_scored_indices(self) -> None:
        session = FakeSession(
            FakeResponse(
                {
                    "results": [
                        {"index": 2, "relevance_score": 0.9},
                        {"index": 99},
                        {"index": 0, "relevance_score": 0.7},
                    ]
                }
            )
        )
        outcome = SiliconFlowPaperReranker(api_key="test-key", session=session).rerank(
            "target query", [record(0), record(1), record(2)], limit=3
        )
        self.assertTrue(outcome.succeeded)
        self.assertEqual([paper.paper_id for paper in outcome.papers], ["paper-2", "paper-0"])
        self.assertEqual(outcome.papers[0].raw_metadata["managed_rerank_score"], 0.9)
        self.assertIs(outcome.papers[0].raw_metadata["managed_rerank_verified"], True)
        self.assertNotIn("test-key", str(session.request["json"]))
        self.assertEqual(session.request["json"]["max_chunks_per_doc"], 8)

    def test_managed_reranker_failure_delegates_fallback_to_application_layer(self) -> None:
        outcome = SiliconFlowPaperReranker(
            api_key="test-key",
            session=FakeSession(FakeResponse({}, failing=True)),
        ).rerank("target query", [record(0), record(1)], limit=2)
        self.assertFalse(outcome.succeeded)
        self.assertEqual(outcome.papers, [])
        self.assertEqual(outcome.error_type, "RuntimeError")

    def test_non_finite_scores_are_not_treated_as_verified_results(self) -> None:
        session = FakeSession(
            FakeResponse(
                {
                    "results": [
                        {"index": 1, "relevance_score": "nan"},
                        {"index": 0, "relevance_score": 0.6},
                    ]
                }
            )
        )
        outcome = SiliconFlowPaperReranker(api_key="test-key", session=session).rerank(
            "target query", [record(0), record(1)], limit=2
        )

        self.assertTrue(outcome.succeeded)
        self.assertEqual([paper.paper_id for paper in outcome.papers], ["paper-0"])

    def test_discovery_uses_reranker_without_exceeding_output_scope(self) -> None:
        outcome = DiscoveryService(
            [FixtureConnector()],
            provider_candidate_limit=3,
            reranker=FixedReranker(),
        ).discover(
            DiscoveryQuery(
                query_text="paper",
                max_results=2,
                max_query_variants=1,
                allow_llm_query_planning=False,
            )
        )
        self.assertEqual([paper.provider_id for paper in outcome.papers], ["2", "0"])
        self.assertTrue(outcome.metrics.rerank_attempted)
        self.assertTrue(outcome.metrics.rerank_succeeded)


if __name__ == "__main__":
    unittest.main()
