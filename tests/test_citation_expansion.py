from __future__ import annotations

import unittest

from deepresearch.application.citation_expansion import CitationExpansionService
from deepresearch.domain import DiscoveryQuery, PaperCandidate, PaperRecord, ProviderSearchResult
from deepresearch.infrastructure.scholarly.openalex import OpenAlexConnector
from deepresearch.infrastructure.scholarly.semantic_scholar import SemanticScholarConnector


def record(provider_id: str, title: str, **overrides) -> PaperRecord:
    payload = {
        "provider": "fixture",
        "provider_id": provider_id,
        "paper_id": f"paper-{provider_id}",
        "canonical_key": f"fixture:{provider_id}",
        "title": title,
        "merged_providers": ["fixture"],
    }
    payload.update(overrides)
    return PaperRecord(**payload)


class CitationFixtureConnector:
    name = "citation_fixture"

    def expand_citations(self, seeds, query, limit):
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                PaperCandidate(
                    provider=self.name,
                    provider_id="duplicate",
                    title=seeds[0].title,
                    identifiers={"doi": "10.1/seed"},
                ),
                PaperCandidate(
                    provider=self.name,
                    provider_id="new",
                    title="Graph Retrieval Evaluation Methods",
                    abstract="Evaluation methods for graph retrieval systems.",
                    identifiers={"doi": "10.1/new"},
                    source_rank=1,
                ),
            ][:limit],
            skipped_invalid_items=2,
        )


class CitationExpansionTests(unittest.TestCase):
    def test_backward_expansion_deduplicates_seeds_and_uses_normal_ranking(self) -> None:
        seed = record("seed", "Graph Retrieval", identifiers={"doi": "10.1/seed"})
        outcome = CitationExpansionService([CitationFixtureConnector()]).expand(
            [seed],
            DiscoveryQuery(query_text="graph retrieval evaluation", topic="graph retrieval evaluation"),
            depth=1,
            max_candidates=10,
        )
        self.assertEqual([paper.identifiers["doi"] for paper in outcome.papers], ["10.1/new"])
        self.assertEqual(outcome.papers[0].inclusion_reason, "backward_citation_expansion")
        self.assertEqual(outcome.provider_skipped_invalid_items, {"citation_fixture": 2})

    def test_provider_identity_helpers_support_real_citation_contracts(self) -> None:
        seed = record("seed", "Seed", identifiers={"doi": "10.1000/example"})
        self.assertEqual(SemanticScholarConnector._paper_identifier(seed), "DOI:10.1000/example")
        mapped = OpenAlexConnector.map_work(
            {
                "id": "https://openalex.org/W1",
                "display_name": "Mapped Work",
                "referenced_works": ["https://openalex.org/W2"],
            },
            rank=1,
        )
        self.assertEqual(mapped.raw_metadata["referenced_works"], ["https://openalex.org/W2"])


if __name__ == "__main__":
    unittest.main()
