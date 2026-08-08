from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from defusedxml import ElementTree

from deepresearch.domain import DiscoveryQuery, PaperCandidate, ProviderSearchResult
from deepresearch.infrastructure.scholarly.arxiv_connector import ArxivConnector
from deepresearch.infrastructure.scholarly.openalex import OpenAlexConnector


class StubResponse:
    status_code = 200
    headers: dict[str, str] = {}
    url = "https://api.openalex.org/works?search.semantic=%5BREDACTED%5D"

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {
            "results": [
                {
                    "id": "https://openalex.org/W123",
                    "display_name": "Meaning Based Retrieval for Neutral Technical Queries",
                    "publication_year": 2024,
                    "ids": {"openalex": "https://openalex.org/W123"},
                    "relevance_score": 0.81,
                }
            ]
        }


class CapturingSession:
    def __init__(self) -> None:
        self.params: dict | None = None

    def get(self, url: str, **kwargs):
        self.params = kwargs.get("params")
        return StubResponse()


class ArxivQueryTests(unittest.TestCase):
    def test_atom_entry_maps_to_typed_candidate(self) -> None:
        entry = ElementTree.fromstring(
            b'''<entry xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
            <id>https://arxiv.org/abs/2401.01234v2</id><title>Typed  Scholarly Mapping</title>
            <summary>Evidence preserving abstract.</summary><published>2024-01-03T00:00:00Z</published>
            <author><name>Researcher One</name></author><category term="cs.IR"/>
            <link title="pdf" type="application/pdf" href="https://arxiv.org/pdf/2401.01234v2"/>
            <arxiv:doi>10.1000/example</arxiv:doi></entry>'''
        )
        candidate = ArxivConnector.map_entry(entry, rank=1)
        self.assertEqual(candidate.identifiers["arxiv"], "2401.01234v2")
        self.assertEqual(candidate.identifiers["doi"], "10.1000/example")
        self.assertEqual(candidate.year, 2024)
        self.assertEqual(candidate.categories, ["cs.IR"])
        self.assertTrue(candidate.is_open_access)

    def test_topic_is_split_into_concept_phrases_not_one_long_exact_phrase(self) -> None:
        query = DiscoveryQuery(
            query_text="robust optimization sensor calibration",
            topic="robust optimization sensor calibration",
        )
        expression = ArxivConnector._expression(query)
        self.assertEqual(expression, 'all:"robust optimization" AND all:"sensor calibration"')

    def test_odd_number_of_terms_keeps_a_leading_task_trigram(self) -> None:
        query = DiscoveryQuery(
            query_text="probabilistic graph alignment noisy sensors",
            topic="probabilistic graph alignment noisy sensors",
        )
        expression = ArxivConnector._expression(query)
        self.assertEqual(expression, 'all:"probabilistic graph alignment" AND all:"noisy sensors"')

    @staticmethod
    def _paper(identifier: str, title: str) -> PaperCandidate:
        return PaperCandidate(
            provider="arxiv",
            provider_id=identifier,
            title=title,
            identifiers={"arxiv": identifier},
        )

    def test_search_runs_one_term_level_fallback_when_strict_route_is_empty(self) -> None:
        query = DiscoveryQuery(
            query_text="large language model gpu memory optimization",
            topic="large language model gpu memory optimization",
            max_results=20,
            year_from=2020,
            year_to=2025,
            author="Researcher One",
            categories=["cs.LG", "cs.AI"],
        )
        primary = ProviderSearchResult(
            provider="arxiv",
            elapsed_seconds=0.1,
            query_trace=[
                "https://export.arxiv.org/api/query?search_query=exact-phrase",
            ],
        )
        fallback = ProviderSearchResult(
            provider="arxiv",
            elapsed_seconds=0.2,
            candidates=[self._paper("2401.00001", "GPU Memory for Language Models")],
            query_trace=[
                "https://export.arxiv.org/api/query?search_query=term-level",
            ],
        )
        expressions: list[str] = []

        def fake_search_expression(
            expression: str,
            *,
            max_results: int,
            year_from: int | None = None,
            year_to: int | None = None,
        ) -> ProviderSearchResult:
            expressions.append(expression)
            self.assertEqual(max_results, 20)
            self.assertEqual(year_from, 2020)
            self.assertEqual(year_to, 2025)
            return primary if len(expressions) == 1 else fallback

        connector = ArxivConnector()
        with patch.object(connector, "search_expression", side_effect=fake_search_expression):
            result = connector.search(query)

        self.assertEqual(len(expressions), 2)
        self.assertEqual(
            expressions[0],
            'all:"large language" AND all:"model gpu" AND all:"memory optimization" '
            'AND au:"Researcher One" '
            "AND (cat:cs.LG OR cat:cs.AI)",
        )
        self.assertEqual(
            expressions[1],
            'all:"large" AND all:"language" AND all:"model" AND all:"gpu" '
            'AND all:"memory" AND all:"optimization" AND au:"Researcher One" '
            "AND (cat:cs.LG OR cat:cs.AI)",
        )
        self.assertEqual([paper.provider_id for paper in result.candidates], ["2401.00001"])
        self.assertAlmostEqual(result.elapsed_seconds, 0.3)
        self.assertTrue(any("arxiv_query_route=primary" in trace for trace in result.query_trace))
        self.assertTrue(any("arxiv_query_route=fallback" in trace for trace in result.query_trace))
        self.assertFalse(any("exact-phrase" in trace or "term-level" in trace for trace in result.query_trace))

    def test_fallback_deduplicates_and_never_exceeds_requested_limit(self) -> None:
        query = DiscoveryQuery(
            query_text="neural retrieval ranking experiments",
            topic="neural retrieval ranking experiments",
            max_results=2,
        )
        duplicate = self._paper("2401.00001", "Strict Result")
        primary = ProviderSearchResult(provider="arxiv")
        fallback = ProviderSearchResult(
            provider="arxiv",
            candidates=[
                duplicate,
                duplicate,
                self._paper("2401.00002", "Fallback Result"),
                self._paper("2401.00003", "Over Limit"),
            ],
        )
        with patch.object(
            ArxivConnector,
            "search_expression",
            side_effect=[primary, fallback],
        ) as search_expression:
            result = ArxivConnector().search(query)

        self.assertEqual(search_expression.call_count, 2)
        self.assertEqual([paper.provider_id for paper in result.candidates], ["2401.00001", "2401.00002"])

    def test_fallback_failure_preserves_strict_results(self) -> None:
        query = DiscoveryQuery(
            query_text="neural retrieval ranking experiments",
            topic="neural retrieval ranking experiments",
            max_results=20,
        )
        strict_paper = self._paper("2401.00001", "Strict Result")
        primary = ProviderSearchResult(provider="arxiv", candidates=[strict_paper])
        fallback = ProviderSearchResult(
            provider="arxiv",
            error_type="Timeout",
            error_message="upstream timeout",
        )
        with patch.object(ArxivConnector, "search_expression", side_effect=[primary, fallback]):
            result = ArxivConnector().search(query)

        self.assertEqual([paper.provider_id for paper in result.candidates], ["2401.00001"])
        self.assertIsNone(result.error_type)
        self.assertEqual(result.route_errors["arxiv_fallback"], "Timeout: upstream timeout")

    def test_sufficient_strict_results_do_not_trigger_fallback(self) -> None:
        query = DiscoveryQuery(
            query_text="neural retrieval ranking experiments",
            topic="neural retrieval ranking experiments",
            max_results=20,
        )
        strict = [self._paper(f"2401.0000{index}", f"Strict {index}") for index in range(1, 4)]
        with patch.object(
            ArxivConnector,
            "search_expression",
            return_value=ProviderSearchResult(provider="arxiv", candidates=strict),
        ) as search_expression:
            result = ArxivConnector().search(query)

        search_expression.assert_called_once()
        self.assertEqual(len(result.candidates), 3)


class OpenAlexSemanticSearchTests(unittest.TestCase):
    def test_semantic_search_uses_native_route_once_with_documented_bounds(self) -> None:
        session = CapturingSession()
        with patch.dict(
            os.environ,
            {
                "OPENALEX_SEMANTIC_SEARCH_ENABLED": "true",
                "OPENALEX_SEMANTIC_MIN_INTERVAL_SECONDS": "0",
            },
        ):
            connector = OpenAlexConnector(session=session)
            outcome = connector.search_semantic(
                DiscoveryQuery(
                    query_text="conceptual mismatch in technical retrieval " * 80,
                    max_results=100,
                )
            )

        self.assertIsNotNone(session.params)
        self.assertIn("search.semantic", session.params)
        self.assertNotIn("search", session.params)
        self.assertLessEqual(len(session.params["search.semantic"]), 2000)
        self.assertEqual(session.params["per-page"], 50)
        self.assertIn("relevance_score", session.params["select"])
        self.assertEqual(outcome.candidates[0].raw_metadata["retrieval_route"], "semantic")
        self.assertEqual(outcome.candidates[0].raw_metadata["provider_relevance_score"], 0.81)


if __name__ == "__main__":
    unittest.main()
