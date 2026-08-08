from __future__ import annotations

import unittest

from deepresearch.application.discovery import DiscoveryService
from deepresearch.domain import DiscoveryQuery, PaperCandidate, ProviderSearchResult
from deepresearch.infrastructure.scholarly.arxiv_connector import ArxivConnector
from deepresearch.infrastructure.scholarly.crossref import CrossrefConnector
from deepresearch.infrastructure.scholarly.openalex import OpenAlexConnector
from deepresearch.infrastructure.scholarly.semantic_scholar import SemanticScholarConnector


class FakeResponse:
    def __init__(self, payload=None, *, content: bytes = b"") -> None:
        self._payload = payload
        self.content = content
        self.status_code = 200
        self.headers = {}
        self.url = "https://provider.test/search"

    def json(self):
        return self._payload

    def raise_for_status(self) -> None:
        return None


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response

    def get(self, *args, **kwargs):
        return self.response


class SkippingFixtureConnector:
    name = "skipping_fixture"

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return ProviderSearchResult(
            provider=self.name,
            candidates=[PaperCandidate(provider=self.name, provider_id="good", title="Valid Paper")],
            skipped_invalid_items=2,
        )


class ScholarlyBoundaryTests(unittest.TestCase):
    def test_json_connectors_skip_a_bad_row_without_losing_valid_rows(self) -> None:
        cases = [
            (
                OpenAlexConnector,
                {"results": [{"id": "W-bad", "display_name": ""}, {"id": "W-good", "display_name": "Valid OpenAlex Paper"}]},
                "Valid OpenAlex Paper",
            ),
            (
                SemanticScholarConnector,
                {"data": [{"paperId": "S-bad", "title": ""}, {"paperId": "S-good", "title": "Valid S2 Paper"}]},
                "Valid S2 Paper",
            ),
            (
                CrossrefConnector,
                {"message": {"items": [{"URL": "bad", "title": []}, {"DOI": "10.1/good", "title": ["Valid Crossref Paper"]}]}},
                "Valid Crossref Paper",
            ),
        ]
        query = DiscoveryQuery(query_text="valid paper", max_results=2)
        for connector_type, payload, expected_title in cases:
            with self.subTest(connector=connector_type.__name__):
                result = connector_type(session=FakeSession(FakeResponse(payload))).search(query)
                self.assertIsNone(result.error_type)
                self.assertEqual(result.skipped_invalid_items, 1)
                self.assertEqual([candidate.title for candidate in result.candidates], [expected_title])

    def test_arxiv_skips_a_bad_entry_without_losing_valid_entries(self) -> None:
        content = b'''<feed xmlns="http://www.w3.org/2005/Atom">
        <entry><id>https://arxiv.org/abs/bad</id><summary>Missing title.</summary></entry>
        <entry><id>https://arxiv.org/abs/2401.00001</id><title>Valid arXiv Paper</title>
        <summary>Valid abstract.</summary><published>2024-01-01T00:00:00Z</published></entry>
        </feed>'''
        connector = ArxivConnector(session=FakeSession(FakeResponse(content=content)))
        result = connector.search(DiscoveryQuery(query_text="valid paper", max_results=2))
        self.assertIsNone(result.error_type)
        self.assertEqual(result.skipped_invalid_items, 1)
        self.assertEqual([candidate.title for candidate in result.candidates], ["Valid arXiv Paper"])

    def test_an_entirely_invalid_nonempty_batch_is_a_provider_error(self) -> None:
        response = FakeResponse({"results": [{"id": "W-bad", "display_name": ""}]})
        result = OpenAlexConnector(session=FakeSession(response)).search(
            DiscoveryQuery(query_text="invalid payload", max_results=1)
        )
        self.assertEqual(result.error_type, "InvalidProviderPayload")
        self.assertEqual(result.skipped_invalid_items, 1)
        self.assertEqual(result.candidates, [])

    def test_discovery_metrics_preserve_invalid_record_counts(self) -> None:
        outcome = DiscoveryService([SkippingFixtureConnector()]).discover(
            DiscoveryQuery(
                query_text="valid paper",
                max_results=1,
                max_query_variants=1,
                allow_llm_query_planning=False,
            )
        )
        self.assertEqual(outcome.metrics.provider_skipped_invalid_items, {"skipping_fixture": 2})


if __name__ == "__main__":
    unittest.main()
