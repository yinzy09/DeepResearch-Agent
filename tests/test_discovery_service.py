from __future__ import annotations

import unittest

from deepresearch.application.discovery import (
    DiscoveryService,
    compact_scholarly_query,
    fuse_candidates,
    heuristic_query_variants,
    rank_papers,
    reciprocal_rank_fusion_score,
)
from deepresearch.domain import AuthorRef, DiscoveryQuery, PaperCandidate, ProviderSearchResult
from deepresearch.infrastructure.scholarly.base import compact_error, redact_url
from deepresearch.infrastructure.reranking import PaperRerankOutcome


class FakeConnector:
    def __init__(self, name: str, candidates: list[PaperCandidate] | None = None, error: Exception | None = None) -> None:
        self.name = name
        self.candidates = candidates or []
        self.error = error
        self.calls = 0
        self.last_query: DiscoveryQuery | None = None

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        self.calls += 1
        self.last_query = query
        if self.error:
            raise self.error
        return ProviderSearchResult(provider=self.name, candidates=self.candidates)


class FixedQueryPlanner:
    def __init__(self, queries: list[str]) -> None:
        self.queries = queries

    def plan(self, query: DiscoveryQuery) -> list[str]:
        return self.queries


class PlannerProviderFailure(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__("sensitive provider response")
        self.status_code = status_code


class RaisingQueryPlanner:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.calls = 0
        self.last_usage = {"input_tokens": 999}

    def plan(self, query: DiscoveryQuery) -> list[str]:
        del query
        self.calls += 1
        self.last_usage = {}
        raise PlannerProviderFailure(self.status_code)


class VariantConnector:
    name = "variant_fixture"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        self.queries.append(query.bibliographic_query)
        candidates = []
        if "graph signal propagation" in query.bibliographic_query:
            candidates.append(paper(self.name, "target", "Graph Signal Propagation for Sparse Sensors", source_rank=1))
        return ProviderSearchResult(provider=self.name, candidates=candidates)


class MultilingualVariantConnector:
    name = "multilingual_fixture"

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        if "graph signal propagation" in query.bibliographic_query:
            candidates = [
                paper(
                    self.name,
                    "target",
                    "Graph Signal Propagation for Sparse Sensors",
                    source_rank=9,
                    citation_count=3,
                )
            ]
        else:
            candidates = [
                paper(
                    self.name,
                    "noise",
                    "A Highly Cited Review of Clinical Risk Prediction",
                    source_rank=1,
                    citation_count=100000,
                )
            ]
        return ProviderSearchResult(provider=self.name, candidates=candidates)


class CapturingReranker:
    def __init__(self) -> None:
        self.query = ""
        self.paper_ids: list[str] = []

    def rerank(self, query: str, papers, *, limit: int) -> PaperRerankOutcome:
        self.query = query
        selected = []
        for index, original in enumerate(papers[:limit]):
            paper_copy = original.model_copy(deep=True)
            score = 1.0 - (index * 0.01)
            paper_copy.raw_metadata = {
                **paper_copy.raw_metadata,
                "managed_rerank_score": score,
                "managed_rerank_verified": True,
            }
            selected.append(paper_copy)
        self.paper_ids = [paper.provider_id for paper in papers]
        return PaperRerankOutcome(
            papers=selected,
            attempted=True,
            succeeded=True,
        )


class FailingReranker:
    def rerank(self, query: str, papers, *, limit: int) -> PaperRerankOutcome:
        return PaperRerankOutcome(
            papers=[],
            attempted=True,
            succeeded=False,
            error_type="ManagedRerankerUnavailable",
        )


class ErrorResultConnector:
    name = "error_result_fixture"

    def __init__(self) -> None:
        self.calls = 0

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        self.calls += 1
        return ProviderSearchResult(
            provider=self.name,
            error_type="ProviderTimeout",
            error_message="provider unavailable",
        )


class HybridRouteConnector:
    name = "hybrid_fixture"
    semantic_search_enabled = True

    def __init__(self) -> None:
        self.lexical_queries: list[str] = []
        self.semantic_queries: list[str] = []

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        self.lexical_queries.append(query.bibliographic_query)
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                paper(
                    self.name,
                    "lexical",
                    "Industrial Structures Damage Detection Methods",
                    source_rank=1,
                )
            ],
        )

    def search_semantic(self, query: DiscoveryQuery) -> ProviderSearchResult:
        self.semantic_queries.append(query.query_text)
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                paper(
                    self.name,
                    "semantic",
                    "Ultrasonic Non-Destructive Inspection of Composite Laminates",
                    abstract="Pulse echo tomography for subsurface flaw localization.",
                    source_rank=2,
                )
            ],
        )


class ExplodingSemanticConnector:
    name = "semantic_failure_fixture"
    semantic_search_enabled = True

    def __init__(self) -> None:
        self.lexical_calls = 0
        self.semantic_calls = 0

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        self.lexical_calls += 1
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                paper(
                    self.name,
                    "safe-lexical",
                    "Distributed Sensor Calibration",
                    source_rank=1,
                )
            ],
        )

    def search_semantic(self, query: DiscoveryQuery) -> ProviderSearchResult:
        self.semantic_calls += 1
        raise TimeoutError("semantic route timed out")


class SecondVariantRaisesConnector:
    name = "later_variant_failure_fixture"

    def __init__(self) -> None:
        self.calls = 0

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        self.calls += 1
        if self.calls > 1:
            raise TimeoutError("later lexical variant timed out")
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                paper(
                    self.name,
                    "first-success",
                    "Distributed Sensor Calibration",
                    source_rank=1,
                )
            ],
        )


class LargeHybridRouteConnector:
    name = "large_hybrid_fixture"
    semantic_search_enabled = True

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                paper(
                    self.name,
                    f"lexical-{index}",
                    f"Distributed Calibration Observation {index}",
                    source_rank=index + 1,
                )
                for index in range(100)
            ],
        )

    def search_semantic(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                paper(
                    self.name,
                    "semantic-mismatch",
                    "Ultrasonic Subsurface Inspection of Composite Laminates",
                    source_rank=1,
                )
            ],
        )


class BoundedCapturingReranker(CapturingReranker):
    max_candidates = 10


class PartialUnsafeTailReranker:
    max_candidates = 10

    def rerank(self, query: str, papers, *, limit: int) -> PaperRerankOutcome:
        lexical = next(paper for paper in papers if paper.provider_id == "lexical").model_copy(deep=True)
        lexical.raw_metadata = {
            **lexical.raw_metadata,
            "managed_rerank_score": 0.9,
            "managed_rerank_verified": True,
        }
        semantic = next(paper for paper in papers if paper.provider_id == "semantic")
        return PaperRerankOutcome(
            papers=[lexical, semantic],
            attempted=True,
            succeeded=True,
        )


class LeakyDiagnosticConnector:
    name = "leaky_diagnostic_fixture"

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                paper(
                    self.name,
                    "safe-paper",
                    "Distributed Sensor Calibration",
                    source_rank=1,
                )
            ],
            query_trace=[
                "https://provider.test/search?api_key=super-secret-value&mailto=user@example.test"
            ],
            route_errors={"auxiliary": "Bearer token-secret-value mailto=user@example.test"},
            error_type="PartialProviderFailure",
            error_message="api_key=super-secret-value",
        )


def paper(provider: str, provider_id: str, title: str, **kwargs) -> PaperCandidate:
    return PaperCandidate(provider=provider, provider_id=provider_id, title=title, **kwargs)


class DiscoveryFusionTests(unittest.TestCase):
    def test_http_402_query_planner_failure_is_observed_and_not_repeated(self) -> None:
        planner = RaisingQueryPlanner(402)
        service = DiscoveryService(
            [FakeConnector("fixture")],
            query_planner=planner,
            max_query_variants=1,
        )

        first = service.discover(DiscoveryQuery(query_text="first neutral retrieval question"))
        second = service.discover(DiscoveryQuery(query_text="second neutral retrieval question"))

        self.assertEqual(planner.calls, 1)
        self.assertEqual(first.metrics.query_planner_error_http_status, 402)
        self.assertFalse(first.metrics.query_planner_error_retryable)
        self.assertEqual(second.metrics.query_planner_error_http_status, 402)
        self.assertFalse(second.metrics.query_planner_attempted)
        self.assertEqual(first.metrics.model_input_tokens, 0)

    def test_provider_trace_redacts_credentials_and_contact_data(self) -> None:
        trace = redact_url("https://example.test/works?api_key=secret&mailto=user%40example.com&search=graph")
        self.assertNotIn("secret", trace)
        self.assertNotIn("user%40example.com", trace)
        self.assertIn("search=graph", trace)
        error = compact_error(RuntimeError("request failed https://example.test?api_key=secret&search=graph"))
        self.assertNotIn("secret", error)

    def test_doi_overlap_fuses_provider_records(self) -> None:
        candidates = [
            paper("openalex", "W1", "A General Retrieval Model", identifiers={"doi": "10.1/example"}, abstract="short"),
            paper(
                "semantic_scholar",
                "S1",
                "A General Retrieval Model",
                identifiers={"doi": "https://doi.org/10.1/example"},
                abstract="a substantially longer abstract",
            ),
        ]
        fused = fuse_candidates(candidates)
        self.assertEqual(len(fused), 1)
        self.assertEqual(set(fused[0].merged_providers), {"openalex", "semantic_scholar"})
        self.assertEqual(fused[0].abstract, "a substantially longer abstract")

    def test_verified_open_access_pdf_wins_independent_of_provider_order(self) -> None:
        closed = paper(
            "metadata_fixture",
            "closed",
            "A Neutral Multi-Source Study",
            identifiers={"doi": "10.1/neutral-oa"},
            pdf_url="https://example.test/unverified.pdf",
            is_open_access=False,
        )
        open_access = paper(
            "repository_fixture",
            "open",
            "A Neutral Multi-Source Study",
            identifiers={"doi": "10.1/neutral-oa"},
            pdf_url="https://repository.test/verified.pdf",
            is_open_access=True,
        )

        for candidates in ([closed, open_access], [open_access, closed]):
            with self.subTest(first_provider=candidates[0].provider):
                fused = fuse_candidates(candidates)
                self.assertEqual(len(fused), 1)
                self.assertIs(fused[0].is_open_access, True)
                self.assertEqual(fused[0].pdf_url, "https://repository.test/verified.pdf")

    def test_title_fingerprint_fuses_missing_identifier(self) -> None:
        candidates = [
            paper("crossref", "C1", "Evidence-Aware Retrieval: A Survey", year=2024, authors=[AuthorRef(name="Ming Li")]),
            paper("web", "W1", "Evidence aware retrieval — a survey", year=2024, authors=[AuthorRef(name="Ming Li")]),
        ]
        self.assertEqual(len(fuse_candidates(candidates)), 1)

    def test_rrf_preserves_independent_rank_lists_across_deduplicated_records(self) -> None:
        repeated = fuse_candidates(
            [
                paper(
                    "provider_a",
                    "a-8",
                    "Adaptive Calibration for Distributed Instruments",
                    identifiers={"doi": "10.1000/neutral-fusion"},
                    source_rank=8,
                    raw_metadata={
                        "rank_observations": [
                            {
                                "provider": "provider_a",
                                "route": "lexical",
                                "query_variant_index": 0,
                                "rank": 8,
                            }
                        ]
                    },
                ),
                paper(
                    "provider_b",
                    "b-8",
                    "Adaptive Calibration for Distributed Instruments",
                    identifiers={"doi": "10.1000/neutral-fusion"},
                    source_rank=8,
                    raw_metadata={
                        "rank_observations": [
                            {
                                "provider": "provider_b",
                                "route": "lexical",
                                "query_variant_index": 0,
                                "rank": 8,
                            }
                        ]
                    },
                ),
            ]
        )[0]
        isolated = fuse_candidates(
            [
                paper(
                    "provider_c",
                    "c-1",
                    "Adaptive Calibration for Distributed Devices",
                    source_rank=1,
                    raw_metadata={
                        "rank_observations": [
                            {
                                "provider": "provider_c",
                                "route": "lexical",
                                "query_variant_index": 0,
                                "rank": 1,
                            }
                        ]
                    },
                )
            ]
        )[0]

        self.assertGreater(reciprocal_rank_fusion_score(repeated), reciprocal_rank_fusion_score(isolated))
        self.assertEqual(len(repeated.raw_metadata["rank_observations"]), 2)


class DiscoveryRankingTests(unittest.TestCase):
    def test_query_planning_removes_request_boilerplate_without_case_rules(self) -> None:
        compact = compact_scholarly_query(
            "Can you point me to studies about robust optimization and noisy sensor labels?"
        )
        self.assertEqual(compact, "robust optimization noisy sensor labels")

    def test_chinese_query_planning_removes_request_boilerplate_without_domain_aliases(self) -> None:
        compact = compact_scholarly_query("请帮我调研一下稀疏传感器图上的信号传播最新研究进展，并且输出综述")
        self.assertEqual(compact, "稀疏传感器图上的信号传播")

    def test_query_planning_strips_common_search_and_report_actions(self) -> None:
        cases = [
            (
                "\u5e2e\u6211\u627e\u5927\u6a21\u578b\u663e\u5b58\u4f18\u5316\u7684\u76f8\u5173\u8bba\u6587\uff0c\u5e76\u4e14\u7ed9\u6211\u5199\u4e00\u7bc7\u7efc\u8ff0",
                "\u5927\u6a21\u578b\u663e\u5b58\u4f18\u5316",
            ),
            (
                "\u627e\u627e\u6a21\u578b\u63a8\u7406\u4f18\u5316\u76f8\u5173\u7684\u8bba\u6587 \u5e76\u751f\u6210",
                "\u6a21\u578b\u63a8\u7406\u4f18\u5316",
            ),
            (
                "\u627e\u627e\u81ea\u52a8\u9a7e\u9a76\u76f8\u5173\u7684\u8bba\u6587 \u5e76\u4e14\u7ed9\u6211\u4e00\u7bc7",
                "\u81ea\u52a8\u9a7e\u9a76",
            ),
            (
                "Find papers about large language model memory optimization and write a review",
                "large language model memory optimization",
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(compact_scholarly_query(raw), expected)

    def test_heuristic_variants_only_use_contiguous_input_terms(self) -> None:
        compact = compact_scholarly_query(
            "compare robust optimization methods for noisy labels in medical image classification"
        )
        variants = heuristic_query_variants(compact)
        self.assertEqual(
            variants,
            ["compare robust optimization methods noisy", "noisy labels medical image classification"],
        )
        compact_tokens = compact.split()
        for variant in variants:
            self.assertIn(variant, compact)
            self.assertTrue(set(variant.split()).issubset(compact_tokens))

    def test_successful_discovery_is_cached_by_typed_query(self) -> None:
        connector = FakeConnector("fixture", [paper("fixture", "1", "Graph Retrieval")])
        service = DiscoveryService([connector])
        query = DiscoveryQuery(query_text="Could you suggest literature about graph retrieval?")
        first = service.discover(query)
        second = service.discover(query)
        self.assertEqual(connector.calls, 1)
        self.assertFalse(first.metrics.cache_hit)
        self.assertTrue(second.metrics.cache_hit)
        self.assertEqual(connector.last_query.bibliographic_query, "graph retrieval")

    def test_provider_candidate_pool_overfetches_but_preserves_output_scope(self) -> None:
        connector = FakeConnector(
            "fixture",
            [paper("fixture", str(index), f"Graph Retrieval Study {index}") for index in range(40)],
        )
        service = DiscoveryService([connector], provider_candidate_limit=40)
        outcome = service.discover(
            DiscoveryQuery(
                query_text="graph retrieval",
                max_results=5,
                max_query_variants=1,
                allow_llm_query_planning=False,
            )
        )
        self.assertEqual(connector.last_query.max_results, 40)
        self.assertEqual(len(outcome.papers), 5)
        self.assertEqual(outcome.metrics.provider_candidate_limit, 40)

    def test_provider_error_without_candidates_stops_later_query_variants(self) -> None:
        connector = ErrorResultConnector()
        service = DiscoveryService([connector], max_query_variants=3)
        outcome = service.discover(
            DiscoveryQuery(
                query_text="robust calibration methods for distributed noisy environmental sensor networks",
                allow_llm_query_planning=False,
            )
        )
        self.assertEqual(connector.calls, 1)
        self.assertIn(connector.name, outcome.metrics.provider_errors)

    def test_later_lexical_variant_exception_preserves_earlier_candidates(self) -> None:
        connector = SecondVariantRaisesConnector()
        outcome = DiscoveryService([connector], max_query_variants=2).discover(
            DiscoveryQuery(
                query_text="distributed sensor calibration under changing environmental conditions",
                allow_llm_query_planning=False,
                max_query_variants=2,
            )
        )

        self.assertEqual(connector.calls, 2)
        self.assertEqual([item.provider_id for item in outcome.papers], ["first-success"])
        self.assertIn(connector.name, outcome.metrics.provider_errors)

    def test_native_semantic_route_runs_once_and_survives_zero_lexical_overlap(self) -> None:
        connector = HybridRouteConnector()
        reranker = CapturingReranker()
        service = DiscoveryService(
            [connector],
            max_query_variants=3,
            provider_candidate_limit=50,
            reranker=reranker,
        )
        query = DiscoveryQuery(
            query_text="methods for finding hidden damage inside industrial structures",
            allow_llm_query_planning=False,
            max_query_variants=3,
        )

        outcome = service.discover(query)

        self.assertEqual(len(connector.lexical_queries), 3)
        self.assertEqual(len(connector.semantic_queries), 1)
        self.assertIn(query.query_text, connector.semantic_queries[0])
        self.assertIn("semantic", {item.provider_id for item in outcome.papers})
        semantic = next(item for item in outcome.papers if item.provider_id == "semantic")
        self.assertEqual(semantic.raw_metadata["lexical_topic_score"], 0.0)
        self.assertEqual(semantic.raw_metadata["retrieval_routes"], ["semantic"])
        self.assertEqual(outcome.metrics.zero_lexical_candidates_retained, 1)
        self.assertEqual(outcome.metrics.retrieval_route_counts["semantic"], 1)
        self.assertEqual(outcome.metrics.nonlexical_candidates_for_rerank, 1)

    def test_semantic_only_zero_overlap_is_not_a_final_result_without_reranking(self) -> None:
        connector = HybridRouteConnector()
        outcome = DiscoveryService(
            [connector],
            max_query_variants=1,
            provider_candidate_limit=50,
        ).discover(
            DiscoveryQuery(
                query_text="methods for finding hidden damage inside industrial structures",
                allow_llm_query_planning=False,
                max_query_variants=1,
            )
        )

        self.assertNotIn("semantic", {item.provider_id for item in outcome.papers})
        self.assertEqual(outcome.metrics.zero_lexical_candidates_retained, 0)

    def test_failed_reranker_falls_back_without_unverified_semantic_only_results(self) -> None:
        connector = HybridRouteConnector()
        service = DiscoveryService(
            [connector],
            max_query_variants=1,
            reranker=FailingReranker(),
        )
        query = DiscoveryQuery(
            query_text="methods for finding hidden damage inside industrial structures",
            allow_llm_query_planning=False,
            max_query_variants=1,
        )
        outcome = service.discover(query)
        cached = service.discover(query)

        self.assertEqual({item.provider_id for item in outcome.papers}, {"lexical"})
        self.assertEqual(outcome.metrics.nonlexical_candidates_for_rerank, 1)
        self.assertEqual(outcome.metrics.rerank_error, "ManagedRerankerUnavailable")
        self.assertTrue(cached.metrics.cache_hit)
        self.assertEqual(len(connector.lexical_queries), 1)
        self.assertEqual(len(connector.semantic_queries), 1)

    def test_unscored_semantic_tail_is_rejected_even_when_reranker_claims_success(self) -> None:
        outcome = DiscoveryService(
            [HybridRouteConnector()],
            max_query_variants=1,
            reranker=PartialUnsafeTailReranker(),
        ).discover(
            DiscoveryQuery(
                query_text="methods for finding hidden damage inside industrial structures",
                allow_llm_query_planning=False,
                max_query_variants=1,
            )
        )

        self.assertEqual([item.provider_id for item in outcome.papers], ["lexical"])
        self.assertTrue(outcome.metrics.rerank_succeeded)

    def test_route_balanced_window_exposes_semantic_lane_to_bounded_reranker(self) -> None:
        reranker = BoundedCapturingReranker()
        outcome = DiscoveryService(
            [LargeHybridRouteConnector()],
            max_query_variants=1,
            reranker=reranker,
        ).discover(
            DiscoveryQuery(
                query_text="distributed calibration",
                max_results=5,
                allow_llm_query_planning=False,
                max_query_variants=1,
            )
        )

        self.assertIn("semantic-mismatch", reranker.paper_ids)
        self.assertLessEqual(len(reranker.paper_ids), reranker.max_candidates)
        self.assertIn("semantic-mismatch", {paper.provider_id for paper in outcome.papers})
        self.assertGreater(outcome.metrics.rerank_route_counts.get("semantic", 0), 0)

    def test_semantic_route_exception_preserves_and_short_caches_lexical_success(self) -> None:
        connector = ExplodingSemanticConnector()
        service = DiscoveryService([connector], max_query_variants=1)
        query = DiscoveryQuery(
            query_text="distributed sensor calibration",
            allow_llm_query_planning=False,
            max_query_variants=1,
        )

        first = service.discover(query)
        second = service.discover(query)

        self.assertEqual([item.provider_id for item in first.papers], ["safe-lexical"])
        self.assertNotIn(connector.name, first.metrics.provider_errors)
        self.assertIn(f"{connector.name}:semantic", first.metrics.retrieval_route_errors)
        self.assertEqual(connector.lexical_calls, 1)
        self.assertEqual(connector.semantic_calls, 1)
        self.assertTrue(second.metrics.cache_hit)

    def test_zero_overlap_from_lexical_route_is_still_filtered(self) -> None:
        connector = FakeConnector(
            "fixture",
            [paper("fixture", "noise", "Marine Ecology of Coastal Wetlands", source_rank=1)],
        )
        outcome = DiscoveryService([connector]).discover(
            DiscoveryQuery(
                query_text="distributed sensor calibration",
                max_query_variants=1,
                allow_llm_query_planning=False,
            )
        )

        self.assertEqual(outcome.papers, [])

    def test_connector_diagnostics_are_redacted_again_at_application_boundary(self) -> None:
        outcome = DiscoveryService([LeakyDiagnosticConnector()], max_query_variants=1).discover(
            DiscoveryQuery(
                query_text="distributed sensor calibration",
                allow_llm_query_planning=False,
                max_query_variants=1,
            )
        )
        serialized = outcome.model_dump_json()

        self.assertNotIn("super-secret-value", serialized)
        self.assertNotIn("token-secret-value", serialized)
        self.assertNotIn("user@example.test", serialized)
        self.assertIn("[REDACTED]", serialized)

    def test_multi_query_planning_expands_a_category_then_fuses_normally(self) -> None:
        connector = VariantConnector()
        service = DiscoveryService(
            [connector],
            query_planner=FixedQueryPlanner(["graph signal propagation sparse sensors"]),
        )
        outcome = service.discover(DiscoveryQuery(query_text="methods for propagating signals across sparse sensor graphs"))
        self.assertEqual(outcome.papers[0].provider_id, "target")
        self.assertEqual(len(connector.queries), 3)
        self.assertIn("graph signal propagation sparse sensors", outcome.metrics.planned_queries)

    def test_multilingual_planner_variants_participate_in_final_ranking(self) -> None:
        service = DiscoveryService(
            [MultilingualVariantConnector()],
            query_planner=FixedQueryPlanner(["graph signal propagation sparse sensors"]),
            max_query_variants=2,
        )
        outcome = service.discover(
            DiscoveryQuery(
                query_text="请综述稀疏传感器图上的信号传播方法",
                max_results=20,
                max_query_variants=2,
            )
        )
        self.assertEqual([paper.provider_id for paper in outcome.papers], ["target"])
        self.assertIn("graph signal propagation sparse sensors", outcome.metrics.planned_queries)

    def test_managed_reranker_receives_bounded_planner_variants(self) -> None:
        reranker = CapturingReranker()
        service = DiscoveryService(
            [MultilingualVariantConnector()],
            query_planner=FixedQueryPlanner(["graph signal propagation sparse sensors"]),
            max_query_variants=2,
            reranker=reranker,
        )
        service.discover(
            DiscoveryQuery(
                query_text="请综述稀疏传感器图上的信号传播方法",
                max_results=2,
                max_query_variants=2,
            )
        )
        self.assertIn("请综述稀疏传感器图上的信号传播方法", reranker.query)
        self.assertIn("graph signal propagation sparse sensors", reranker.query)
        self.assertLessEqual(len(reranker.query), 1200)

    def test_exact_topic_relevance_beats_unrelated_citation_popularity(self) -> None:
        query = DiscoveryQuery(query_text="retrieval augmented generation medicine", topic="retrieval augmented generation medicine")
        fused = fuse_candidates(
            [
                paper("openalex", "W1", "Retrieval Augmented Generation for Medical Question Answering", citation_count=5, source_rank=2),
                paper("openalex", "W2", "A Highly Cited General Systems Survey", citation_count=100000, source_rank=1),
            ]
        )
        ranked = rank_papers(fused, query)
        self.assertEqual(ranked[0].provider_id, "W1")

    def test_recency_sort_breaks_equivalent_relevance_toward_newer_work(self) -> None:
        query = DiscoveryQuery(
            query_text="neutral graph retrieval",
            topic="neutral graph retrieval",
            sort_mode="relevance_then_recency",
        )
        fused = fuse_candidates(
            [
                paper("openalex", "old", "Neutral Graph Retrieval Framework", year=2018, citation_count=10),
                paper("openalex", "new", "Neutral Graph Retrieval Architecture", year=2025, citation_count=10),
            ]
        )

        ranked = rank_papers(fused, query)

        self.assertEqual(ranked[0].provider_id, "new")
        self.assertEqual(ranked[0].raw_metadata["sort_mode"], "relevance_then_recency")

    def test_partial_provider_failure_preserves_other_results(self) -> None:
        query = DiscoveryQuery(query_text="graph retrieval")
        service = DiscoveryService(
            [
                FakeConnector("failed", error=TimeoutError("timeout")),
                FakeConnector("working", [paper("working", "1", "Graph Retrieval")]),
            ]
        )
        outcome = service.discover(query)
        self.assertEqual(len(outcome.papers), 1)
        self.assertIn("failed", outcome.metrics.provider_errors)

    def test_year_policy_filters_a_category_not_a_named_case(self) -> None:
        query = DiscoveryQuery(query_text="agent evaluation", year_from=2022, year_to=2024)
        service = DiscoveryService(
            [FakeConnector("fixture", [paper("fixture", "old", "Agent Evaluation", year=2020), paper("fixture", "new", "Agent Evaluation Methods", year=2023)])]
        )
        outcome = service.discover(query)
        self.assertEqual([item.provider_id for item in outcome.papers], ["new"])

    def test_scope_can_select_providers_without_provider_logic_leaking(self) -> None:
        first = FakeConnector("semantic_scholar", [paper("semantic_scholar", "s1", "Selected Source")])
        second = FakeConnector("crossref", [paper("crossref", "c1", "Other Source")])
        outcome = DiscoveryService([first, second]).discover(
            DiscoveryQuery(query_text="selected source", providers=["Semantic Scholar"])
        )
        self.assertEqual(first.calls, 1)
        self.assertEqual(second.calls, 0)
        self.assertEqual(outcome.papers[0].provider_id, "s1")

    def test_unconfigured_requested_provider_is_an_explicit_availability_error(self) -> None:
        configured = FakeConnector("crossref", [paper("crossref", "c1", "Other Source")])
        outcome = DiscoveryService([configured]).discover(
            DiscoveryQuery(query_text="selected source", providers=["OpenAlex"])
        )
        self.assertEqual(configured.calls, 0)
        self.assertEqual(outcome.papers, [])
        self.assertEqual(outcome.metrics.provider_errors["openalex"], "requested provider is not configured")

    def test_language_and_inclusion_exclusion_screening_are_generic(self) -> None:
        connector = FakeConnector(
            "fixture",
            [
                paper("fixture", "keep", "Randomized retrieval trial", abstract="adult clinical benchmark", language="en"),
                paper("fixture", "language", "Randomized retrieval trial", abstract="adult clinical benchmark", language="fr"),
                paper("fixture", "exclude", "Animal retrieval trial", abstract="adult clinical benchmark", language="en"),
                paper("fixture", "unknown", "Randomized retrieval study", abstract="adult clinical benchmark"),
            ],
        )
        outcome = DiscoveryService([connector]).discover(
            DiscoveryQuery(
                query_text="retrieval trial",
                languages=["en"],
                inclusion_criteria=["clinical benchmark"],
                exclusion_criteria=["animal trial"],
            )
        )
        self.assertEqual({item.provider_id for item in outcome.papers}, {"keep", "unknown"})


if __name__ == "__main__":
    unittest.main()
