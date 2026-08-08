from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from deepresearch.application.discovery import DiscoveryService
from deepresearch.application.synthesis import default_claim_generator
from deepresearch.domain import (
    AuthorRef,
    DiscoveryQuery,
    EvidenceSpan,
    PaperCandidate,
    PaperRecord,
    ProviderSearchResult,
    SourceDocument,
)
from deepresearch.infrastructure.documents import IngestionOutcome
from deepresearch.infrastructure.reranking import PaperRerankOutcome
from deepresearch.research_projects import (
    append_run_event,
    claim_research_run,
    create_research_project,
    create_research_run,
    get_research_run_for_user,
    list_project_evidence,
    list_project_documents,
    list_project_claims,
    list_project_matrix,
    list_project_papers,
    list_project_reports,
    list_runnable_research_runs,
    list_research_run_events,
    list_research_run_events_after,
    list_research_run_steps,
    request_research_run_cancel,
    resume_research_run,
    update_research_run_plan,
    upsert_research_report,
)
from deepresearch.research_run_service import (
    _ingest_full_text,
    _usable_api_credential,
    build_discovery_query,
    build_project_plan,
    execute_research_run,
    infer_relative_year_window,
    recompose_completed_review,
)
from deepresearch.storage import reset_storage_runtime


class FixtureConnector:
    name = "fixture"

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                PaperCandidate(
                    provider=self.name,
                    provider_id="fixture-1",
                    title="Retrieval Augmented Generation for Clinical Question Answering",
                    abstract="The study evaluates retrieval grounded answers on a clinical benchmark.",
                    year=2024,
                    authors=[AuthorRef(name="Researcher One")],
                    identifiers={"doi": "10.1000/fixture"},
                    source_url="https://example.test/paper",
                    citation_count=10,
                    source_rank=1,
                )
            ],
        )


class ProviderCredentialTests(unittest.TestCase):
    def test_placeholder_and_non_ascii_credentials_are_not_usable(self) -> None:
        with patch.dict(os.environ, {"FIXTURE_API_KEY": "pending"}):
            self.assertFalse(_usable_api_credential("FIXTURE_API_KEY"))
        with patch.dict(os.environ, {"FIXTURE_API_KEY": "\u7533\u8bf7\u4e2d"}):
            self.assertFalse(_usable_api_credential("FIXTURE_API_KEY"))
        with patch.dict(os.environ, {"FIXTURE_API_KEY": "ascii-key-123"}):
            self.assertTrue(_usable_api_credential("FIXTURE_API_KEY"))


class FailingDiscoveryService:
    connectors: list[FixtureConnector] = []

    def discover(self, query: DiscoveryQuery):
        raise TimeoutError("temporary provider outage")


class FailedProviderConnector:
    name = "failed_provider"

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        raise TimeoutError("credential=private provider transport failed")


class FullTextConnector:
    name = "fulltext_fixture"

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                PaperCandidate(
                    provider=self.name,
                    provider_id="full-1",
                    title="Full Text Retrieval Evidence",
                    abstract="Abstract evidence.",
                    year=2024,
                    pdf_url="https://example.test/full.pdf",
                    source_url="https://example.test/paper",
                    is_open_access=True,
                    source_rank=1,
                )
            ],
        )


class CitationExpansionConnector(FixtureConnector):
    name = "citation_fixture"

    def expand_citations(self, seeds, query, limit):
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                PaperCandidate(
                    provider=self.name,
                    provider_id="cited-1",
                    title="Clinical Retrieval Evidence Evaluation",
                    abstract="The cited study evaluates retrieval evidence on a clinical benchmark.",
                    year=2023,
                    identifiers={"doi": "10.1000/cited"},
                    source_rank=1,
                )
            ][:limit],
        )


class SemanticCitationConnector:
    name = "semantic_citation_fixture"
    semantic_search_enabled = True

    def search(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                PaperCandidate(
                    provider=self.name,
                    provider_id="lexical-seed",
                    title="Distributed Sensor Calibration",
                    abstract="Calibration evidence for distributed instruments.",
                    source_rank=1,
                )
            ],
        )

    def search_semantic(self, query: DiscoveryQuery) -> ProviderSearchResult:
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                PaperCandidate(
                    provider=self.name,
                    provider_id="semantic-only",
                    title="Ultrasonic Subsurface Inspection of Composite Laminates",
                    abstract="Pulse echo tomography localizes internal flaws.",
                    source_rank=1,
                )
            ],
        )

    def expand_citations(self, seeds, query, limit):
        return ProviderSearchResult(
            provider=self.name,
            candidates=[
                PaperCandidate(
                    provider=self.name,
                    provider_id="citation-result",
                    title="Distributed Calibration Evidence from Reference Networks",
                    source_rank=1,
                )
            ][:limit],
        )


class VerifyingFixtureReranker:
    max_candidates = 20

    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, query: str, papers: list[PaperRecord], *, limit: int) -> PaperRerankOutcome:
        self.calls += 1
        selected: list[PaperRecord] = []
        for index, original in enumerate(papers[:limit]):
            paper = original.model_copy(deep=True)
            score = 1.0 - (index * 0.01)
            paper.raw_metadata = {
                **paper.raw_metadata,
                "managed_rerank_score": score,
                "managed_rerank_verified": True,
            }
            selected.append(paper)
        return PaperRerankOutcome(
            papers=selected,
            attempted=True,
            succeeded=True,
        )


class FixtureIngestionService:
    def ingest(self, papers):
        paper = papers[0]
        document = SourceDocument(
            document_id="doc-full-1",
            paper_id=paper.paper_id,
            kind="pdf",
            source_url=paper.pdf_url,
            local_uri="fixture.pdf",
            content_sha256="b" * 64,
            access_status="open_access",
            parser_name="fixture",
            parser_version="1",
            page_count=1,
        )
        evidence = EvidenceSpan(
            evidence_id="ev-full-1",
            paper_id=paper.paper_id,
            document_id=document.document_id,
            text="The full text reports improved evidence recall.",
            page_number=1,
            char_start=0,
            char_end=47,
            is_full_text=True,
            confidence=0.9,
        )
        return IngestionOutcome(documents=[document], evidence=[evidence], skipped={}, errors={})


class RecordingIngestionService:
    def __init__(self) -> None:
        self.paper_count = -1
        self.calls = 0
        self.paper_ids: list[str] = []

    def ingest(self, papers):
        self.calls += 1
        self.paper_count = len(papers)
        self.paper_ids = [paper.paper_id for paper in papers]
        return IngestionOutcome(documents=[], evidence=[], skipped={}, errors={})


class RelativeYearWindowTests(unittest.TestCase):
    def test_relative_time_phrases_resolve_to_inclusive_rolling_windows(self) -> None:
        cases = [
            ("梳理近三年的通用研究进展", (2024, 2026)),
            ("总结最近的通用研究进展", (2022, 2026)),
            ("总结该方向的近期工作", (2022, 2026)),
            ("Review work from the past 2 years", (2025, 2026)),
            ("Summarize recent advances in this field", (2022, 2026)),
        ]

        for query, expected in cases:
            with self.subTest(query=query):
                self.assertEqual(
                    infer_relative_year_window(query, current_year=2026),
                    expected,
                )

    def test_explicit_scope_years_take_precedence_over_relative_language(self) -> None:
        query = build_discovery_query(
            "Summarize recent advances in a general field",
            {"intent": "search_papers", "topic": "a general field"},
            {"year_from": 2019, "year_to": 2021},
        )

        self.assertEqual((query.year_from, query.year_to), (2019, 2021))

    def test_query_builder_applies_the_relative_window_contract(self) -> None:
        with patch(
            "deepresearch.research_run_service.infer_relative_year_window",
            side_effect=lambda query, **kwargs: infer_relative_year_window(
                query,
                current_year=2026,
                **kwargs,
            ),
        ):
            query = build_discovery_query(
                "Review work from the past 2 years",
                {"intent": "search_papers", "topic": "a general field"},
            )

        self.assertEqual((query.year_from, query.year_to), (2025, 2026))

    def test_request_without_temporal_intent_does_not_add_a_year_filter(self) -> None:
        self.assertEqual(
            infer_relative_year_window(
                "Compare two general research approaches",
                current_year=2026,
            ),
            (None, None),
        )
        query = build_discovery_query(
            "Compare two general research approaches",
            {"intent": "search_papers", "topic": "general research approaches"},
        )
        self.assertIsNone(query.year_from)
        self.assertIsNone(query.year_to)


class ResearchRunServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_backend = os.environ.get("STORAGE_BACKEND")
        self.previous_path = os.environ.get("SQLITE_STORAGE_DB_PATH")
        self.previous_openai_key = os.environ.get("OPENAI_API_KEY")
        self.previous_dense_retrieval = os.environ.get("EVIDENCE_DENSE_RETRIEVAL_ENABLED")
        os.environ["STORAGE_BACKEND"] = "sqlite"
        os.environ["SQLITE_STORAGE_DB_PATH"] = os.path.join(self.temp_dir.name, "research.db")
        os.environ.pop("OPENAI_API_KEY", None)
        os.environ["EVIDENCE_DENSE_RETRIEVAL_ENABLED"] = "false"
        default_claim_generator.cache_clear()
        reset_storage_runtime()

    def tearDown(self) -> None:
        default_claim_generator.cache_clear()
        reset_storage_runtime()
        if self.previous_backend is None:
            os.environ.pop("STORAGE_BACKEND", None)
        else:
            os.environ["STORAGE_BACKEND"] = self.previous_backend
        if self.previous_path is None:
            os.environ.pop("SQLITE_STORAGE_DB_PATH", None)
        else:
            os.environ["SQLITE_STORAGE_DB_PATH"] = self.previous_path
        if self.previous_openai_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = self.previous_openai_key
        if self.previous_dense_retrieval is None:
            os.environ.pop("EVIDENCE_DENSE_RETRIEVAL_ENABLED", None)
        else:
            os.environ["EVIDENCE_DENSE_RETRIEVAL_ENABLED"] = self.previous_dense_retrieval
        self.temp_dir.cleanup()

    def test_discovery_query_applies_general_scope_and_year_policy(self) -> None:
        query = build_discovery_query(
            "recent medical retrieval papers",
            {"intent": "search_papers", "topic": "medical retrieval", "year": 2022, "year_is_lower_bound": True, "count": 50},
            {"max_papers": 15, "include_preprints": False},
        )
        self.assertEqual(query.year_from, 2022)
        self.assertIsNone(query.year_to)
        self.assertEqual(query.max_results, 15)
        self.assertFalse(query.include_preprints)

    def test_project_plan_fallback_separates_topic_from_report_request(self) -> None:
        raw_query = (
            "\u5e2e\u6211\u627e\u5927\u6a21\u578b\u663e\u5b58\u4f18\u5316\u7684\u76f8\u5173\u8bba\u6587\uff0c"
            "\u5e76\u4e14\u7ed9\u6211\u5199\u4e00\u7bc7\u7efc\u8ff0"
        )
        normalized, _ = build_project_plan(raw_query, intent_planner=None)

        self.assertEqual(normalized["question"], raw_query)
        self.assertEqual(normalized["topic"], "\u5927\u6a21\u578b\u663e\u5b58\u4f18\u5316")
        self.assertIn("project_runner_topic_fallback", normalized["risk_flags"])
        self.assertIn("deterministic_topic_normalized", normalized["risk_flags"])
        self.assertEqual(normalized["normalization_trace"][-1]["decision"], "topic_compacted")

        discovery_query = build_discovery_query(raw_query, normalized)
        self.assertEqual(discovery_query.query_text, raw_query)
        self.assertEqual(discovery_query.topic, "\u5927\u6a21\u578b\u663e\u5b58\u4f18\u5316")

    def test_v2_plan_is_typed_and_scope_owns_default_paper_count(self) -> None:
        normalized, plan = build_project_plan("Find evidence grounded retrieval papers")
        self.assertEqual(
            [step["kind"] for step in plan],
            ["discover", "screen", "expand_citations", "ingest", "build_matrix", "synthesize", "verify"],
        )
        self.assertTrue(all(step.get("step_id") for step in plan))
        query = build_discovery_query("Find evidence grounded retrieval papers", normalized, {"max_papers": 17})
        self.assertEqual(query.max_results, 17)

    def test_explicit_requested_count_overrides_scope_without_case_rules(self) -> None:
        normalized, _ = build_project_plan("Find 12 papers about multilingual retrieval")
        query = build_discovery_query("Find 12 papers about multilingual retrieval", normalized, {"max_papers": 20})
        self.assertEqual(query.max_results, 12)

    def test_explicit_quoted_paper_title_is_parsed_without_an_llm(self) -> None:
        normalized, _ = build_project_plan('Find the paper "A General Research Title" and summarize it')
        self.assertEqual(normalized["paper_title"], "A General Research Title")
        self.assertIsNone(normalized["topic"])
        self.assertIn("deterministic_explicit_title", normalized["risk_flags"])

    def test_chinese_book_title_marker_is_parsed_as_a_paper_title(self) -> None:
        normalized, _ = build_project_plan("查找论文《一种通用的证据检索方法》并总结其局限")
        self.assertEqual(normalized["paper_title"], "一种通用的证据检索方法")
        self.assertIsNone(normalized["topic"])

    def test_quoted_concept_without_a_title_cue_remains_a_topic_query(self) -> None:
        normalized, _ = build_project_plan('Compare "causal inference" with representation learning')
        self.assertIsNone(normalized["paper_title"])
        self.assertEqual(normalized["topic"], 'Compare "causal inference" with representation learning')

    def test_budget_caps_scope_and_disables_llm_query_planning(self) -> None:
        query = build_discovery_query(
            "Find retrieval papers",
            {"intent": "search_papers", "topic": "retrieval"},
            {
                "max_papers": 100,
                "source_names": ["Crossref"],
                "languages": ["en"],
                "budget": {"max_papers": 7, "max_llm_calls": 0, "max_query_variants": 2},
            },
        )
        self.assertEqual(query.max_results, 7)
        self.assertEqual(query.providers, ["Crossref"])
        self.assertFalse(query.allow_llm_query_planning)
        self.assertEqual(query.max_query_variants, 2)

    def test_run_uses_typed_discovery_and_persists_structured_assets(self) -> None:
        user_id = "user-1"
        project = create_research_project(
            user_id,
            "Clinical RAG",
            "Find papers on retrieval augmented generation for clinical question answering",
            {"year_from": 2020, "max_papers": 10},
        )
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        execute_research_run(run["run_id"], user_id, discovery_service=DiscoveryService([FixtureConnector()]))

        completed = get_research_run_for_user(run["run_id"], user_id)
        self.assertEqual(completed["status"], "completed")
        papers = list_project_papers(project["project_id"], user_id)
        evidence = list_project_evidence(project["project_id"], user_id)
        reports = list_project_reports(project["project_id"], user_id)
        events = list_research_run_events(run["run_id"], user_id)
        self.assertEqual(papers[0]["metadata"]["identifiers"]["doi"], "10.1000/fixture")
        self.assertEqual(evidence[0]["document_kind"], "abstract")
        self.assertEqual(evidence[0]["provenance"]["evidence_scope"], "abstract_only")
        self.assertEqual(reports[0]["metadata"]["report_kind"], "verified_review")
        self.assertEqual(reports[0]["status"], "limited")
        self.assertEqual(completed["metrics"]["review_quality_status"], "limited")
        self.assertEqual(events[-1]["event_type"], "completed")
        steps = list_research_run_steps(run["run_id"], user_id)
        self.assertEqual([step["status"] for step in steps], ["completed"] * 6)
        self.assertIn("compose_review", [step["step_id"] for step in steps])
        self.assertEqual(len(list_project_matrix(project["project_id"], user_id)), 1)
        self.assertEqual(
            list_project_claims(project["project_id"], user_id)[0]["verification_status"],
            "partially_supported",
        )

    def test_failed_run_resumes_from_completed_checkpoint(self) -> None:
        user_id = "user-2"
        project = create_research_project(user_id, "Resume", "Find graph retrieval papers", {})
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)

        execute_research_run(run["run_id"], user_id, discovery_service=FailingDiscoveryService())
        failed = get_research_run_for_user(run["run_id"], user_id)
        self.assertEqual(failed["status"], "failed")
        failed_steps = list_research_run_steps(run["run_id"], user_id)
        self.assertEqual(failed_steps[0]["status"], "completed")
        self.assertEqual(failed_steps[1]["status"], "failed")
        self.assertEqual(failed_steps[1]["attempt"], 3)
        self.assertIn("upstream_timeout", failed["error_message"])
        self.assertNotIn("temporary provider outage", failed["error_message"])

        self.assertIsNotNone(resume_research_run(run["run_id"], user_id))
        execute_research_run(run["run_id"], user_id, discovery_service=DiscoveryService([FixtureConnector()]))
        completed = get_research_run_for_user(run["run_id"], user_id)
        resumed_steps = list_research_run_steps(run["run_id"], user_id)
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(resumed_steps[0]["attempt"], 1)
        self.assertEqual(resumed_steps[1]["attempt"], 1)

    def test_identical_synthesis_across_runs_uses_run_scoped_artifact_ids(self) -> None:
        user_id = "run-scoped-claim-user"
        project = create_research_project(
            user_id,
            "Repeated synthesis",
            "Find papers on retrieval augmented generation for clinical question answering",
            {},
        )
        _, plan = build_project_plan(project["research_question"])
        runs = [
            create_research_run(project["project_id"], user_id, project["research_question"], plan)
            for _ in range(2)
        ]
        for run in runs:
            execute_research_run(run["run_id"], user_id, discovery_service=DiscoveryService([FixtureConnector()]))
            self.assertEqual(get_research_run_for_user(run["run_id"], user_id)["status"], "completed")
        claims = list_project_claims(project["project_id"], user_id)
        self.assertEqual(len(claims), 2)
        self.assertEqual(len({claim["claim_id"] for claim in claims}), 2)

    def test_zero_candidates_from_provider_errors_fails_instead_of_publishing_empty_success(self) -> None:
        user_id = "user-provider-outage"
        project = create_research_project(user_id, "Outage", "Find resilient retrieval papers", {})
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)

        execute_research_run(
            run["run_id"],
            user_id,
            discovery_service=DiscoveryService([FailedProviderConnector()]),
        )

        failed = get_research_run_for_user(run["run_id"], user_id)
        steps = list_research_run_steps(run["run_id"], user_id)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(steps[1]["attempt"], 3)
        self.assertIn("upstream_unavailable", failed["error_message"])
        self.assertNotIn("private", failed["error_message"])
        self.assertEqual(list_project_reports(project["project_id"], user_id), [])

    def test_queued_run_can_be_cancelled_cooperatively(self) -> None:
        user_id = "user-3"
        project = create_research_project(user_id, "Cancel", "Find cancellable research", {})
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        self.assertTrue(request_research_run_cancel(run["run_id"], user_id))
        execute_research_run(run["run_id"], user_id, discovery_service=DiscoveryService([FixtureConnector()]))
        cancelled = get_research_run_for_user(run["run_id"], user_id)
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(list_research_run_steps(run["run_id"], user_id), [])

    def test_event_sequence_is_unique_under_concurrent_writes(self) -> None:
        user_id = "user-4"
        project = create_research_project(user_id, "Events", "Find event ordering papers", {})
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda index: append_run_event(run["run_id"], "concurrent", {"index": index}), range(12)))
        events = list_research_run_events(run["run_id"], user_id)
        sequences = [event["sequence_no"] for event in events]
        self.assertEqual(sequences, list(range(1, 14)))
        self.assertEqual(
            [event["sequence_no"] for event in list_research_run_events_after(run["run_id"], user_id, after_sequence=10)],
            [11, 12, 13],
        )

    def test_worker_does_not_bypass_plan_approval_and_lease_is_atomic(self) -> None:
        user_id = "worker-user"
        project = create_research_project(user_id, "Worker", "Find durable workflow papers", {})
        _, plan = build_project_plan(project["research_question"])
        waiting = create_research_run(
            project["project_id"], user_id, project["research_question"], plan, status="awaiting_plan_approval"
        )
        queued = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        runnable_ids = {row["run_id"] for row in list_runnable_research_runs()}
        self.assertNotIn(waiting["run_id"], runnable_ids)
        self.assertIn(queued["run_id"], runnable_ids)
        with ThreadPoolExecutor(max_workers=2) as executor:
            claims = list(
                executor.map(
                    lambda worker: claim_research_run(queued["run_id"], user_id, worker),
                    ["worker-a", "worker-b"],
                )
            )
        self.assertEqual(sum(claims), 1)

    def test_reviewed_plan_controls_discovery_contract(self) -> None:
        user_id = "user-5"
        project = create_research_project(user_id, "Plan", "Find retrieval papers", {"max_papers": 20})
        run = create_research_run(
            project["project_id"],
            user_id,
            project["research_question"],
            [{"tool": "arxiv_research_tool", "args": {"topic": "retrieval"}}],
            status="awaiting_plan_approval",
        )
        approved_plan = [{"tool": "arxiv_research_tool", "args": {"topic": "graph neural retrieval", "count": 3}}]
        approved = update_research_run_plan(run["run_id"], user_id, approved_plan, approve=True)
        self.assertEqual(approved["status"], "queued")
        execute_research_run(run["run_id"], user_id, discovery_service=DiscoveryService([FixtureConnector()]))
        steps = list_research_run_steps(run["run_id"], user_id)
        discovery_query = steps[0]["output_payload"]["discovery_query"]
        self.assertEqual(discovery_query["topic"], "graph neural retrieval")
        self.assertEqual(discovery_query["max_results"], 3)

    def test_required_full_text_is_persisted_with_page_locator(self) -> None:
        user_id = "user-6"
        project = create_research_project(
            user_id,
            "Full text",
            "Find full text retrieval evidence",
            {"require_full_text": True},
        )
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        execute_research_run(
            run["run_id"],
            user_id,
            discovery_service=DiscoveryService([FullTextConnector()]),
            ingestion_service=FixtureIngestionService(),
        )
        documents = list_project_documents(project["project_id"], user_id)
        evidence = list_project_evidence(project["project_id"], user_id)
        full_text = [item for item in evidence if item["is_full_text"]]
        self.assertEqual(documents[0]["page_count"], 1)
        self.assertEqual(full_text[0]["page_number"], 1)
        self.assertEqual(full_text[0]["document_id"], documents[0]["document_id"])
        self.assertEqual(get_research_run_for_user(run["run_id"], user_id)["metrics"]["full_text_evidence_count"], 1)

        original_report = list_project_reports(project["project_id"], user_id)[0]
        refreshed = recompose_completed_review(run["run_id"], user_id)
        self.assertEqual(refreshed["report"]["report_id"], original_report["report_id"])
        self.assertIn("## References", refreshed["report"]["content"])
        self.assertEqual(
            refreshed["composition"]["metrics"]["citation_integrity_rate"],
            1.0,
        )

    def test_full_text_budget_backfills_after_failed_acquisition(self) -> None:
        def record(
            paper_id: str,
            *,
            pdf_url: str | None,
            is_open_access: bool | None,
        ) -> PaperRecord:
            return PaperRecord(
                provider="neutral_fixture",
                provider_id=paper_id,
                paper_id=paper_id,
                canonical_key=f"fixture:{paper_id}",
                title=f"Neutral Study {paper_id}",
                merged_providers=["neutral_fixture"],
                pdf_url=pdf_url,
                is_open_access=is_open_access,
            )

        papers = [
            record("no-pdf", pdf_url=None, is_open_access=True),
            record("not-open", pdf_url="https://example.test/not-open.pdf", is_open_access=False),
            record("download-fails", pdf_url="https://example.test/fails.pdf", is_open_access=True),
            record("available-success", pdf_url="https://example.test/success.pdf", is_open_access=True),
            record("available-budgeted", pdf_url="https://example.test/second.pdf", is_open_access=True),
        ]

        class SequencedIngestionService:
            def __init__(self) -> None:
                self.paper_ids: list[str] = []

            def ingest(self, selected):
                paper = selected[0]
                self.paper_ids.append(paper.paper_id)
                if paper.paper_id == "download-fails":
                    return IngestionOutcome(
                        documents=[],
                        evidence=[],
                        skipped={},
                        errors={paper.paper_id: "fixture_download_failed"},
                    )
                return IngestionOutcome(
                    documents=[
                        SourceDocument(
                            document_id=f"doc-{paper.paper_id}",
                            paper_id=paper.paper_id,
                            kind="pdf",
                            source_url=paper.pdf_url,
                            access_status="open_access",
                        )
                    ],
                    evidence=[],
                    skipped={},
                    errors={},
                )

        recorder = SequencedIngestionService()
        with patch("deepresearch.research_run_service.upsert_source_documents_and_evidence") as persist:
            outcome = _ingest_full_text(
                "project-fixture",
                "run-fixture",
                papers,
                recorder,
                max_documents=1,
            )

        self.assertEqual(recorder.paper_ids, ["download-fails", "available-success"])
        self.assertEqual(outcome["skipped"]["no-pdf"], "no_pdf_url")
        self.assertEqual(outcome["skipped"]["not-open"], "open_access_not_verified")
        self.assertEqual(outcome["skipped"]["available-budgeted"], "document_budget_exceeded")
        self.assertIn("download-fails", outcome["errors"])
        self.assertEqual(outcome["document_count"], 1)
        self.assertEqual(outcome["budget_skipped_papers"], 1)
        persist.assert_called_once()

    def test_enabled_citation_expansion_runs_as_a_bounded_checkpoint(self) -> None:
        user_id = "citation-user"
        project = create_research_project(
            user_id,
            "Citation expansion",
            "Find clinical retrieval evidence",
            {"citation_expansion_depth": 1, "budget": {"max_citation_candidates": 5}},
        )
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        execute_research_run(run["run_id"], user_id, discovery_service=DiscoveryService([CitationExpansionConnector()]))
        completed = get_research_run_for_user(run["run_id"], user_id)
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["metrics"]["citation_expansion"]["papers"], 1)
        self.assertIn("expand_citations", [step["step_id"] for step in list_research_run_steps(run["run_id"], user_id)])

    def test_citation_expansion_reuses_reranker_and_preserves_verified_semantic_paper(self) -> None:
        user_id = "semantic-citation-user"
        project = create_research_project(
            user_id,
            "Semantic citation expansion",
            "Distributed sensor calibration",
            {
                "max_papers": 5,
                "citation_expansion_depth": 1,
                "budget": {"max_citation_candidates": 5},
            },
        )
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        reranker = VerifyingFixtureReranker()

        execute_research_run(
            run["run_id"],
            user_id,
            discovery_service=DiscoveryService(
                [SemanticCitationConnector()],
                max_query_variants=1,
                reranker=reranker,
            ),
        )

        completed = get_research_run_for_user(run["run_id"], user_id)
        titles = {paper["title"] for paper in list_project_papers(project["project_id"], user_id)}
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(reranker.calls, 2)
        self.assertIn("Ultrasonic Subsurface Inspection of Composite Laminates", titles)
        self.assertIn("Distributed Calibration Evidence from Reference Networks", titles)

    def test_document_budget_is_enforced_before_ingestion_side_effects(self) -> None:
        user_id = "budget-user"
        project = create_research_project(
            user_id,
            "Document budget",
            "Find full text retrieval evidence",
            {"require_full_text": True, "budget": {"max_documents": 0}},
        )
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        recorder = RecordingIngestionService()
        execute_research_run(
            run["run_id"],
            user_id,
            discovery_service=DiscoveryService([FullTextConnector()]),
            ingestion_service=recorder,
        )
        completed = get_research_run_for_user(run["run_id"], user_id)
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(recorder.calls, 0)
        self.assertEqual(recorder.paper_count, -1)
        self.assertEqual(completed["metrics"]["budget_skipped_papers"], 1)

    def test_wall_time_budget_fails_closed_and_is_visible_in_metrics(self) -> None:
        user_id = "wall-budget-user"
        project = create_research_project(
            user_id,
            "Wall budget",
            "Find retrieval evidence",
            {"budget": {"max_wall_seconds": 30}},
        )
        _, plan = build_project_plan(project["research_question"])
        run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        with patch("deepresearch.research_run_service.perf_counter", side_effect=[0.0, 0.0, 31.0, 31.0]):
            execute_research_run(run["run_id"], user_id, discovery_service=DiscoveryService([FixtureConnector()]))
        failed = get_research_run_for_user(run["run_id"], user_id)
        self.assertEqual(failed["status"], "failed")
        self.assertTrue(failed["metrics"]["budget_exhausted"])
        self.assertIn("max_wall_seconds", failed["error_message"])

    def test_reports_are_versioned_across_runs_and_idempotent_within_a_run(self) -> None:
        user_id = "report-version-user"
        project = create_research_project(user_id, "Versions", "Find versioned evidence", {})
        _, plan = build_project_plan(project["research_question"])
        first_run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        second_run = create_research_run(project["project_id"], user_id, project["research_question"], plan)
        first = upsert_research_report(project["project_id"], first_run["run_id"], "verified_review", "v1", {})
        repeated = upsert_research_report(project["project_id"], first_run["run_id"], "verified_review", "v1 updated", {})
        second = upsert_research_report(project["project_id"], second_run["run_id"], "verified_review", "v2", {})
        self.assertEqual((first["version_no"], repeated["version_no"], second["version_no"]), (1, 1, 2))
        self.assertEqual(first["report_id"], repeated["report_id"])
        self.assertEqual([item["version_no"] for item in list_project_reports(project["project_id"], user_id)], [2, 1])


if __name__ == "__main__":
    unittest.main()
