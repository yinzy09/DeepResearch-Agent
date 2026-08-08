from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from deepresearch.api import app
from deepresearch.research_projects import replace_run_papers_and_evidence, upsert_research_report
from deepresearch.storage import reset_storage_runtime


class V2ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_backend = os.environ.get("STORAGE_BACKEND")
        self.previous_path = os.environ.get("SQLITE_STORAGE_DB_PATH")
        os.environ["STORAGE_BACKEND"] = "sqlite"
        os.environ["SQLITE_STORAGE_DB_PATH"] = os.path.join(self.temp_dir.name, "api.db")
        reset_storage_runtime()
        self.client = TestClient(app)
        response = self.client.post("/auth/register", json={"username": "api-user", "password": "strong-pass-123"})
        self.assertEqual(response.status_code, 200, response.text)
        self.client.headers["Authorization"] = f"Bearer {response.json()['session_token']}"

    def tearDown(self) -> None:
        self.client.close()
        reset_storage_runtime()
        if self.previous_backend is None:
            os.environ.pop("STORAGE_BACKEND", None)
        else:
            os.environ["STORAGE_BACKEND"] = self.previous_backend
        if self.previous_path is None:
            os.environ.pop("SQLITE_STORAGE_DB_PATH", None)
        else:
            os.environ["SQLITE_STORAGE_DB_PATH"] = self.previous_path
        self.temp_dir.cleanup()

    def test_workbench_and_plan_approval_flow(self) -> None:
        chat = self.client.get("/chat")
        self.assertEqual(chat.status_code, 200)
        self.assertIn("charset=utf-8", chat.headers["content-type"].lower())
        self.assertIn("DeepResearch Chat", chat.text)
        self.assertIn("一个 Thread，一个独立个例", chat.text)
        self.assertIn("/v2/agent/stream", chat.text)
        self.assertNotIn('href="/research"', chat.text)

        workbench = self.client.get("/research")
        self.assertEqual(workbench.status_code, 200)
        self.assertIn("charset=utf-8", workbench.headers["content-type"].lower())
        self.assertIn("DeepResearch Workbench", workbench.text)
        self.assertIn('id="reportBody"', workbench.text)
        self.assertIn("renderReportContent(report)", workbench.text)

        invalid_scope = self.client.post(
            "/v2/projects",
            json={
                "title": "Invalid budget",
                "research_question": "Find papers",
                "scope": {"budget": {"max_documents": -1}},
            },
        )
        self.assertEqual(invalid_scope.status_code, 422)

        project_response = self.client.post(
            "/v2/projects",
            json={
                "title": "API project",
                "research_question": "Find evidence grounded retrieval papers",
                "scope": {"year_from": 2020, "max_papers": 12},
            },
        )
        self.assertEqual(project_response.status_code, 201, project_response.text)
        project = project_response.json()
        run_response = self.client.post(f"/v2/projects/{project['project_id']}/research-runs", json={})
        self.assertEqual(run_response.status_code, 202, run_response.text)
        run = run_response.json()
        self.assertEqual(run["status"], "awaiting_plan_approval")
        self.assertEqual(run["execution"], "awaiting_plan_approval")

        with patch("deepresearch.api._submit_research_run", return_value="test_worker"):
            approval = self.client.patch(
                f"/v2/research-runs/{run['run_id']}/plan",
                json={"research_plan": run["research_plan"], "approve": True},
            )
        self.assertEqual(approval.status_code, 200, approval.text)
        self.assertEqual(approval.json()["status"], "queued")
        self.assertEqual(approval.json()["execution"], "test_worker")

        runs = self.client.get(f"/v2/projects/{project['project_id']}/research-runs")
        self.assertEqual(runs.status_code, 200)
        self.assertEqual(runs.json()[0]["run_id"], run["run_id"])
        cancelled = self.client.post(f"/v2/research-runs/{run['run_id']}/cancel")
        self.assertEqual(cancelled.status_code, 202, cancelled.text)

        report = upsert_research_report(
            project["project_id"],
            run["run_id"],
            "verified_review",
            "# Verified review\n\nGrounded finding.[^1]",
            {"verification": {"claims_supported": 1}},
        )
        exported = self.client.get(
            f"/v2/projects/{project['project_id']}/reports/{report['report_id']}/export?format=docx"
        )
        self.assertEqual(exported.status_code, 200, exported.text[:200])
        self.assertTrue(exported.content.startswith(b"PK"))
        self.assertIn("attachment", exported.headers["Content-Disposition"])

    def test_capabilities_and_request_correlation_are_safe(self) -> None:
        response = self.client.get("/v2/system/capabilities", headers={"X-Request-ID": "api-test-42"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-Request-ID"], "api-test-42")
        payload = response.json()
        self.assertIn(payload["quality_mode"], {"full", "degraded"})
        self.assertNotIn("api_key", response.text.casefold())
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        metrics = self.client.get("/metrics")
        self.assertEqual(metrics.status_code, 200)
        self.assertIn("deepresearch_http_requests_total", metrics.text)
        self.assertNotIn("api-user", metrics.text)

    def test_run_scoped_paper_contract_exposes_stable_identity_rank_and_provenance(self) -> None:
        project = self.client.post(
            "/v2/projects",
            json={
                "title": "Graph handoff",
                "research_question": "Find graph retrieval papers",
            },
        ).json()
        run = self.client.post(
            f"/v2/projects/{project['project_id']}/research-runs",
            json={},
        ).json()
        replace_run_papers_and_evidence(
            project["project_id"],
            run["run_id"],
            [
                {
                    "paper_id": "run-local-paper-1",
                    "canonical_key": "doi:10.1000/example",
                    "title": "Evidence-aware graph retrieval",
                    "year": 2025,
                    "authors": [{"name": "Researcher One", "orcid": None, "affiliations": []}],
                    "abstract": "A traceable abstract.",
                    "source_name": "openalex,crossref",
                    "source_url": "https://doi.org/10.1000/example",
                    "pdf_url": None,
                    "relevance_score": 0.91,
                    "inclusion_status": "candidate",
                    "metadata": {
                        "identifiers": {"doi": "10.1000/example", "openalex": "W1"},
                        "merged_providers": ["openalex", "crossref"],
                        "source_rank": 2,
                        "retrieval_score": 0.87,
                        "source_query": "evidence graph retrieval",
                        "source_queries": ["evidence graph retrieval"],
                        "retrieval_routes": ["lexical", "semantic"],
                        "rank_observations": [{"provider": "openalex", "rank": 2}],
                        "inclusion_reason": "lexical_semantic_rrf_fusion",
                    },
                }
            ],
            [],
        )

        response = self.client.get(f"/v2/research-runs/{run['run_id']}/papers")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()), 1)
        paper = response.json()[0]
        self.assertEqual(paper["final_rank"], 1)
        self.assertEqual(paper["paper_id_scope"], "research_run")
        self.assertEqual(paper["canonical_key"], "doi:10.1000/example")
        self.assertEqual(paper["identifiers"]["doi"], "10.1000/example")
        self.assertEqual(paper["source_providers"], ["openalex", "crossref"])
        self.assertEqual(paper["provenance"]["source_rank"], 2)
        self.assertEqual(paper["provenance"]["retrieval_routes"], ["lexical", "semantic"])

        schema = self.client.get("/openapi.json").json()["paths"][
            "/v2/research-runs/{run_id}/papers"
        ]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        self.assertTrue(schema)

    def test_single_agent_entrypoint_hides_project_and_auto_submits_research(self) -> None:
        terminal_stream = iter(
            [
                'event: final\ndata: {"thread_id":"test","answer":"queued","metrics":{},"status":"success"}\n\n'
            ]
        )
        with (
            patch("deepresearch.api._submit_research_run", return_value="test_worker") as submit,
            patch("deepresearch.api._stream_deep_research_updates", return_value=terminal_stream),
        ):
            response = self.client.post(
                "/v2/agent/stream",
                json={
                    "query": "请对证据约束的信息检索方法做一份文献综述",
                    "client_turn_id": "api-client-turn-0001",
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("event: final", response.text)
        self.assertTrue(response.headers.get("X-Thread-ID"))
        submit.assert_called_once()
        self.assertEqual(self.client.get("/v2/projects").json(), [])


if __name__ == "__main__":
    unittest.main()
