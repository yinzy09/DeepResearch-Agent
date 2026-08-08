from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from deepresearch.api import _prepare_deep_research_turn
from deepresearch.chat_research import materialize_chat_research_turn
from deepresearch.research_projects import (
    list_pending_chat_research_deliveries,
    list_research_projects_for_user,
    update_research_run,
    upsert_research_report,
)
from deepresearch.storage import (
    create_chat_thread,
    create_user,
    list_chat_messages_for_user,
    reset_storage_runtime,
)


class ChatResearchOrchestrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_backend = os.environ.get("STORAGE_BACKEND")
        self.previous_path = os.environ.get("SQLITE_STORAGE_DB_PATH")
        os.environ["STORAGE_BACKEND"] = "sqlite"
        os.environ["SQLITE_STORAGE_DB_PATH"] = os.path.join(self.temp_dir.name, "chat-agent.db")
        reset_storage_runtime()
        self.user = create_user("chat-agent-user", "test-password-hash")
        self.thread = create_chat_thread(self.user["user_id"], "Research conversation")

    def tearDown(self) -> None:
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

    def test_hidden_run_is_idempotent_and_delivers_one_assistant_message(self) -> None:
        query = "Produce a literature review of evidence-grounded retrieval methods"
        first_turn, first_run, created = _prepare_deep_research_turn(
            user_id=self.user["user_id"],
            thread=self.thread,
            query=query,
            client_turn_id="client-turn-0001",
        )
        repeated_turn, repeated_run, repeated_created = _prepare_deep_research_turn(
            user_id=self.user["user_id"],
            thread=self.thread,
            query=query,
            client_turn_id="client-turn-0001",
        )

        self.assertTrue(created)
        self.assertFalse(repeated_created)
        self.assertEqual(first_turn["run_id"], repeated_turn["run_id"])
        self.assertEqual(first_run["run_id"], repeated_run["run_id"])
        self.assertEqual(len(list_chat_messages_for_user(self.user["user_id"], self.thread["thread_id"])), 1)
        self.assertEqual(list_research_projects_for_user(self.user["user_id"]), [])

        report = upsert_research_report(
            first_run["project_id"],
            first_run["run_id"],
            "verified_review",
            "# Verified review\n\nEvidence-grounded result.",
            {"verification": {"claims_supported": 1}},
            status="verified",
        )
        update_research_run(
            first_run["run_id"],
            status="completed",
            normalized_request={"intent": "search_papers", "topic": "retrieval methods"},
            metrics={"report_id": report["report_id"], "paper_count": 4, "evidence_count": 4},
            completed=True,
        )
        self.assertEqual(
            [item["run_id"] for item in list_pending_chat_research_deliveries()],
            [first_run["run_id"]],
        )

        with patch("deepresearch.chat_research.store_turn_memory") as store_memory:
            first_delivery = materialize_chat_research_turn(first_run["run_id"], self.user["user_id"])
            repeated_delivery = materialize_chat_research_turn(first_run["run_id"], self.user["user_id"])

        self.assertEqual(first_delivery["answer"], repeated_delivery["answer"])
        messages = list_chat_messages_for_user(self.user["user_id"], self.thread["thread_id"])
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(messages[-1]["status"], "success")
        self.assertEqual(messages[-1]["metrics"]["research_run_id"], first_run["run_id"])
        store_memory.assert_called_once()
        self.assertEqual(list_pending_chat_research_deliveries(), [])

        upsert_research_report(
            first_run["project_id"],
            first_run["run_id"],
            "verified_review",
            "# Verified review\n\nRecomposed evidence-grounded result.",
            {"verification": {"claims_supported": 1}},
            status="verified",
        )
        with patch("deepresearch.chat_research.store_turn_memory") as repeated_memory:
            materialize_chat_research_turn(first_run["run_id"], self.user["user_id"])
        refreshed = list_chat_messages_for_user(self.user["user_id"], self.thread["thread_id"])
        self.assertEqual([message["role"] for message in refreshed], ["user", "assistant"])
        self.assertIn("Recomposed evidence-grounded result", refreshed[-1]["content"])
        repeated_memory.assert_not_called()

    def test_each_chat_run_snapshots_its_own_scope(self) -> None:
        _, first_run, _ = _prepare_deep_research_turn(
            user_id=self.user["user_id"],
            thread=self.thread,
            query="Review the literature on grounded retrieval",
            client_turn_id="client-turn-scope-1",
        )
        _, second_run, _ = _prepare_deep_research_turn(
            user_id=self.user["user_id"],
            thread=self.thread,
            query="Review 60 papers about grounded retrieval",
            client_turn_id="client-turn-scope-2",
        )

        self.assertEqual(first_run["project_id"], second_run["project_id"])
        self.assertEqual(first_run["scope"]["max_papers"], 20)
        self.assertEqual(second_run["scope"]["max_papers"], 60)
        self.assertTrue(first_run["scope"]["require_full_text"])
        self.assertEqual(first_run["scope"]["budget"]["max_documents"], 8)
        self.assertEqual(first_run["scope"]["budget"]["max_llm_calls"], 5)

    def test_limited_report_is_delivered_as_partial_not_success(self) -> None:
        _, run, _ = _prepare_deep_research_turn(
            user_id=self.user["user_id"],
            thread=self.thread,
            query="Review recent evidence about a neutral retrieval method",
            client_turn_id="client-turn-limited-1",
        )
        report = upsert_research_report(
            run["project_id"],
            run["run_id"],
            "verified_review",
            "# Rapid evidence review\n\nAbstract-only evidence.",
            {"composition": {"quality_status": "limited"}},
            status="limited",
        )
        update_research_run(
            run["run_id"],
            status="completed",
            metrics={"report_id": report["report_id"]},
            completed=True,
        )

        delivery = materialize_chat_research_turn(run["run_id"], self.user["user_id"])

        self.assertEqual(delivery["status"], "partial")


if __name__ == "__main__":
    unittest.main()
