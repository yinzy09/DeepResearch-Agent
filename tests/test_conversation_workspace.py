from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from deepresearch.api import app
from deepresearch.storage import reset_storage_runtime


class _StreamingAgent:
    def stream(self, *_args, **_kwargs):
        yield {"synthesizer": {"messages": [AIMessage(content="grounded answer")]}}
        yield {
            "memory_writer": {
                "memory_write_status": "stored",
                "written_memory": {
                    "memory_scope": "thread",
                    "memory_kind": "episodic",
                },
                "metrics": {"05_Memory_Write": 0.01},
            }
        }


class _RecoveringStreamingAgent:
    def __init__(self) -> None:
        self.invoke_calls = 0

    def stream(self, *_args, **_kwargs):
        yield {"memory_router": {"memory_candidates": [], "recalled_memories": []}}
        raise TimeoutError("transient provider timeout")

    def invoke(self, *_args, **_kwargs):
        self.invoke_calls += 1
        return {
            "messages": [AIMessage(content="recovered grounded answer")],
            "metrics": {"recovered": True},
        }


class _UnrecoverableStreamingAgent:
    def stream(self, *_args, **_kwargs):
        yield {"memory_router": {"memory_candidates": [], "recalled_memories": []}}
        raise RuntimeError("stream failed")

    def invoke(self, *_args, **_kwargs):
        raise RuntimeError("recovery failed")


class ConversationWorkspaceApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous = {
            name: os.environ.get(name)
            for name in (
                "STORAGE_BACKEND",
                "SQLITE_STORAGE_DB_PATH",
                "ALLOW_PUBLIC_REGISTRATION",
            )
        }
        os.environ["STORAGE_BACKEND"] = "sqlite"
        os.environ["SQLITE_STORAGE_DB_PATH"] = os.path.join(self.temp_dir.name, "chat.db")
        os.environ["ALLOW_PUBLIC_REGISTRATION"] = "true"
        reset_storage_runtime()
        self.client = TestClient(app)
        registered = self.client.post(
            "/auth/register",
            json={"username": "memory-user", "password": "strong-pass-123"},
        )
        self.assertEqual(registered.status_code, 200, registered.text)
        self.client.headers["Authorization"] = f"Bearer {registered.json()['session_token']}"

    def tearDown(self) -> None:
        self.client.close()
        reset_storage_runtime()
        for name, value in self.previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.temp_dir.cleanup()

    def _thread(self, title: str) -> dict:
        response = self.client.post("/v1/threads", json={"title": title})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    @patch("deepresearch.conversation_memory._embed_text", return_value=[])
    def test_profile_and_scoped_memory_management(self, _embedding) -> None:
        thread_a = self._thread("Case A")
        thread_b = self._thread("Case B")

        profile = self.client.patch(
            "/v1/profile",
            json={
                "preferred_language": "zh-CN",
                "response_style": "结论优先，简洁",
                "research_interests": ["AI Agent", "信息检索"],
                "stable_facts": ["用户正在构建研究型 Agent"],
                "cross_thread_enabled": True,
            },
        )
        self.assertEqual(profile.status_code, 200, profile.text)
        self.assertEqual(profile.json()["preferred_language"], "zh-CN")

        thread_memory = self.client.post(
            "/v1/memories",
            json={
                "summary": "Case A only",
                "thread_id": thread_a["thread_id"],
                "memory_kind": "task_state",
                "memory_scope": "thread",
                "is_pinned": False,
            },
        )
        self.assertEqual(thread_memory.status_code, 201, thread_memory.text)

        global_memory = self.client.post(
            "/v1/memories",
            json={
                "summary": "Prefer concise Chinese responses",
                "thread_id": thread_a["thread_id"],
                "memory_kind": "preference",
                "memory_scope": "global",
                "is_pinned": True,
            },
        )
        self.assertEqual(global_memory.status_code, 201, global_memory.text)

        context_b = self.client.get(f"/v1/threads/{thread_b['thread_id']}/context")
        self.assertEqual(context_b.status_code, 200, context_b.text)
        self.assertEqual(context_b.json()["thread_memories"], [])
        self.assertEqual(
            [item["summary"] for item in context_b.json()["global_memories"]],
            ["Prefer concise Chinese responses"],
        )

        promoted = self.client.patch(
            f"/v1/memories/{thread_memory.json()['memory_id']}",
            json={"memory_scope": "global", "is_pinned": True},
        )
        self.assertEqual(promoted.status_code, 200, promoted.text)
        self.assertEqual(promoted.json()["memory_scope"], "global")

        deleted = self.client.delete(f"/v1/memories/{global_memory.json()['memory_id']}")
        self.assertEqual(deleted.status_code, 200, deleted.text)
        remaining = self.client.get("/v1/memories?scope=global")
        self.assertEqual(remaining.status_code, 200, remaining.text)
        self.assertEqual([item["summary"] for item in remaining.json()], ["Case A only"])

    @patch("deepresearch.conversation_memory._embed_text", return_value=[])
    def test_memory_and_threads_are_isolated_between_users(self, _embedding) -> None:
        thread = self._thread("Private case")
        memory = self.client.post(
            "/v1/memories",
            json={"summary": "private preference", "memory_scope": "global"},
        ).json()

        other = TestClient(app)
        try:
            registered = other.post(
                "/auth/register",
                json={"username": "other-user", "password": "strong-pass-456"},
            )
            self.assertEqual(registered.status_code, 200, registered.text)
            other.headers["Authorization"] = f"Bearer {registered.json()['session_token']}"
            self.assertEqual(other.get(f"/v1/threads/{thread['thread_id']}/context").status_code, 404)
            self.assertEqual(other.patch(f"/v1/memories/{memory['memory_id']}", json={"is_pinned": False}).status_code, 404)
            self.assertEqual(other.get("/v1/memories").json(), [])
        finally:
            other.close()

    @patch("deepresearch.conversation_memory._embed_text", return_value=[])
    def test_deleting_thread_forgets_thread_memory_but_keeps_saved_memory(self, _embedding) -> None:
        thread = self._thread("Disposable case")
        thread_memory = self.client.post(
            "/v1/memories",
            json={
                "summary": "temporary case state",
                "thread_id": thread["thread_id"],
                "memory_scope": "thread",
                "memory_kind": "task_state",
            },
        )
        saved_memory = self.client.post(
            "/v1/memories",
            json={
                "summary": "saved preference",
                "thread_id": thread["thread_id"],
                "memory_scope": "global",
                "memory_kind": "preference",
            },
        )
        self.assertEqual(thread_memory.status_code, 201, thread_memory.text)
        self.assertEqual(saved_memory.status_code, 201, saved_memory.text)

        deleted = self.client.delete(f"/v1/threads/{thread['thread_id']}")
        self.assertEqual(deleted.status_code, 200, deleted.text)
        remaining = self.client.get("/v1/memories")
        self.assertEqual(remaining.status_code, 200, remaining.text)
        self.assertEqual([item["summary"] for item in remaining.json()], ["saved preference"])

    @patch("deepresearch.api.get_agent_executor", return_value=_StreamingAgent())
    @patch(
        "deepresearch.api._preflight_request",
        return_value=({"intent": "search_papers", "topic": "agent memory", "risk_flags": []}, 0.01),
    )
    def test_stream_consumes_memory_writer_before_final(self, _preflight, _executor) -> None:
        thread = self._thread("Streaming")
        response = self.client.post(
            "/v1/chat/stream",
            json={"query": "find agent memory papers", "thread_id": thread["thread_id"]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["x-thread-id"], thread["thread_id"])
        body = response.text
        answer_index = body.index("event: answer")
        writer_index = body.index('"node": "memory_writer"')
        final_index = body.index("event: final")
        self.assertLess(answer_index, writer_index)
        self.assertLess(writer_index, final_index)
        self.assertIn('"memory_write_status": "stored"', body)

    @patch(
        "deepresearch.api._preflight_request",
        return_value=({"intent": "search_papers", "topic": "generic topic", "risk_flags": []}, 0.01),
    )
    def test_stream_resumes_after_a_transient_failure(self, _preflight) -> None:
        agent = _RecoveringStreamingAgent()
        thread = self._thread("Recovery")
        with patch("deepresearch.api.get_agent_executor", return_value=agent):
            response = self.client.post(
                "/v1/chat/stream",
                headers={"X-Request-ID": "stream-recovery-42"},
                json={"query": "find papers about a generic topic", "thread_id": thread["thread_id"]},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("连接波动已自动恢复", response.text)
        self.assertIn("recovered grounded answer", response.text)
        self.assertIn("event: final", response.text)
        self.assertEqual(agent.invoke_calls, 1)

    @patch(
        "deepresearch.api._preflight_request",
        return_value=({"intent": "search_papers", "topic": "generic topic", "risk_flags": []}, 0.01),
    )
    def test_unrecoverable_stream_persists_error_and_support_id(self, _preflight) -> None:
        thread = self._thread("Failed recovery")
        with patch("deepresearch.api.get_agent_executor", return_value=_UnrecoverableStreamingAgent()):
            response = self.client.post(
                "/v1/chat/stream",
                headers={"X-Request-ID": "stream-failed-43"},
                json={"query": "find papers about a generic topic", "thread_id": thread["thread_id"]},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("event: error", response.text)
        self.assertIn('"support_id": "stream-failed-43"', response.text)
        messages = self.client.get(f"/v1/threads/{thread['thread_id']}/messages").json()
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(messages[-1]["status"], "error")


if __name__ == "__main__":
    unittest.main()
