from __future__ import annotations

import unittest

from deepresearch.api import _format_stream_error
from deepresearch.error_policy import public_error, redact_diagnostic
from deepresearch.research_run_service import ResearchBudgetExceeded


class AuthenticationError(RuntimeError):
    pass


class ErrorPolicyTests(unittest.TestCase):
    def test_authentication_errors_never_disclose_provider_messages(self) -> None:
        error = public_error(
            AuthenticationError("api_key=top-secret https://user:password@example.test/v1"),
            operation="query planning",
        )
        self.assertEqual(error.category, "upstream_authentication_failed")
        self.assertFalse(error.retryable)
        self.assertNotIn("top-secret", error.detail)
        self.assertNotIn("password", error.detail)
        self.assertNotIn("example.test", error.detail)

    def test_transient_failures_use_category_level_retry_guidance(self) -> None:
        timeout = public_error(TimeoutError("token=secret"), operation="discovery")
        connection = public_error(ConnectionError("postgresql://user:secret@db"), operation="storage")
        self.assertEqual(timeout.category, "upstream_timeout")
        self.assertTrue(timeout.retryable)
        self.assertEqual(connection.category, "upstream_unavailable")
        self.assertTrue(connection.retryable)
        self.assertNotIn("secret", timeout.detail + connection.detail)

    def test_budget_errors_keep_only_the_actionable_bounded_message(self) -> None:
        error = public_error(
            ResearchBudgetExceeded("max_wall_seconds exceeded before discovery: elapsed=31 limit=30"),
            operation="research run",
        )
        self.assertEqual(error.category, "budget_exhausted")
        self.assertIn("max_wall_seconds", error.detail)
        self.assertFalse(error.retryable)

    def test_streaming_boundary_uses_the_same_policy(self) -> None:
        payload = _format_stream_error(AuthenticationError("Bearer private-token"), "generation")
        self.assertEqual(payload["error_type"], "upstream_authentication_failed")
        self.assertNotIn("private-token", str(payload))

    def test_diagnostic_redaction_covers_headers_dsns_json_and_provider_keys(self) -> None:
        diagnostic = redact_diagnostic(
            'Bearer abc.def-123 https://alice:p%40ss@example.test '
            'api_key=secret-1 password:secret-2 "access_token":"secret-3" sk-abcdefghijklmnop'
        )
        for secret in ("abc.def-123", "alice", "p%40ss", "secret-1", "secret-2", "secret-3", "sk-abcdefghijklmnop"):
            self.assertNotIn(secret, diagnostic)
        self.assertIn("[REDACTED]", diagnostic)


if __name__ == "__main__":
    unittest.main()
