from __future__ import annotations

import os
import unittest

import requests


class TestIsolationTests(unittest.TestCase):
    def test_default_suite_has_no_real_credentials_or_external_http(self) -> None:
        self.assertNotIn("OPENAI_API_KEY", os.environ)
        self.assertNotIn("USTC_LLM_API_KEY", os.environ)
        self.assertNotIn("OPENALEX_API_KEY", os.environ)
        with self.assertRaisesRegex(RuntimeError, "external HTTP blocked during hermetic test"):
            requests.get("https://example.com/should-not-run")


if __name__ == "__main__":
    unittest.main()
