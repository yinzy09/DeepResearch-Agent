from __future__ import annotations

import unittest
from unittest.mock import patch

from deepresearch.model_runtime import (
    chat_model_transport_public_configuration,
    chat_model_transport_kwargs,
    model_error_disables_component,
    model_error_retryable,
    model_http_status,
    model_max_retries,
    model_request_timeout_seconds,
    safe_model_error_label,
    safe_model_error_observation,
    structured_output_method,
)


class FakeProviderError(RuntimeError):
    def __init__(self, status_code: int, sensitive_message: str = "secret prompt and api-key") -> None:
        super().__init__(sensitive_message)
        self.status_code = status_code


class ModelRuntimeTests(unittest.TestCase):
    def test_ustc_transport_disables_client_and_gateway_retries(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "MODEL_PROVIDER": "ustc",
                "USTC_STRUCTURED_OUTPUT_METHOD": "json_mode",
                "USTC_MODEL_REQUEST_TIMEOUT_SECONDS": "75",
                "USTC_MODEL_MAX_RETRIES": "0",
                "USTC_GATEWAY_NUM_RETRIES": "0",
                "USTC_GATEWAY_CACHING": "false",
            },
            clear=False,
        ):
            self.assertEqual(structured_output_method(), "json_mode")
            self.assertEqual(model_request_timeout_seconds(), 75.0)
            self.assertEqual(model_max_retries(), 0)
            self.assertEqual(
                chat_model_transport_kwargs(),
                {
                    "timeout": 75.0,
                    "max_retries": 0,
                    "extra_body": {"num_retries": 0, "caching": False},
                },
            )

    def test_provider_compatible_structured_output_method_is_configurable(self) -> None:
        with patch.dict("os.environ", {"STRUCTURED_OUTPUT_METHOD": "json_mode"}, clear=False):
            self.assertEqual(structured_output_method(), "json_mode")

    def test_ustc_default_allows_one_client_retry_without_gateway_retry(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "MODEL_PROVIDER": "ustc",
                "USTC_MODEL_REQUEST_TIMEOUT_SECONDS": "90",
                "USTC_GATEWAY_NUM_RETRIES": "0",
                "USTC_GATEWAY_CACHING": "false",
            },
            clear=True,
        ):
            self.assertEqual(model_max_retries(), 1)
            self.assertEqual(
                chat_model_transport_public_configuration(),
                {
                    "provider": "ustc",
                    "request_timeout_seconds": 90.0,
                    "client_max_retries": 1,
                    "gateway_num_retries": 0,
                    "gateway_caching": False,
                },
            )

    def test_invalid_structured_output_method_falls_back_safely(self) -> None:
        with patch.dict("os.environ", {"STRUCTURED_OUTPUT_METHOD": "unknown"}, clear=False):
            self.assertEqual(structured_output_method(), "function_calling")

    def test_transport_limits_are_bounded(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "MODEL_REQUEST_TIMEOUT_SECONDS": "999",
                "MODEL_MAX_RETRIES": "99",
                "MODEL_ENABLE_THINKING": "false",
            },
            clear=False,
        ):
            self.assertEqual(model_request_timeout_seconds(), 300.0)
            self.assertEqual(model_max_retries(), 5)
            self.assertEqual(
                chat_model_transport_kwargs(),
                {
                    "timeout": 300.0,
                    "max_retries": 5,
                    "extra_body": {"enable_thinking": False},
                },
            )

    def test_safe_error_observation_classifies_billing_without_leaking_payload(self) -> None:
        error = FakeProviderError(402)

        observation = safe_model_error_observation(error)

        self.assertEqual(model_http_status(error), 402)
        self.assertEqual(
            observation,
            {
                "exception_type": "FakeProviderError",
                "http_status": 402,
                "retryable": False,
            },
        )
        self.assertTrue(model_error_disables_component(error))
        self.assertNotIn("secret", str(observation))
        self.assertEqual(
            safe_model_error_label(error),
            "FakeProviderError:http_402:non_retryable",
        )

    def test_rate_limit_and_server_errors_are_retryable_only_under_bounded_transport(self) -> None:
        self.assertTrue(model_error_retryable(FakeProviderError(429)))
        self.assertTrue(model_error_retryable(FakeProviderError(503)))
        self.assertFalse(model_error_disables_component(FakeProviderError(429)))
        self.assertFalse(model_error_disables_component(FakeProviderError(503)))

    def test_status_can_be_read_from_response_without_reading_its_body(self) -> None:
        class Response:
            status_code = 503
            text = "sensitive response body"

        error = RuntimeError("opaque")
        error.response = Response()  # type: ignore[attr-defined]

        self.assertEqual(model_http_status(error), 503)
        self.assertNotIn("sensitive", str(safe_model_error_observation(error)))


if __name__ == "__main__":
    unittest.main()
