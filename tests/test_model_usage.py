from __future__ import annotations

import unittest
from unittest.mock import patch

from deepresearch.application.discovery import DiscoveryMetrics, DiscoveryOutcome, LlmScholarlyQueryPlanner, QueryVariantPlan
from deepresearch.application.model_usage import extract_model_usage
from deepresearch.application.review_composition import ReviewCompositionOutcome, ReviewOutline
from deepresearch.application.synthesis import SynthesisOutcome
from deepresearch.domain import DiscoveryQuery
from deepresearch.research_run_service import _aggregate_model_usage


class RawMessage:
    usage_metadata = {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}
    response_metadata = {}


class StructuredRunnable:
    def invoke(self, prompt):
        return {"raw": RawMessage(), "parsed": QueryVariantPlan(queries=["graph retrieval evaluation"]), "parsing_error": None}


class FakeLlm:
    def __init__(self) -> None:
        self.include_raw = False
        self.method = None

    def with_structured_output(self, schema, *, method=None, include_raw=False):
        self.include_raw = include_raw
        self.method = method
        return StructuredRunnable()


class ProviderFailure(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__("sensitive provider payload")
        self.status_code = status_code


class SuccessThenFailureRunnable:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, prompt):
        del prompt
        self.calls += 1
        if self.calls == 1:
            return {
                "raw": RawMessage(),
                "parsed": QueryVariantPlan(queries=["first successful query"]),
                "parsing_error": None,
            }
        raise ProviderFailure(402)


class SuccessThenFailureLlm:
    def __init__(self) -> None:
        self.runnable = SuccessThenFailureRunnable()

    def with_structured_output(self, *_args, **_kwargs):
        return self.runnable


class ModelUsageTests(unittest.TestCase):
    def test_structured_query_planner_preserves_usage_metadata(self) -> None:
        llm = FakeLlm()
        with patch.dict("os.environ", {"STRUCTURED_OUTPUT_METHOD": "json_mode"}, clear=False):
            planner = LlmScholarlyQueryPlanner(llm)
            queries = planner.plan(DiscoveryQuery(query_text="graph retrieval evaluation"))
        self.assertEqual(queries, ["graph retrieval evaluation"])
        self.assertTrue(llm.include_raw)
        self.assertEqual(llm.method, "json_mode")
        self.assertEqual(planner.last_usage, {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500})

    def test_query_planner_failure_clears_previous_case_usage_and_records_safe_status(self) -> None:
        planner = LlmScholarlyQueryPlanner(SuccessThenFailureLlm())
        planner.plan(DiscoveryQuery(query_text="first question"))

        with self.assertRaises(ProviderFailure):
            planner.plan(DiscoveryQuery(query_text="second question"))

        self.assertEqual(planner.last_usage, {})
        self.assertEqual(
            planner.last_error,
            {
                "exception_type": "ProviderFailure",
                "http_status": 402,
                "retryable": False,
            },
        )

    def test_cost_is_estimated_only_from_reported_tokens_and_configured_prices(self) -> None:
        outcome = DiscoveryOutcome(
            query=DiscoveryQuery(query_text="graph retrieval"),
            metrics=DiscoveryMetrics(
                query_planner_attempted=True,
                model_calls=1,
                model_input_tokens=1000,
                model_output_tokens=500,
            ),
        )
        synthesis = SynthesisOutcome(
            metrics={"model_calls_attempted": 1, "model_calls": 1, "model_input_tokens": 2000, "model_output_tokens": 500}
        )
        with patch.dict(
            "os.environ",
            {"MODEL_INPUT_COST_PER_MILLION": "2", "MODEL_OUTPUT_COST_PER_MILLION": "4"},
            clear=False,
        ):
            usage = _aggregate_model_usage(outcome, synthesis)
        self.assertEqual(usage["model_calls"], 2)
        self.assertEqual(usage["model_input_tokens"], 3000)
        self.assertEqual(usage["estimated_cost_usd"], 0.01)
        self.assertEqual(usage["cost_tracking_status"], "estimated_from_reported_tokens")

    def test_review_composition_usage_is_included_in_the_run_total(self) -> None:
        outcome = DiscoveryOutcome(
            query=DiscoveryQuery(query_text="neutral evidence review"),
            metrics=DiscoveryMetrics(model_calls=1, model_input_tokens=100, model_output_tokens=20),
        )
        synthesis = SynthesisOutcome(
            metrics={"model_calls": 2, "model_input_tokens": 200, "model_output_tokens": 40}
        )
        composition = ReviewCompositionOutcome(
            content="# Review",
            outline=ReviewOutline(report_title="Review", sections=[]),
            metrics={"model_calls": 1, "model_input_tokens": 300, "model_output_tokens": 60},
        )

        usage = _aggregate_model_usage(outcome, synthesis, composition)

        self.assertEqual(usage["model_calls"], 4)
        self.assertEqual(usage["model_input_tokens"], 600)
        self.assertEqual(usage["model_output_tokens"], 120)

    def test_usage_normalization_handles_openai_compatible_metadata(self) -> None:
        self.assertEqual(extract_model_usage(RawMessage())["total_tokens"], 1500)


if __name__ == "__main__":
    unittest.main()
