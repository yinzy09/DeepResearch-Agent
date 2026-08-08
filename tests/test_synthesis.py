from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from deepresearch.application.synthesis import (
    ClaimSpec,
    EntailmentDecision,
    LlmClaimGenerator,
    SynthesisService,
    build_evidence_matrix,
    claim_support_score,
    render_verified_report,
)
from deepresearch.domain import (
    ClaimType,
    EvidenceMatrixRow,
    EvidenceSpan,
    PaperRecord,
    VerificationStatus,
)


def paper() -> PaperRecord:
    return PaperRecord(
        provider="fixture",
        provider_id="provider-1",
        paper_id="paper-1",
        canonical_key="doi:10.1/example",
        title="Grounded Retrieval Study",
        merged_providers=["fixture"],
        source_url="https://example.test/paper",
    )


def span(evidence_id: str, text: str, *, full_text: bool, confidence: float = 0.9) -> EvidenceSpan:
    return EvidenceSpan(
        evidence_id=evidence_id,
        paper_id="paper-1",
        document_id="doc-1" if full_text else "abstract:paper-1",
        text=text,
        page_number=3 if full_text else None,
        char_start=0,
        char_end=len(text),
        source_url="https://example.test/paper",
        confidence=confidence,
        is_full_text=full_text,
    )


class FixedGenerator:
    def __init__(self, specs: list[ClaimSpec]) -> None:
        self.specs = specs

    def generate(self, question, matrix, evidence):
        return self.specs


class FixedEntailmentVerifier:
    def __init__(self, label: str, confidence: float) -> None:
        self.label = label
        self.confidence = confidence
        self.last_usage: dict[str, int] = {}
        self.calls = 0

    def verify(self, pairs):
        self.calls += 1
        return {
            pair.pair_id: EntailmentDecision(
                pair_id=pair.pair_id,
                label=self.label,
                confidence=self.confidence,
            )
            for pair in pairs
        }


class RaisingEntailmentVerifier:
    last_usage: dict[str, int] = {}

    def verify(self, pairs):
        raise TimeoutError("fixture verifier timeout")


class UsageEntailmentVerifier:
    def __init__(self, *, return_decisions: bool = True, max_pairs: int = 100) -> None:
        self.return_decisions = return_decisions
        self.max_pairs = max_pairs
        self.last_usage: dict[str, int] = {}
        self.calls = 0

    def verify(self, pairs):
        self.calls += 1
        self.last_usage = {"input_tokens": 120, "output_tokens": 12}
        if not self.return_decisions:
            return {}
        return {
            pair.pair_id: EntailmentDecision(
                pair_id=pair.pair_id,
                label="entailment",
                confidence=0.99,
            )
            for pair in pairs
        }


class StaticStructuredOutputLlm:
    def __init__(self, content: str) -> None:
        self.content = content

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, _prompt):
        return {
            "parsed": None,
            "parsing_error": ValueError("fixture schema mismatch"),
            "raw": SimpleNamespace(
                content=self.content,
                usage_metadata={"input_tokens": 50, "output_tokens": 25},
            ),
        }


class ProviderStatusFailure(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__("sensitive provider response")
        self.status_code = status_code


class RaisingStructuredOutputLlm:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.calls = 0

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, _prompt):
        self.calls += 1
        raise ProviderStatusFailure(self.status_code)


class SequencedRawStructuredOutputLlm:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls = 0

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, _prompt):
        content = self.contents[min(self.calls, len(self.contents) - 1)]
        self.calls += 1
        return {
            "parsed": None,
            "parsing_error": ValueError("fixture schema mismatch"),
            "raw": SimpleNamespace(
                content=content,
                usage_metadata={"input_tokens": 50, "output_tokens": 25},
            ),
        }


class SequencedStructuredOutputLlm:
    def __init__(self, payloads: list[dict]) -> None:
        self.payloads = list(payloads)
        self.calls = 0

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, _prompt):
        payload = self.payloads[min(self.calls, len(self.payloads) - 1)]
        self.calls += 1
        return {
            "parsed": payload,
            "parsing_error": None,
            "raw": SimpleNamespace(usage_metadata={"input_tokens": 10, "output_tokens": 5}),
        }


class EvidenceMatrixTests(unittest.TestCase):
    def test_full_text_gets_priority_when_relevance_is_equal(self) -> None:
        evidence = [
            span("abstract", "Retrieval improves clinical answer grounding.", full_text=False),
            span("full", "Retrieval improves clinical answer grounding.", full_text=True),
        ]
        matrix = build_evidence_matrix("clinical retrieval grounding", [paper()], evidence, max_spans_per_paper=1)
        self.assertEqual(matrix[0].evidence_ids, ["full"])


class ClaimGeneratorRecoveryTests(unittest.TestCase):
    def test_http_402_falls_back_once_then_disables_repeated_paid_calls_with_telemetry(self) -> None:
        llm = RaisingStructuredOutputLlm(402)
        generator = LlmClaimGenerator(llm)
        service = SynthesisService(generator=generator)
        evidence = [span("e1", "The cache reduced request latency.", full_text=True)]

        first = service.synthesize("What changed?", [paper()], evidence)
        second = service.synthesize("What changed next?", [paper()], evidence)

        self.assertEqual(llm.calls, 1)
        self.assertIn("claim_generator_fallback:ProviderStatusFailure", first.warnings)
        self.assertIn("claim_generator_fallback:RuntimeError", second.warnings)
        self.assertEqual(first.metrics["claim_generator_error_http_status"], 402)
        self.assertEqual(second.metrics["claim_generator_error_http_status"], 402)
        self.assertEqual(first.metrics["claim_generator_error_retryable"], 0)
        self.assertEqual(second.metrics["claim_generator_error_observed"], 1)
        self.assertEqual(generator.last_usage, {})

    def test_prompt_local_alias_is_bound_back_to_the_authorized_durable_evidence_id(self) -> None:
        evidence = {"durable-evidence-id-123": span("durable-evidence-id-123", "Observed finding.", full_text=True)}
        matrix = [
            EvidenceMatrixRow(
                row_id="row-alias",
                subquestion="What was observed?",
                paper_id="paper-1",
                evidence_ids=["durable-evidence-id-123"],
            )
        ]
        raw = json.dumps(
            {
                "claims": [
                    {
                        "text": "Observed finding.",
                        "claim_type": "fact",
                        "strength": "direct",
                        "evidence_ids": ["E001"],
                    }
                ]
            }
        )
        generator = LlmClaimGenerator(StaticStructuredOutputLlm(raw))

        claims = generator.generate("What was observed?", matrix, evidence)

        self.assertEqual(claims[0].evidence_ids, ["durable-evidence-id-123"])
        self.assertEqual(generator.last_recovery["resolved_evidence_aliases"], 1)
        self.assertEqual(generator.last_recovery["dropped_evidence_ids"], 0)

    def test_one_invalid_metadata_field_does_not_discard_the_valid_batch(self) -> None:
        evidence = {
            "e1": span("e1", "The cache reduced request latency under burst traffic.", full_text=True),
            "e2": span("e2", "The cache preserved throughput under burst traffic.", full_text=True),
        }
        matrix = [
            EvidenceMatrixRow(
                row_id="row-1",
                subquestion="How does the cache behave?",
                paper_id="paper-1",
                evidence_ids=["e1", "e2"],
            )
        ]
        raw = json.dumps(
            {
                "claims": [
                    {
                        "text": "The cache reduced request latency under burst traffic.",
                        "claim_type": "fact",
                        "strength": "direct",
                        "evidence_ids": ["e1"],
                    },
                    {
                        "text": "The evidence indicates a latency-throughput tradeoff.",
                        "claim_type": "provider_specific_unknown_type",
                        "strength": "tentative",
                        "evidence_ids": ["e1", "e2"],
                    },
                    {
                        "text": "This item cites evidence that was never supplied.",
                        "claim_type": "fact",
                        "strength": "direct",
                        "evidence_ids": ["unknown"],
                    },
                ]
            }
        )
        generator = LlmClaimGenerator(StaticStructuredOutputLlm(raw))

        claims = generator.generate("How does the cache behave?", matrix, evidence)

        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0].claim_type, ClaimType.FACT)
        self.assertEqual(claims[1].claim_type, ClaimType.INFERENCE)
        self.assertEqual(generator.last_recovery["recovered_items"], 2)
        self.assertEqual(generator.last_recovery["normalized_items"], 1)
        self.assertEqual(generator.last_recovery["dropped_items"], 1)
        self.assertEqual(generator.last_recovery["dropped_evidence_ids"], 1)

    def test_provider_truncation_recovers_only_complete_allowlisted_claim_objects(self) -> None:
        evidence = {
            "e1": span("e1", "The cache reduced request latency.", full_text=True),
            "e2": span("e2", "The cache preserved throughput.", full_text=True),
        }
        matrix = [
            EvidenceMatrixRow(
                row_id="row-truncated",
                subquestion="How does the cache behave?",
                paper_id="paper-1",
                evidence_ids=["e1", "e2"],
            )
        ]
        raw = (
            '{"claims":['
            '{"text":"The cache reduced request latency.","claim_type":"fact",'
            '"strength":"direct","evidence_ids":["e1"]},'
            '{"text":"Unknown evidence must be discarded.","claim_type":"fact",'
            '"strength":"direct","evidence_ids":["not-supplied"]},'
            '{"text":"The provider stopped in the middle of this claim'
        )
        generator = LlmClaimGenerator(StaticStructuredOutputLlm(raw))

        claims = generator.generate("How does the cache behave?", matrix, evidence)

        self.assertEqual([claim.evidence_ids for claim in claims], [["e1"]])
        self.assertEqual(generator.last_recovery["partial_json_recovery"], 1)
        self.assertEqual(generator.last_recovery["recovered_items"], 1)
        self.assertEqual(generator.last_recovery["dropped_items"], 1)
        self.assertEqual(generator.last_recovery["dropped_evidence_ids"], 1)

    def test_generator_enforces_claim_limit_and_records_provider_overflow(self) -> None:
        evidence = {
            "e1": span("e1", "First finding.", full_text=True),
            "e2": span("e2", "Second finding.", full_text=True),
        }
        matrix = [
            EvidenceMatrixRow(
                row_id="row-limit",
                subquestion="What was found?",
                paper_id="paper-1",
                evidence_ids=["e1", "e2"],
            )
        ]
        raw = json.dumps(
            {
                "claims": [
                    {"text": f"Finding {index}.", "evidence_ids": ["e1"]}
                    for index in range(3)
                ]
            }
        )
        generator = LlmClaimGenerator(StaticStructuredOutputLlm(raw), max_claims=2)

        claims = generator.generate("What was found?", matrix, evidence)

        self.assertEqual(len(claims), 2)
        self.assertEqual(generator.last_recovery["provider_claim_items"], 3)
        self.assertEqual(generator.last_recovery["claim_limit_dropped_items"], 1)

    def test_chinese_question_repairs_provider_output_language_without_changing_evidence_ids(self) -> None:
        llm = SequencedStructuredOutputLlm(
            [
                {
                    "claims": [
                        {
                            "text": "The neutral cache reduces request latency.",
                            "claim_type": "fact",
                            "strength": "direct",
                            "evidence_ids": ["e1"],
                        }
                    ]
                },
                {
                    "claims": [
                        {
                            "text": "该中性缓存能够降低请求延迟。",
                            "claim_type": "fact",
                            "strength": "direct",
                            "evidence_ids": ["e1"],
                        }
                    ]
                },
            ]
        )
        generator = LlmClaimGenerator(llm)
        evidence = {"e1": span("e1", "The neutral cache reduces request latency.", full_text=True)}
        matrix = [
            EvidenceMatrixRow(
                row_id="row-language",
                subquestion="该缓存如何影响延迟？",
                paper_id="paper-1",
                evidence_ids=["e1"],
            )
        ]

        claims = generator.generate("该缓存如何影响延迟？", matrix, evidence)

        self.assertEqual(claims[0].text, "该中性缓存能够降低请求延迟。")
        self.assertEqual(claims[0].evidence_ids, ["e1"])
        self.assertEqual(generator.last_call_count, 2)
        self.assertEqual(generator.last_successful_call_count, 2)
        self.assertEqual(generator.last_usage["input_tokens"], 20)
        self.assertEqual(generator.last_recovery["language_repair_attempted"], 1)
        self.assertEqual(generator.last_recovery["language_mismatch_items"], 0)

    def test_recovered_claims_still_pass_through_normal_verification(self) -> None:
        evidence = [
            span(
                "e1",
                "The distributed cache reduced request latency under burst traffic.",
                full_text=True,
                confidence=1.0,
            )
        ]
        raw = json.dumps(
            {
                "claims": [
                    {
                        "text": "The distributed cache reduced request latency under burst traffic.",
                        "claim_type": "unexpected_metadata_value",
                        "strength": "direct",
                        "evidence_ids": ["e1"],
                    }
                ]
            }
        )
        outcome = SynthesisService(
            generator=LlmClaimGenerator(StaticStructuredOutputLlm(raw)),
        ).synthesize("What changed under burst traffic?", [paper()], evidence)

        self.assertNotIn("claim_generator_fallback:ValueError", outcome.warnings)
        self.assertEqual(outcome.metrics["claim_generator_recovered_items"], 1)
        self.assertEqual(outcome.metrics["claim_generator_normalized_items"], 1)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.SUPPORTED)

    def test_unrecoverable_output_still_fails_closed_to_extractive_claims(self) -> None:
        evidence = [span("e1", "The cache reduced request latency.", full_text=True)]
        outcome = SynthesisService(
            generator=LlmClaimGenerator(StaticStructuredOutputLlm("not JSON")),
        ).synthesize("What changed?", [paper()], evidence)

        self.assertIn("claim_generator_fallback:ValueError", outcome.warnings)
        self.assertEqual(len(outcome.claims), 1)
        self.assertEqual(outcome.metrics["claim_generator_fallback_used"], 1)
        self.assertEqual(outcome.metrics["claim_generator_fallback_claims"], 1)
        self.assertEqual(outcome.metrics["claim_generator_schema_retry_attempted"], 1)
        self.assertEqual(outcome.metrics["claim_generator_schema_retry_succeeded"], 0)

    def test_unrecoverable_first_response_gets_one_bounded_schema_retry(self) -> None:
        valid = json.dumps(
            {
                "claims": [
                    {
                        "text": "The cache reduced request latency.",
                        "claim_type": "fact",
                        "strength": "direct",
                        "evidence_ids": ["e1"],
                    }
                ]
            }
        )
        llm = SequencedRawStructuredOutputLlm(["not JSON", valid])
        outcome = SynthesisService(
            generator=LlmClaimGenerator(llm),
        ).synthesize(
            "What changed?",
            [paper()],
            [span("e1", "The cache reduced request latency.", full_text=True)],
        )

        self.assertEqual(llm.calls, 2)
        self.assertNotIn("claim_generator_fallback:ValueError", outcome.warnings)
        self.assertIn("claim_generator_schema_retry_succeeded", outcome.warnings)
        self.assertEqual(outcome.metrics["claim_generator_schema_retry_attempted"], 1)
        self.assertEqual(outcome.metrics["claim_generator_schema_retry_succeeded"], 1)
        self.assertEqual(outcome.metrics["claim_generator_schema_retry_first_raw_content_present"], 1)
        self.assertEqual(outcome.metrics["claim_generator_fallback_used"], 0)

    def test_schema_retry_and_language_repair_share_one_supplementary_call_budget(self) -> None:
        english = json.dumps(
            {
                "claims": [
                    {
                        "text": "The cache reduced request latency.",
                        "claim_type": "fact",
                        "strength": "direct",
                        "evidence_ids": ["e1"],
                    }
                ]
            }
        )
        llm = SequencedRawStructuredOutputLlm(["not JSON", english])
        generator = LlmClaimGenerator(llm)
        evidence = {"e1": span("e1", "The cache reduced request latency.", full_text=True)}
        matrix = [
            EvidenceMatrixRow(
                row_id="row-call-budget",
                subquestion="缓存有什么影响？",
                paper_id="paper-1",
                evidence_ids=["e1"],
            )
        ]

        generator.generate("缓存有什么影响？", matrix, evidence)

        self.assertEqual(llm.calls, 2)
        self.assertEqual(generator.last_recovery["schema_retry_succeeded"], 1)
        self.assertEqual(generator.last_recovery["language_repair_skipped_call_budget"], 1)
        self.assertEqual(generator.last_recovery["language_mismatch_items"], 1)

    def test_schema_recovery_cannot_bypass_numeric_hard_guards(self) -> None:
        evidence = [
            span(
                "e1",
                "The cache reduced median latency by 35% under burst traffic.",
                full_text=True,
                confidence=1.0,
            )
        ]
        raw = json.dumps(
            {
                "claims": [
                    {
                        "text": "The cache reduced median latency by 53% under burst traffic.",
                        "claim_type": "unknown_metadata_type",
                        "strength": "direct",
                        "evidence_ids": ["e1"],
                    }
                ]
            }
        )
        outcome = SynthesisService(
            generator=LlmClaimGenerator(StaticStructuredOutputLlm(raw)),
        ).synthesize("How much did latency change?", [paper()], evidence)

        self.assertNotIn(
            outcome.claims[0].verification_status,
            {VerificationStatus.SUPPORTED, VerificationStatus.PARTIALLY_SUPPORTED},
        )


class ClaimVerificationTests(unittest.TestCase):
    def test_cross_language_entailment_is_reportable_but_keeps_abstract_quality_cap(self) -> None:
        evidence = [
            span(
                "e1",
                "The cache reduced median latency by 35% while throughput remained stable.",
                full_text=False,
                confidence=0.55,
            )
        ]
        verifier = FixedEntailmentVerifier("entailment", 0.98)
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text="该缓存将中位延迟降低了35%。", evidence_ids=["e1"])]),
            entailment_verifier=verifier,
        ).synthesize("缓存对延迟有什么影响？", [paper()], evidence)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.PARTIALLY_SUPPORTED)
        self.assertEqual(verifier.calls, 1)
        report = render_verified_report("Review", "缓存对延迟有什么影响？", [paper()], evidence, outcome)
        self.assertIn("初步证据表明：该缓存将中位延迟降低了35%", report)

    def test_perfect_entailment_cannot_promote_abstract_only_evidence_to_fully_supported(self) -> None:
        evidence = [
            span(
                "e1",
                "The cache reduced median latency by 35% while throughput remained stable.",
                full_text=False,
                confidence=0.55,
            )
        ]
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text="该缓存将中位延迟降低了35%。", evidence_ids=["e1"])]),
            entailment_verifier=FixedEntailmentVerifier("entailment", 1.0),
        ).synthesize("缓存对延迟有什么影响？", [paper()], evidence)

        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.PARTIALLY_SUPPORTED)
        self.assertIn("abstract_only_evidence_quality_cap", outcome.claims[0].verification_notes)

    def test_missing_semantic_decision_fails_required_pair_closed(self) -> None:
        evidence_text = "The intervention improved retrieval recall in adults under the tested protocol."
        claim_text = "The tested intervention improved recall for adult participants."
        self.assertGreater(claim_support_score(claim_text, evidence_text), 0.30)
        self.assertLess(claim_support_score(claim_text, evidence_text), 0.95)
        verifier = UsageEntailmentVerifier(return_decisions=False)
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text=claim_text, evidence_ids=["e1"])]),
            entailment_verifier=verifier,
            support_threshold=0.95,
            partial_threshold=0.30,
        ).synthesize(
            "Who benefited?",
            [paper()],
            [span("e1", evidence_text, full_text=True, confidence=1.0)],
        )

        self.assertEqual(verifier.calls, 1)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.UNSUPPORTED)
        self.assertEqual(outcome.metrics["entailment_decisions_missing"], 1)
        self.assertIn("claim_entailment_decisions_missing:1", outcome.warnings)

    def test_claim_admission_respects_entailment_pair_budget_before_model_call(self) -> None:
        evidence_text = "The intervention improved retrieval recall in adults under the tested protocol."
        verifier = UsageEntailmentVerifier(max_pairs=1)
        outcome = SynthesisService(
            generator=FixedGenerator(
                [
                    ClaimSpec(text="该干预改善了成年人的检索召回率。", evidence_ids=["e1"]),
                    ClaimSpec(text="成人参与者的检索召回率得到提高。", evidence_ids=["e1"]),
                ]
            ),
            entailment_verifier=verifier,
        ).synthesize(
            "Who benefited?",
            [paper()],
            [span("e1", evidence_text, full_text=True, confidence=1.0)],
        )

        self.assertEqual(verifier.calls, 1)
        self.assertEqual(outcome.metrics["claim_specs_generated"], 2)
        self.assertEqual(outcome.metrics["claim_specs_admitted"], 1)
        self.assertEqual(outcome.metrics["claim_specs_dropped_by_entailment_budget"], 1)
        self.assertEqual(outcome.metrics["entailment_pairs"], 1)
        self.assertEqual(outcome.metrics["entailment_decisions_missing"], 0)
        self.assertIn("claim_entailment_budget_dropped:1", outcome.warnings)

    def test_reused_verifier_does_not_leak_previous_case_usage_when_nli_is_skipped(self) -> None:
        verifier = UsageEntailmentVerifier()
        generator = FixedGenerator(
            [ClaimSpec(text="该缓存降低了请求延迟。", evidence_ids=["e1"])]
        )
        service = SynthesisService(generator=generator, entailment_verifier=verifier)
        service.synthesize(
            "缓存有什么影响？",
            [paper()],
            [span("e1", "The cache reduced request latency.", full_text=True, confidence=1.0)],
        )
        self.assertEqual(verifier.calls, 1)
        self.assertEqual(verifier.last_usage["input_tokens"], 120)

        generator.specs = [ClaimSpec(text="The cache reduced request latency.", evidence_ids=["e1"])]
        second = service.synthesize(
            "What changed?",
            [paper()],
            [span("e1", "The cache reduced request latency.", full_text=True, confidence=1.0)],
        )

        self.assertEqual(verifier.calls, 1)
        self.assertEqual(verifier.last_usage, {})
        self.assertEqual(second.metrics["model_input_tokens"], 0)

    def test_cross_language_semantic_verifier_cannot_override_hard_safety_gates(self) -> None:
        cases = [
            (
                "该缓存将中位延迟降低了53%。",
                "The cache reduced median latency by 35% while throughput remained stable.",
            ),
            (
                "该干预未改善检索召回率。",
                "The intervention improved retrieval recall while latency stayed stable.",
            ),
            (
                "治疗暴露导致症状评分降低。",
                "Treatment exposure was associated with lower symptom scores in the observational cohort.",
            ),
        ]
        for index, (claim_text, evidence_text) in enumerate(cases):
            with self.subTest(index=index):
                verifier = FixedEntailmentVerifier("entailment", 0.99)
                evidence = [span("e1", evidence_text, full_text=True, confidence=1.0)]
                outcome = SynthesisService(
                    generator=FixedGenerator([ClaimSpec(text=claim_text, evidence_ids=["e1"])]),
                    entailment_verifier=verifier,
                ).synthesize("What does the evidence establish?", [paper()], evidence)
                self.assertNotIn(
                    outcome.claims[0].verification_status,
                    {VerificationStatus.SUPPORTED, VerificationStatus.PARTIALLY_SUPPORTED},
                )
                self.assertEqual(verifier.calls, 0)

    def test_number_formatting_and_unrelated_negation_do_not_create_false_rejections(self) -> None:
        evidence = [
            span(
                "e1",
                "A separate baseline did not converge. The released corpus contains 39,739 object scans.",
                full_text=True,
                confidence=1.0,
            )
        ]
        verifier = FixedEntailmentVerifier("entailment", 0.99)
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text="发布的数据集包含39739个物体扫描。", evidence_ids=["e1"])]),
            entailment_verifier=verifier,
        ).synthesize("How large is the corpus?", [paper()], evidence)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.SUPPORTED)
        self.assertEqual(verifier.calls, 1)

    def test_equivalent_number_words_ranges_and_unicode_decimals_pass_hard_guards(self) -> None:
        cases = [
            ("The cohort included 37 patients.", "Thirty-seven patients were included in the cohort."),
            ("Rates ranged from 0% to 87%.", "Reported rates varied widely (0-87%)."),
            ("The adjusted difference was -4.4%.", "The adjusted treatment difference was -4·4%."),
            ("Throughput improved by 2-4×.", "Throughput improved by 2--4×."),
            ("Peak memory fell by 23%.", r"Peak memory was $23\%$ lower."),
            (
                "OPT-30B achieved 3.50 token/s.",
                "For OPT-30B, measured throughput was 3.50 token/s.",
            ),
        ]
        for claim, evidence_text in cases:
            with self.subTest(claim=claim):
                self.assertGreater(claim_support_score(claim, evidence_text), 0.0)

        self.assertEqual(
            claim_support_score("The adjusted difference was -4.4%.", "The difference was 4.4%."),
            0.0,
        )

        cross_language_cases = [
            ("该模型包含1750亿个参数。", "The model contains 175 billion parameters."),
            (
                "在18GB显存上微调1750亿参数的OPT-175B模型。",
                "OPT-175B, with 175 billion parameters, was fine-tuned on an 18GB GPU.",
            ),
        ]
        for claim, evidence_text in cross_language_cases:
            with self.subTest(claim=claim):
                verifier = FixedEntailmentVerifier("entailment", 0.99)
                outcome = SynthesisService(
                    generator=FixedGenerator([ClaimSpec(text=claim, evidence_ids=["e1"])]),
                    entailment_verifier=verifier,
                ).synthesize("How large is the model?", [paper()], [span("e1", evidence_text, full_text=True)])
                self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.SUPPORTED)
                self.assertEqual(verifier.calls, 1)

    def test_expanded_initialism_is_not_misread_as_an_entity_substitution(self) -> None:
        claim = "The review included 17 RCTs."
        evidence_text = "The review included 17 randomized controlled trials."
        self.assertGreater(claim_support_score(claim, evidence_text), 0.0)

    def test_no_worsening_paraphrase_does_not_contradict_disease_control(self) -> None:
        claim = "Disease control was confirmed in most patients after switching."
        evidence_text = "Disease control (no worsening after switching) was confirmed in most patients."
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text=claim, evidence_ids=["e1"])]),
            support_threshold=0.55,
            partial_threshold=0.30,
        ).synthesize("Was disease control maintained?", [paper()], [span("e1", evidence_text, full_text=True)])
        self.assertNotEqual(outcome.claims[0].verification_status, VerificationStatus.CONFLICTED)

    def test_high_overlap_neutral_nli_cannot_remain_partially_supported(self) -> None:
        evidence = [
            span(
                "e1",
                "The intervention improved retrieval recall in adults under the tested protocol.",
                full_text=True,
                confidence=1.0,
            )
        ]
        verifier = FixedEntailmentVerifier("neutral", 0.99)
        outcome = SynthesisService(
            generator=FixedGenerator(
                [ClaimSpec(text="The intervention improved retrieval recall in children under the tested protocol.", evidence_ids=["e1"])]
            ),
            entailment_verifier=verifier,
            support_threshold=0.95,
            partial_threshold=0.30,
        ).synthesize("Who benefited?", [paper()], evidence)
        self.assertEqual(verifier.calls, 1)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.UNSUPPORTED)

    def test_positive_claim_cannot_override_aligned_negative_evidence(self) -> None:
        evidence = [span("e1", "The intervention did not improve retrieval recall.", full_text=True, confidence=1.0)]
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text="The intervention improved retrieval recall.", evidence_ids=["e1"])]),
            entailment_verifier=FixedEntailmentVerifier("entailment", 0.99),
            support_threshold=0.3,
            partial_threshold=0.15,
        ).synthesize("Did recall improve?", [paper()], evidence)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.CONFLICTED)

    def test_chinese_technical_compounds_are_not_misread_as_proposition_negation(self) -> None:
        evidence = [
            span(
                "e1",
                "The framework uses unsupervised learning, preserves model invariants, and operates over wireless networks.",
                full_text=True,
                confidence=1.0,
            )
        ]
        verifier = FixedEntailmentVerifier("entailment", 0.99)
        outcome = SynthesisService(
            generator=FixedGenerator(
                [ClaimSpec(text="该框架采用无监督学习、保持模型不变量，并适用于无线网络。", evidence_ids=["e1"])]
            ),
            entailment_verifier=verifier,
        ).synthesize("What properties does the framework have?", [paper()], evidence)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.SUPPORTED)
        self.assertEqual(verifier.calls, 1)

    def test_chinese_sentence_alignment_ignores_unrelated_negative_clause(self) -> None:
        evidence = [
            span(
                "e1",
                "该缓存具有低延迟和高吞吐优势。现有基线无法处理突发流量。",
                full_text=True,
                confidence=1.0,
            )
        ]
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text="该缓存具有低延迟和高吞吐优势。", evidence_ids=["e1"])]),
        ).synthesize("缓存有哪些优势？", [paper()], evidence)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.SUPPORTED)

    def test_semantic_neutral_and_verifier_failure_fail_closed(self) -> None:
        evidence = [
            span(
                "e1",
                "The distributed cache reduced request latency under burst traffic.",
                full_text=True,
                confidence=1.0,
            )
        ]
        claim = ClaimSpec(text="分布式缓存降低了突发流量下的请求延迟。", evidence_ids=["e1"])
        neutral = SynthesisService(
            generator=FixedGenerator([claim]),
            entailment_verifier=FixedEntailmentVerifier("neutral", 0.99),
        ).synthesize("What changed?", [paper()], evidence)
        self.assertEqual(neutral.claims[0].verification_status, VerificationStatus.UNSUPPORTED)
        failed = SynthesisService(
            generator=FixedGenerator([claim]),
            entailment_verifier=RaisingEntailmentVerifier(),
        ).synthesize("What changed?", [paper()], evidence)
        self.assertEqual(failed.claims[0].verification_status, VerificationStatus.UNSUPPORTED)
        self.assertIn("claim_entailment_verifier_failed:TimeoutError", failed.warnings)

    def test_numeric_and_polarity_conflicts_are_not_treated_as_support(self) -> None:
        evidence = "The cache reduced median latency by 35% and error rate stayed stable."
        self.assertEqual(claim_support_score("The cache reduced median latency by 53%.", evidence), 0.0)
        positive = "The intervention improved retrieval recall while latency stayed stable."
        self.assertLess(claim_support_score("The intervention did not improve retrieval recall.", positive), 0.24)
        scoped = "The climate model compares regional rainfall forecasts and reports calibration error."
        self.assertLess(claim_support_score("The climate model eliminates all uncertainty in rainfall forecasts.", scoped), 0.24)
        association = "Treatment exposure was associated with lower symptom scores in the observational cohort."
        self.assertLess(claim_support_score("Treatment exposure caused lower symptom scores.", association), 0.55)

    def test_reversed_comparison_is_classified_as_contradicting_evidence(self) -> None:
        evidence = [span("e1", "Model A outperformed Model B on the held-out benchmark.", full_text=True)]
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text="Model B outperformed Model A on the held-out benchmark.", evidence_ids=["e1"])]),
            support_threshold=0.55,
            partial_threshold=0.30,
        ).synthesize("Which model performed better?", [paper()], evidence)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.CONFLICTED)

    def test_unsupported_claim_is_excluded_from_rendered_report(self) -> None:
        evidence = [span("e1", "The experiment reports a ten percent recall improvement.", full_text=True)]
        generator = FixedGenerator(
            [
                ClaimSpec(text="The experiment reports a ten percent recall improvement.", evidence_ids=["e1"]),
                ClaimSpec(text="The method eliminates all hallucinations in every domain.", evidence_ids=["e1"]),
            ]
        )
        outcome = SynthesisService(generator=generator, support_threshold=0.3, partial_threshold=0.15).synthesize(
            "Does retrieval improve recall?", [paper()], evidence
        )
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.SUPPORTED)
        self.assertEqual(outcome.claims[1].verification_status, VerificationStatus.UNSUPPORTED)
        report = render_verified_report("Review", "Does retrieval improve recall?", [paper()], evidence, outcome)
        self.assertIn("ten percent recall improvement", report)
        self.assertNotIn("eliminates all hallucinations", report)
        self.assertIn("p. 3", report)

    def test_unknown_evidence_id_never_verifies(self) -> None:
        evidence = [span("e1", "Observed evidence.", full_text=True)]
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text="Observed evidence.", evidence_ids=["missing"])]),
            support_threshold=0.2,
        ).synthesize("What was observed?", [paper()], evidence)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.UNSUPPORTED)
        self.assertIn("unknown_evidence_id:missing", outcome.claims[0].verification_notes)

    def test_salient_entity_mismatch_is_rejected_by_the_full_synthesis_pipeline(self) -> None:
        evidence = [span("e1", "The model was evaluated on the MNLI dataset.", full_text=True)]
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text="The model was evaluated on the SQuAD dataset.", evidence_ids=["e1"])]),
            support_threshold=0.55,
            partial_threshold=0.30,
        ).synthesize("Which dataset was used?", [paper()], evidence)
        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.UNSUPPORTED)

    def test_bibliographic_identity_is_available_for_attribution_but_not_as_a_finding(self) -> None:
        attributed_paper = PaperRecord(
            provider="fixture",
            provider_id="metadata-study",
            paper_id="paper-1",
            canonical_key="doi:10.1/metadata",
            title="Metadata-Aware Evaluation",
            year=2024,
            merged_providers=["fixture"],
            source_url="https://example.test/metadata",
        )
        evidence = [
            span(
                "e1",
                "The experiment reports that retrieval improved factual precision on the held-out evaluation.",
                full_text=True,
            )
        ]
        verifier = FixedEntailmentVerifier("entailment", 1.0)
        outcome = SynthesisService(
            generator=FixedGenerator(
                [
                    ClaimSpec(
                        text=(
                            'The 2024 study "Metadata-Aware Evaluation" reports that retrieval improved '
                            "factual precision on the held-out evaluation."
                        ),
                        evidence_ids=["e1"],
                    )
                ]
            ),
            entailment_verifier=verifier,
            support_threshold=0.55,
            partial_threshold=0.30,
        ).synthesize("What did the study report?", [attributed_paper], evidence)

        self.assertEqual(outcome.claims[0].verification_status, VerificationStatus.SUPPORTED)

    def test_polarity_contradiction_is_visible_and_excluded(self) -> None:
        evidence = [span("e1", "The intervention improved retrieval recall while latency stayed stable.", full_text=True)]
        outcome = SynthesisService(
            generator=FixedGenerator([ClaimSpec(text="The intervention did not improve retrieval recall.", evidence_ids=["e1"])]),
            support_threshold=0.3,
            partial_threshold=0.15,
        ).synthesize("Did the intervention improve recall?", [paper()], evidence)
        claim = outcome.claims[0]
        self.assertEqual(claim.verification_status, VerificationStatus.CONFLICTED)
        self.assertEqual(claim.citations[0].relation, "contradicts")
        report = render_verified_report("Review", "Did it improve?", [paper()], evidence, outcome)
        self.assertNotIn(claim.text, report)


if __name__ == "__main__":
    unittest.main()
