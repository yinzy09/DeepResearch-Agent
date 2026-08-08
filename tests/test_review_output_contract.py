from __future__ import annotations

import re
import unittest

from deepresearch.application.review_composition import (
    LlmReviewComposer,
    ReviewOutline,
    ReviewSectionPlan,
    compose_verified_review,
)
from deepresearch.application.synthesis import SynthesisOutcome, render_verified_report
from deepresearch.domain import (
    AuthorRef,
    CitationBinding,
    Claim,
    ClaimStrength,
    ClaimType,
    EvidenceSpan,
    PaperRecord,
    VerificationStatus,
)


def _paper(paper_id: str, title: str, year: int, author: str) -> PaperRecord:
    return PaperRecord(
        provider="fixture",
        provider_id=f"provider-{paper_id}",
        paper_id=paper_id,
        canonical_key=f"fixture:{paper_id}",
        title=title,
        year=year,
        authors=[AuthorRef(name=author)],
        venue="Journal of Neutral Results",
        merged_providers=["fixture"],
        source_url=f"https://example.test/{paper_id}",
    )


def _evidence(evidence_id: str, paper_id: str, text: str, page: int) -> EvidenceSpan:
    return EvidenceSpan(
        evidence_id=evidence_id,
        paper_id=paper_id,
        document_id=f"document-{paper_id}",
        text=text,
        page_number=page,
        char_start=0,
        char_end=len(text),
        source_url=f"https://example.test/{paper_id}",
        confidence=0.95,
        is_full_text=True,
    )


def _citation(
    citation_id: str,
    evidence_id: str,
    paper_id: str,
    *,
    relation: str = "supports",
) -> CitationBinding:
    return CitationBinding(
        citation_id=citation_id,
        evidence_id=evidence_id,
        paper_id=paper_id,
        support_score=0.9,
        relation=relation,
    )


def _claim(
    claim_id: str,
    text: str,
    claim_type: ClaimType,
    status: VerificationStatus,
    citations: list[CitationBinding],
) -> Claim:
    return Claim(
        claim_id=claim_id,
        text=text,
        claim_type=claim_type,
        strength=(
            ClaimStrength.SYNTHESIZED
            if claim_type in {ClaimType.CONSENSUS, ClaimType.COMPARISON, ClaimType.DISAGREEMENT}
            else ClaimStrength.DIRECT
        ),
        citations=citations,
        verification_status=status,
    )


def _review_fixture(*, chinese: bool = False) -> tuple[list[PaperRecord], list[EvidenceSpan], SynthesisOutcome]:
    papers = [
        _paper("paper-alpha", "Alpha Study of the Shared Outcome", 2022, "A. Author"),
        _paper("paper-beta", "Beta Study Across a Second Setting", 2023, "B. Author"),
        _paper("paper-gamma", "Gamma Study of Boundary Conditions", 2024, "C. Author"),
        _paper("paper-delta", "CONTRADICTORY_REFERENCE_SENTINEL", 2024, "D. Author"),
    ]
    evidence = [
        _evidence(
            "evidence-alpha",
            "paper-alpha",
            "The intervention improved the shared outcome in the first setting.",
            2,
        ),
        _evidence(
            "evidence-beta",
            "paper-beta",
            "The intervention improved the shared outcome in the second setting, with a smaller effect.",
            4,
        ),
        _evidence(
            "evidence-gamma",
            "paper-gamma",
            "The short follow-up and narrow sample limit generalization beyond the observed settings.",
            7,
        ),
        _evidence(
            "evidence-delta",
            "paper-delta",
            "A conflicting result was observed under a different protocol.",
            5,
        ),
    ]
    texts = (
        {
            "consensus": "多项研究均观察到共同结局有所改善，但不同场景中的效应幅度并不一致。",
            "comparison": "第二种场景中的改善幅度小于第一种场景。",
            "limitation": "随访时间较短且样本范围较窄，限制了结论的外推。",
            "unsupported": "不受支持的结论不得出现在正文：UNSUPPORTED_CLAIM_SENTINEL。",
            "conflicted": "相互冲突的结论不得伪装成共识：CONFLICTED_CLAIM_SENTINEL。",
        }
        if chinese
        else {
            "consensus": "Across the included studies, the shared outcome improved, although effect sizes varied by setting.",
            "comparison": "The improvement was smaller in the second setting than in the first setting.",
            "limitation": "Short follow-up and narrow samples limit generalization beyond the observed settings.",
            "unsupported": "An unsupported statement must not leak: UNSUPPORTED_CLAIM_SENTINEL.",
            "conflicted": "A conflicted statement must not look like consensus: CONFLICTED_CLAIM_SENTINEL.",
        }
    )
    claims = [
        _claim(
            "claim-consensus",
            texts["consensus"],
            ClaimType.CONSENSUS,
            VerificationStatus.SUPPORTED,
            [
                _citation("cite-alpha", "evidence-alpha", "paper-alpha"),
                _citation("cite-beta", "evidence-beta", "paper-beta", relation="qualifies"),
                _citation(
                    "cite-contradiction-on-accepted-claim",
                    "evidence-delta",
                    "paper-delta",
                    relation="contradicts",
                ),
            ],
        ),
        _claim(
            "claim-comparison",
            texts["comparison"],
            ClaimType.COMPARISON,
            VerificationStatus.PARTIALLY_SUPPORTED,
            [
                _citation("cite-comparison-alpha", "evidence-alpha", "paper-alpha"),
                _citation("cite-comparison-beta", "evidence-beta", "paper-beta"),
            ],
        ),
        _claim(
            "claim-limitation",
            texts["limitation"],
            ClaimType.LIMITATION,
            VerificationStatus.SUPPORTED,
            [_citation("cite-gamma", "evidence-gamma", "paper-gamma", relation="qualifies")],
        ),
        _claim(
            "claim-unsupported",
            texts["unsupported"],
            ClaimType.FACT,
            VerificationStatus.UNSUPPORTED,
            [_citation("cite-unsupported", "evidence-alpha", "paper-alpha")],
        ),
        _claim(
            "claim-conflicted",
            texts["conflicted"],
            ClaimType.DISAGREEMENT,
            VerificationStatus.CONFLICTED,
            [_citation("cite-conflicted", "evidence-delta", "paper-delta", relation="contradicts")],
        ),
    ]
    return papers, evidence, SynthesisOutcome(
        claims=claims,
        warnings=["PRIVATE_PIPELINE_WARNING_DO_NOT_RENDER"],
        metrics={"claims_total": len(claims)},
    )


def _section(report: str, heading: str) -> str:
    match = re.search(
        rf"(?ms)^## {re.escape(heading)}\s*$\n(.*?)(?=^## |\Z)",
        report,
    )
    if match is None:
        raise AssertionError(f"missing section: {heading}")
    return match.group(1).strip()


class InvalidOutlineComposer:
    """A provider-shaped fixture with duplicate, unknown, omitted, and rejected IDs."""

    def plan(self, question: str, accepted_claims: list[Claim]) -> ReviewOutline:
        del question, accepted_claims
        return ReviewOutline(
            report_title="Fixture outline",
            sections=[
                ReviewSectionPlan(
                    heading="Theme chosen by the composer",
                    claim_ids=[
                        "claim-consensus",
                        "claim-does-not-exist",
                        "claim-consensus",
                        "claim-unsupported",
                        "claim-conflicted",
                    ],
                )
            ],
        )


class ReviewProviderFailure(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__("sensitive provider response")
        self.status_code = status_code


class RaisingReviewLlm:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.calls = 0

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, _prompt):
        self.calls += 1
        raise ReviewProviderFailure(self.status_code)


class ReviewOutputContractTests(unittest.TestCase):
    """Topic-neutral contracts for a readable review, independent of benchmark cases."""

    def test_http_402_composer_failure_is_safe_observable_and_not_repeated(self) -> None:
        papers, evidence, synthesis = _review_fixture()
        llm = RaisingReviewLlm(402)
        composer = LlmReviewComposer(llm)

        first = compose_verified_review(
            "Review",
            "What can be concluded?",
            papers,
            evidence,
            synthesis,
            composer=composer,
        )
        second = compose_verified_review(
            "Review",
            "What can be concluded next?",
            papers,
            evidence,
            synthesis,
            composer=composer,
        )

        self.assertEqual(llm.calls, 1)
        self.assertIn("review_composer_fallback:ReviewProviderFailure", first.warnings)
        self.assertIn("review_composer_fallback:RuntimeError", second.warnings)
        self.assertEqual(first.metrics["model_error_http_status"], 402)
        self.assertEqual(second.metrics["model_error_http_status"], 402)
        self.assertEqual(first.metrics["model_error_retryable"], 0)
        self.assertEqual(composer.last_usage, {})

    def test_english_review_has_the_sections_and_narrative_shape_of_a_review(self) -> None:
        papers, evidence, outcome = _review_fixture()

        report = render_verified_report(
            "A Neutral Evidence Review",
            "How has the intervention developed across settings?",
            papers,
            evidence,
            outcome,
        )

        headings = [
            "Abstract",
            "Scope and method",
            "Thematic synthesis",
            "Limitations",
            "Conclusion",
            "References",
        ]
        for heading in headings:
            self.assertTrue(_section(report, heading), heading)

        representative_claims = [
            claim.text
            for claim in outcome.claims
            if claim.verification_status
            in {VerificationStatus.SUPPORTED, VerificationStatus.PARTIALLY_SUPPORTED}
        ]
        abstract = _section(report, "Abstract")
        conclusion = _section(report, "Conclusion")
        for claim_text in representative_claims:
            self.assertIn(claim_text, abstract)
            self.assertIn(claim_text, conclusion)

        synthesis = _section(report, "Thematic synthesis")
        narrative_lines = [
            line
            for line in synthesis.splitlines()
            if line.strip() and not re.match(r"^\s*(?:[-*+] |\d+[.)] )", line)
        ]
        self.assertTrue(narrative_lines, "thematic synthesis must contain prose, not only list items")
        substantive_lines = [
            line
            for line in synthesis.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        bullet_lines = [line for line in substantive_lines if re.match(r"^\s*(?:[-*+] |\d+[.)] )", line)]
        self.assertLess(
            len(bullet_lines),
            max(1, len(substantive_lines) / 2),
            "a review must be predominantly narrative rather than a claim-by-claim bullet dump",
        )
        multi_source_paragraphs = [
            paragraph
            for paragraph in re.split(r"\n\s*\n", synthesis)
            if len(set(re.findall(r"\[(?:\^)?([^\]]+)\]", paragraph))) >= 2
        ]
        self.assertTrue(multi_source_paragraphs, "at least one synthesis paragraph must compare or combine sources")
        thematic_headings = set(re.findall(r"(?m)^###\s+(.+?)\s*$", synthesis))
        self.assertTrue(thematic_headings)
        self.assertTrue(thematic_headings.isdisjoint({paper.title for paper in papers}))

    def test_chinese_question_uses_chinese_review_scaffolding(self) -> None:
        papers, evidence, outcome = _review_fixture(chinese=True)

        report = render_verified_report(
            "中性证据综述",
            "该干预在不同场景中的研究进展如何？",
            papers,
            evidence,
            outcome,
        )

        for heading in ["摘要", "范围与方法", "主题综合", "局限性", "结论", "参考文献"]:
            self.assertTrue(_section(report, heading), heading)
        self.assertNotIn("## Evidence-grounded findings", report)
        self.assertNotIn("**Research question:**", report)

    def test_internal_diagnostics_and_rejected_claims_do_not_leak_into_the_review(self) -> None:
        papers, evidence, outcome = _review_fixture()

        report = render_verified_report(
            "A Neutral Evidence Review",
            "What can be concluded from the available evidence?",
            papers,
            evidence,
            outcome,
        )

        self.assertNotIn("PRIVATE_PIPELINE_WARNING_DO_NOT_RENDER", report)
        self.assertNotIn("Verification warnings", report)
        self.assertNotIn("UNSUPPORTED_CLAIM_SENTINEL", report)
        self.assertNotIn("CONFLICTED_CLAIM_SENTINEL", report)
        self.assertNotIn("cite-unsupported", report)
        self.assertNotIn("cite-conflicted", report)

    def test_references_include_readable_metadata_and_only_reportable_relations(self) -> None:
        papers, evidence, outcome = _review_fixture()

        report = render_verified_report(
            "A Neutral Evidence Review",
            "What can be concluded from the available evidence?",
            papers,
            evidence,
            outcome,
        )
        references = _section(report, "References")

        for title, year in [
            ("Alpha Study of the Shared Outcome", "2022"),
            ("Beta Study Across a Second Setting", "2023"),
            ("Gamma Study of Boundary Conditions", "2024"),
        ]:
            self.assertIn(title, references)
            self.assertIn(year, references)
        self.assertIn("https://example.test/paper-alpha", references)
        self.assertNotIn("CONTRADICTORY_REFERENCE_SENTINEL", report)
        self.assertNotIn("cite-contradiction-on-accepted-claim", report)

        numeric_definitions = set(re.findall(r"(?m)^\[(\d+)\]\s+", references))
        numeric_inline = set(re.findall(r"\[(\d+)\]", report[: report.index("## References")]))
        footnote_definitions = set(re.findall(r"(?m)^\[\^([^\]]+)\]:", references))
        footnote_inline = set(re.findall(r"\[\^([^\]]+)\]", report[: report.index("## References")]))
        self.assertTrue(numeric_definitions or footnote_definitions, "references need stable citation labels")
        self.assertEqual(numeric_inline, numeric_definitions, "every numeric citation needs a readable reference")
        self.assertEqual(footnote_inline, footnote_definitions, "every footnote citation needs a readable reference")

    def test_composer_outline_is_sanitized_and_cannot_drop_verified_claims(self) -> None:
        papers, evidence, synthesis = _review_fixture()

        result = compose_verified_review(
            "A Neutral Evidence Review",
            "What can be concluded from the available evidence?",
            papers,
            evidence,
            synthesis,
            composer=InvalidOutlineComposer(),
        )

        planned_ids = [
            claim_id
            for section in result.outline.sections
            for claim_id in section.claim_ids
        ]
        self.assertEqual(
            set(planned_ids),
            {"claim-consensus", "claim-comparison", "claim-limitation"},
        )
        self.assertEqual(len(planned_ids), len(set(planned_ids)))
        self.assertNotIn("claim-does-not-exist", result.content)
        self.assertNotIn("UNSUPPORTED_CLAIM_SENTINEL", result.content)
        self.assertNotIn("CONFLICTED_CLAIM_SENTINEL", result.content)
        self.assertEqual(result.metrics["quality_status"], "limited")
        self.assertEqual(result.metrics["fully_supported_claims"], 2)
        self.assertEqual(result.metrics["partially_supported_claims"], 1)
        self.assertEqual(result.metrics["claim_coverage_rate"], 1.0)
        self.assertEqual(result.metrics["citation_integrity_rate"], 1.0)

    def test_single_cited_source_is_limited_when_multiple_evidence_sources_exist(self) -> None:
        papers, evidence, _ = _review_fixture()
        synthesis = SynthesisOutcome(
            claims=[
                _claim(
                    "claim-alpha-only",
                    "The intervention improved the shared outcome in the first setting.",
                    ClaimType.FACT,
                    VerificationStatus.SUPPORTED,
                    [_citation("cite-alpha-only", "evidence-alpha", "paper-alpha")],
                )
            ]
        )

        result = compose_verified_review(
            "A Neutral Evidence Review",
            "What can be concluded from the available evidence?",
            papers,
            evidence,
            synthesis,
            review_type="narrative",
        )

        self.assertEqual(result.metrics["reference_count"], 1)
        self.assertEqual(result.metrics["evidence_source_count"], 4)
        self.assertEqual(result.metrics["cited_source_count"], 1)
        self.assertEqual(result.metrics["evidence_source_coverage_rate"], 0.25)
        self.assertFalse(result.metrics["source_diversity_sufficient"])
        self.assertEqual(result.metrics["quality_status"], "limited")
        self.assertIn("Retrieval produced 4 candidate papers", result.content)
        self.assertIn("The body cites 1 paper", result.content)
        self.assertIn("does not meet the 2-source minimum", result.content)


if __name__ == "__main__":
    unittest.main()
