from __future__ import annotations

import unittest

from pydantic import ValidationError

from deepresearch.domain import (
    AuthorRef,
    CitationBinding,
    Claim,
    EvidenceSpan,
    PaperCandidate,
    ResearchPlan,
    ResearchScope,
    ResearchStep,
    VerificationStatus,
    canonical_paper_key,
)


class ResearchContractTests(unittest.TestCase):
    def test_scope_rejects_inverted_year_range(self) -> None:
        with self.assertRaises(ValidationError):
            ResearchScope(year_from=2025, year_to=2020)

    def test_plan_dependencies_must_reference_earlier_steps(self) -> None:
        with self.assertRaises(ValidationError):
            ResearchPlan(
                question="Compare retrieval methods",
                steps=[
                    ResearchStep(step_id="write", kind="synthesize", title="Write", depends_on=["discover"]),
                    ResearchStep(step_id="discover", kind="discover", title="Discover"),
                ],
            )


class ScholarlyIdentityTests(unittest.TestCase):
    def test_doi_is_canonical_across_provider_variants(self) -> None:
        left = PaperCandidate(
            provider="openalex",
            provider_id="W1",
            title="A Study",
            identifiers={"doi": "https://doi.org/10.1000/ABC"},
        )
        right = PaperCandidate(
            provider="semantic_scholar",
            provider_id="S1",
            title="A study.",
            identifiers={"doi": "doi:10.1000/abc"},
        )
        self.assertEqual(canonical_paper_key(left), "doi:10.1000/abc")
        self.assertEqual(canonical_paper_key(left), canonical_paper_key(right))

    def test_fingerprint_normalizes_multilingual_punctuation(self) -> None:
        left = PaperCandidate(
            provider="crossref",
            provider_id="x",
            title="Retrieval-Augmented Generation：A Survey",
            year=2024,
            authors=[AuthorRef(name="Li Ming")],
        )
        right = PaperCandidate(
            provider="web",
            provider_id="y",
            title="retrieval augmented generation: a survey",
            year=2024,
            authors=[AuthorRef(name="Li   Ming")],
        )
        self.assertEqual(left.identity_key, right.identity_key)


class EvidenceAndClaimTests(unittest.TestCase):
    def test_full_text_evidence_requires_stable_locator(self) -> None:
        with self.assertRaises(ValidationError):
            EvidenceSpan(
                evidence_id="e1",
                paper_id="p1",
                document_id="d1",
                text="A supported result.",
                is_full_text=True,
            )

    def test_supported_claim_requires_citation(self) -> None:
        with self.assertRaises(ValidationError):
            Claim(claim_id="c1", text="The method improves recall.", verification_status=VerificationStatus.SUPPORTED)

        claim = Claim(
            claim_id="c1",
            text="The method improves recall.",
            verification_status=VerificationStatus.SUPPORTED,
            citations=[CitationBinding(citation_id="cite1", evidence_id="e1", paper_id="p1", support_score=0.9)],
        )
        self.assertEqual(claim.citations[0].evidence_id, "e1")


if __name__ == "__main__":
    unittest.main()
