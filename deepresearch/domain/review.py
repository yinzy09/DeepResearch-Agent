"""Claim-first synthesis and verification contracts."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class ClaimType(str, Enum):
    FACT = "fact"
    COMPARISON = "comparison"
    INFERENCE = "inference"
    LIMITATION = "limitation"
    CONSENSUS = "consensus"
    DISAGREEMENT = "disagreement"


class ClaimStrength(str, Enum):
    DIRECT = "direct"
    SYNTHESIZED = "synthesized"
    TENTATIVE = "tentative"


class VerificationStatus(str, Enum):
    PENDING = "pending"
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONFLICTED = "conflicted"


class CitationBinding(BaseModel):
    citation_id: str = Field(min_length=1, max_length=100)
    evidence_id: str = Field(min_length=1, max_length=100)
    paper_id: str = Field(min_length=1, max_length=100)
    support_score: float = Field(default=0.0, ge=0.0, le=1.0)
    relation: str = Field(default="supports", pattern=r"^(supports|qualifies|contradicts)$")


class Claim(BaseModel):
    claim_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=8000)
    claim_type: ClaimType = ClaimType.FACT
    strength: ClaimStrength = ClaimStrength.DIRECT
    citations: list[CitationBinding] = Field(default_factory=list, max_length=100)
    verification_status: VerificationStatus = VerificationStatus.PENDING
    verification_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def verified_claims_need_evidence(self) -> "Claim":
        if self.verification_status in {
            VerificationStatus.SUPPORTED,
            VerificationStatus.PARTIALLY_SUPPORTED,
            VerificationStatus.CONFLICTED,
        } and not self.citations:
            raise ValueError("a verified claim must contain at least one citation binding")
        return self


class EvidenceMatrixRow(BaseModel):
    row_id: str = Field(min_length=1, max_length=100)
    subquestion: str = Field(min_length=1, max_length=4000)
    paper_id: str = Field(min_length=1, max_length=100)
    evidence_ids: list[str] = Field(default_factory=list)
    method: str | None = None
    population_or_dataset: str | None = None
    finding: str | None = None
    limitation: str | None = None
    quality_score: float = Field(default=0.5, ge=0.0, le=1.0)


class ReportDraft(BaseModel):
    report_id: str = Field(min_length=1, max_length=100)
    project_id: str = Field(min_length=1, max_length=100)
    run_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=1000)
    abstract: str = ""
    sections: list[str] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    bibliography_paper_ids: list[str] = Field(default_factory=list)
    verification_status: VerificationStatus = VerificationStatus.PENDING
    warnings: list[str] = Field(default_factory=list)
