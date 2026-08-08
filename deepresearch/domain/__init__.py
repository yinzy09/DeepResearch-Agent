"""Stable domain contracts for the project-oriented research pipeline."""

from .evidence import DocumentKind, EvidenceSpan, SourceDocument
from .research import (
    ResearchBudget,
    ResearchPlan,
    ResearchScope,
    ResearchStep,
    ReviewType,
    RunMetrics,
    RunStatus,
)
from .review import (
    CitationBinding,
    Claim,
    ClaimStrength,
    ClaimType,
    EvidenceMatrixRow,
    ReportDraft,
    VerificationStatus,
)
from .scholarly import (
    AuthorRef,
    DiscoveryQuery,
    PaperCandidate,
    PaperRecord,
    ProviderSearchResult,
    canonical_paper_key,
)

__all__ = [
    "AuthorRef",
    "CitationBinding",
    "Claim",
    "ClaimStrength",
    "ClaimType",
    "DocumentKind",
    "DiscoveryQuery",
    "EvidenceMatrixRow",
    "EvidenceSpan",
    "PaperCandidate",
    "PaperRecord",
    "ProviderSearchResult",
    "ReportDraft",
    "ResearchBudget",
    "ResearchPlan",
    "ResearchScope",
    "ResearchStep",
    "ReviewType",
    "RunMetrics",
    "RunStatus",
    "SourceDocument",
    "VerificationStatus",
    "canonical_paper_key",
]
