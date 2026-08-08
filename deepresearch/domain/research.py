"""Research-project and durable-run contracts."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ReviewType(str, Enum):
    NARRATIVE = "narrative"
    SYSTEMATIC = "systematic"
    SCOPING = "scoping"
    METHOD = "method"
    COMPARATIVE = "comparative"


class RunStatus(str, Enum):
    QUEUED = "queued"
    CLARIFYING = "clarifying"
    PLANNING = "planning"
    AWAITING_PLAN_APPROVAL = "awaiting_plan_approval"
    DISCOVERING = "discovering"
    SCREENING = "screening"
    INGESTING = "ingesting"
    EXTRACTING = "extracting"
    SYNTHESIZING = "synthesizing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {self.COMPLETED, self.FAILED, self.CANCELLED}


class ResearchBudget(BaseModel):
    """Hard execution ceilings; limits are category-neutral and user controlled."""

    max_wall_seconds: int = Field(default=900, ge=30, le=86400)
    max_papers: int = Field(default=50, ge=1, le=500)
    max_documents: int = Field(default=20, ge=0, le=200)
    max_document_bytes: int = Field(default=50 * 1024 * 1024, ge=1024, le=1024 * 1024 * 1024)
    max_query_variants: int = Field(default=3, ge=1, le=5)
    max_llm_calls: int = Field(default=4, ge=0, le=100)
    max_citation_candidates: int = Field(default=50, ge=0, le=500)


class ResearchScope(BaseModel):
    """User-controlled boundaries; no topic-specific behavior belongs here."""

    review_type: ReviewType = ReviewType.NARRATIVE
    year_from: int | None = Field(default=None, ge=1800, le=2200)
    year_to: int | None = Field(default=None, ge=1800, le=2200)
    languages: list[str] = Field(default_factory=list, max_length=20)
    source_names: list[str] = Field(default_factory=list, max_length=30)
    include_preprints: bool = True
    require_full_text: bool = False
    citation_expansion_depth: int = Field(default=0, ge=0, le=2)
    max_papers: int = Field(default=20, ge=1, le=200)
    inclusion_criteria: list[str] = Field(default_factory=list, max_length=30)
    exclusion_criteria: list[str] = Field(default_factory=list, max_length=30)
    output_format: Literal["markdown", "json", "docx", "pdf"] = "markdown"
    metadata: dict[str, Any] = Field(default_factory=dict)
    budget: ResearchBudget = Field(default_factory=ResearchBudget)

    @model_validator(mode="after")
    def validate_year_range(self) -> "ResearchScope":
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from must be less than or equal to year_to")
        self.languages = _unique_clean(self.languages)
        self.source_names = _unique_clean(self.source_names)
        self.inclusion_criteria = _unique_clean(self.inclusion_criteria)
        self.exclusion_criteria = _unique_clean(self.exclusion_criteria)
        return self


class ResearchStep(BaseModel):
    step_id: str = Field(min_length=1, max_length=80)
    kind: Literal[
        "clarify",
        "discover",
        "screen",
        "expand_citations",
        "ingest",
        "extract_evidence",
        "build_matrix",
        "synthesize",
        "verify",
        "export",
    ]
    title: str = Field(min_length=1, max_length=240)
    description: str = Field(default="", max_length=2000)
    depends_on: list[str] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    max_attempts: int = Field(default=3, ge=1, le=10)


class ResearchPlan(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    scope: ResearchScope = Field(default_factory=ResearchScope)
    version: int = Field(default=1, ge=1)
    steps: list[ResearchStep] = Field(min_length=1, max_length=50)
    approved: bool = False

    @model_validator(mode="after")
    def validate_dependency_graph(self) -> "ResearchPlan":
        step_ids = [step.step_id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("research plan step_id values must be unique")
        known: set[str] = set()
        for step in self.steps:
            unknown = set(step.depends_on) - known
            if unknown:
                raise ValueError(f"step {step.step_id} has unknown or forward dependencies: {sorted(unknown)}")
            known.add(step.step_id)
        return self


class RunMetrics(BaseModel):
    total_seconds: float = Field(default=0.0, ge=0.0)
    model_seconds: float = Field(default=0.0, ge=0.0)
    connector_seconds: float = Field(default=0.0, ge=0.0)
    papers_discovered: int = Field(default=0, ge=0)
    papers_included: int = Field(default=0, ge=0)
    documents_ingested: int = Field(default=0, ge=0)
    evidence_spans: int = Field(default=0, ge=0)
    claims_total: int = Field(default=0, ge=0)
    claims_supported: int = Field(default=0, ge=0)
    claims_unsupported: int = Field(default=0, ge=0)
    claims_conflicted: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    connector_errors: dict[str, int] = Field(default_factory=dict)


def _unique_clean(values: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = str(value or "").strip()
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            output.append(cleaned)
    return output
