"""Provider-neutral scholarly records and identity rules."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


_SPACE_RE = re.compile(r"\s+")
_TITLE_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_IDENTIFIER_KEYS = ("doi", "arxiv", "openalex", "semantic_scholar", "pmid", "pmcid")


class AuthorRef(BaseModel):
    name: str = Field(min_length=1, max_length=500)
    orcid: str | None = Field(default=None, max_length=50)
    affiliations: list[str] = Field(default_factory=list, max_length=30)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        return _SPACE_RE.sub(" ", value).strip()


class DiscoveryQuery(BaseModel):
    query_text: str = Field(min_length=1, max_length=8000)
    topic: str | None = Field(default=None, max_length=2000)
    paper_title: str | None = Field(default=None, max_length=4000)
    author: str | None = Field(default=None, max_length=500)
    organization: str | None = Field(default=None, max_length=1000)
    year_from: int | None = Field(default=None, ge=1400, le=2200)
    year_to: int | None = Field(default=None, ge=1400, le=2200)
    categories: list[str] = Field(default_factory=list, max_length=50)
    max_results: int = Field(default=20, ge=1, le=200)
    include_preprints: bool = True
    providers: list[str] = Field(default_factory=list, max_length=30)
    languages: list[str] = Field(default_factory=list, max_length=20)
    inclusion_criteria: list[str] = Field(default_factory=list, max_length=30)
    exclusion_criteria: list[str] = Field(default_factory=list, max_length=30)
    max_query_variants: int = Field(default=3, ge=1, le=5)
    allow_llm_query_planning: bool = True
    sort_mode: Literal["relevance", "relevance_then_recency", "recency"] = "relevance"

    @model_validator(mode="after")
    def validate_years(self) -> "DiscoveryQuery":
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from must be less than or equal to year_to")
        return self

    @property
    def bibliographic_query(self) -> str:
        if self.paper_title:
            return self.paper_title.strip()
        parts = [self.topic, self.author, self.organization]
        compact = " ".join(str(part).strip() for part in parts if str(part or "").strip())
        return compact or self.query_text.strip()


class PaperCandidate(BaseModel):
    provider: str = Field(min_length=1, max_length=80)
    provider_id: str = Field(min_length=1, max_length=500)
    title: str = Field(min_length=1, max_length=4000)
    abstract: str = ""
    year: int | None = Field(default=None, ge=1400, le=2200)
    language: str | None = Field(default=None, max_length=30)
    authors: list[AuthorRef] = Field(default_factory=list, max_length=500)
    venue: str | None = Field(default=None, max_length=1000)
    identifiers: dict[str, str] = Field(default_factory=dict)
    source_url: str | None = None
    pdf_url: str | None = None
    citation_count: int | None = Field(default=None, ge=0)
    categories: list[str] = Field(default_factory=list, max_length=100)
    is_open_access: bool | None = None
    source_rank: int | None = Field(default=None, ge=1)
    retrieval_score: float = 0.0
    source_query: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title", "abstract")
    @classmethod
    def normalize_text_spacing(cls, value: str) -> str:
        return _SPACE_RE.sub(" ", str(value or "")).strip()

    @field_validator("identifiers", mode="before")
    @classmethod
    def normalize_identifiers(cls, value: dict[str, str]) -> dict[str, str]:
        normalized: dict[str, str] = {}
        for raw_key, raw_value in (value or {}).items():
            key = str(raw_key or "").strip().lower()
            identifier = str(raw_value or "").strip()
            if key in _IDENTIFIER_KEYS and identifier:
                normalized[key] = _normalize_identifier(key, identifier)
        return normalized

    @model_validator(mode="after")
    def ensure_provider_identifier(self) -> "PaperCandidate":
        if self.provider.lower() in _IDENTIFIER_KEYS and self.provider.lower() not in self.identifiers:
            self.identifiers[self.provider.lower()] = _normalize_identifier(self.provider.lower(), self.provider_id)
        return self

    @property
    def identity_key(self) -> str:
        return canonical_paper_key(self)


class PaperRecord(PaperCandidate):
    paper_id: str = Field(min_length=1, max_length=100)
    canonical_key: str = Field(min_length=1, max_length=300)
    merged_providers: list[str] = Field(default_factory=list)
    relevance_score: float = 0.0
    inclusion_status: str = "candidate"
    inclusion_reason: str | None = None


class ProviderSearchResult(BaseModel):
    provider: str
    candidates: list[PaperCandidate] = Field(default_factory=list)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    query_trace: list[str] = Field(default_factory=list)
    skipped_invalid_items: int = Field(default=0, ge=0)
    route_errors: dict[str, str] = Field(default_factory=dict)
    error_type: str | None = None
    error_message: str | None = None


def canonical_paper_key(paper: PaperCandidate) -> str:
    for key in _IDENTIFIER_KEYS:
        identifier = paper.identifiers.get(key)
        if identifier:
            return f"{key}:{identifier}"
    normalized_title = normalize_title(paper.title)
    first_author = normalize_person_name(paper.authors[0].name) if paper.authors else ""
    fingerprint = f"{normalized_title}|{paper.year or ''}|{first_author}"
    return "fingerprint:" + hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()


def normalize_title(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    normalized = _TITLE_PUNCT_RE.sub(" ", normalized)
    return _SPACE_RE.sub(" ", normalized).strip()


def normalize_person_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return _SPACE_RE.sub(" ", normalized).strip(" ,.;")


def _normalize_identifier(kind: str, value: str) -> str:
    identifier = unicodedata.normalize("NFKC", value).strip()
    if kind == "doi":
        identifier = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", identifier, flags=re.IGNORECASE)
    elif kind == "arxiv":
        identifier = re.sub(r"^(?:https?://arxiv\.org/(?:abs|pdf)/|arxiv:\s*)", "", identifier, flags=re.IGNORECASE)
        identifier = identifier.removesuffix(".pdf")
    return identifier.casefold()
