"""Documents and location-preserving evidence spans."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class DocumentKind(str, Enum):
    PDF = "pdf"
    HTML = "html"
    XML = "xml"
    ABSTRACT = "abstract"
    METADATA = "metadata"


class SourceDocument(BaseModel):
    document_id: str = Field(min_length=1, max_length=100)
    paper_id: str = Field(min_length=1, max_length=100)
    kind: DocumentKind
    source_url: str | None = None
    local_uri: str | None = None
    content_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    license_name: str | None = Field(default=None, max_length=200)
    access_status: str = Field(default="unknown", max_length=80)
    parser_name: str | None = Field(default=None, max_length=100)
    parser_version: str | None = Field(default=None, max_length=100)
    page_count: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceSpan(BaseModel):
    evidence_id: str = Field(min_length=1, max_length=100)
    paper_id: str = Field(min_length=1, max_length=100)
    document_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=30000)
    page_number: int | None = Field(default=None, ge=1)
    section_name: str | None = Field(default=None, max_length=500)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    source_url: str | None = None
    extraction_method: str = Field(default="text", max_length=100)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    is_full_text: bool = False
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_locator(self) -> "EvidenceSpan":
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must be provided together")
        if self.char_start is not None and self.char_end is not None and self.char_start >= self.char_end:
            raise ValueError("char_start must be less than char_end")
        if self.is_full_text and self.page_number is None and self.char_start is None:
            raise ValueError("full-text evidence requires a page number or character offsets")
        return self
