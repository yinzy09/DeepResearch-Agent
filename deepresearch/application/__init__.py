"""Application services that coordinate domain objects and infrastructure."""

from .citation_expansion import CitationExpansionOutcome, CitationExpansionService

__all__ = ["CitationExpansionOutcome", "CitationExpansionService"]
