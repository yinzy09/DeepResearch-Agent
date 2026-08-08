"""Typed scholarly-source connectors."""

from .arxiv_connector import ArxivConnector
from .base import ScholarlyConnector
from .crossref import CrossrefConnector
from .openalex import OpenAlexConnector
from .semantic_scholar import SemanticScholarConnector

__all__ = [
    "ArxivConnector",
    "CrossrefConnector",
    "OpenAlexConnector",
    "ScholarlyConnector",
    "SemanticScholarConnector",
]
