from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_ALIAS_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "query_aliases.yaml"


@dataclass(frozen=True)
class AliasRule:
    pattern: str
    variants: tuple[str, ...]
    alias_type: str
    source: str
    confidence: float | None = None
    notes: str | None = None


@dataclass(frozen=True)
class QueryVariant:
    text: str
    source: str
    alias_type: str | None = None
    matched_pattern: str | None = None
    confidence: float | None = None
    notes: str | None = None
    guess_type: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_text(value: str | None) -> str:
    return " ".join(str(value or "").replace('"', " ").replace("\n", " ").split())


def _normalize_match_text(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _pattern_matches(query: str, pattern: str) -> bool:
    query_terms = set(_normalize_match_text(query).split())
    query_terms |= {term[:-1] for term in list(query_terms) if len(term) > 3 and term.endswith("s")}
    pattern_terms = _normalize_match_text(pattern).split()
    return bool(pattern_terms) and all(term in query_terms for term in pattern_terms)


def _safe_alias_rule(raw: Any, index: int) -> AliasRule | None:
    if not isinstance(raw, dict):
        logger.warning("Skipping alias rule %s because it is not a mapping", index)
        return None
    pattern = _clean_text(raw.get("pattern"))
    variants = [_clean_text(item) for item in raw.get("variants") or [] if _clean_text(item)]
    alias_type = _clean_text(raw.get("alias_type"))
    source = _clean_text(raw.get("source"))
    if not pattern or not variants or not alias_type or not source:
        logger.warning("Skipping alias rule %s because required fields are missing", index)
        return None
    try:
        confidence = float(raw.get("confidence")) if raw.get("confidence") is not None else None
    except (TypeError, ValueError):
        logger.warning("Alias rule %s has invalid confidence; using null", index)
        confidence = None
    return AliasRule(
        pattern=pattern,
        variants=tuple(variants),
        alias_type=alias_type,
        source=source,
        confidence=confidence,
        notes=_clean_text(raw.get("notes")) or None,
    )


@lru_cache(maxsize=8)
def load_query_aliases(config_path: str | None = None) -> list[AliasRule]:
    path = Path(config_path or os.getenv("QUERY_ALIAS_CONFIG") or DEFAULT_ALIAS_CONFIG)
    if not path.exists():
        logger.warning("Query alias config not found: %s", path)
        return []
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        logger.warning("Failed to load query alias config %s: %s", path, exc)
        return []
    aliases = payload.get("aliases") if isinstance(payload, dict) else None
    if not isinstance(aliases, list):
        logger.warning("Query alias config %s has no aliases list", path)
        return []
    rules: list[AliasRule] = []
    for index, raw in enumerate(aliases, start=1):
        rule = _safe_alias_rule(raw, index)
        if rule:
            rules.append(rule)
    return rules


def apply_config_aliases(
    query: str,
    aliases: list[AliasRule],
    *,
    cleanup_query: str | None = None,
    include_base: bool = True,
    max_alias_variants: int = 8,
) -> list[QueryVariant]:
    variants: list[QueryVariant] = []
    seen: set[str] = set()

    def add(variant: QueryVariant) -> None:
        text = _clean_text(variant.text)
        if not text:
            return
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        variants.append(QueryVariant(text=text, source=variant.source, alias_type=variant.alias_type, matched_pattern=variant.matched_pattern, confidence=variant.confidence, notes=variant.notes))

    if include_base:
        add(QueryVariant(text=query, source="original"))
        if cleanup_query:
            add(QueryVariant(text=cleanup_query, source="cleanup"))

    added_aliases = 0
    for rule in aliases:
        if not _pattern_matches(query, rule.pattern):
            continue
        for value in rule.variants:
            if added_aliases >= max_alias_variants:
                return variants
            before = len(variants)
            add(
                QueryVariant(
                    text=value,
                    source="alias_config",
                    alias_type=rule.alias_type,
                    matched_pattern=rule.pattern,
                    confidence=rule.confidence,
                    notes=rule.notes,
                )
            )
            if len(variants) > before:
                added_aliases += 1
    return variants


def query_variants_to_dicts(variants: list[QueryVariant]) -> list[dict[str, Any]]:
    return [variant.to_dict() for variant in variants]


def build_entity_title_guess_variants(
    query: str,
    bucket_info: dict[str, Any],
    existing_variants: list[dict[str, Any]] | None = None,
    *,
    payload: dict[str, Any] | None = None,
    max_variants: int = 5,
    min_confidence: float = 0.0,
) -> list[QueryVariant]:
    """Build concrete entity/title guess variants from a constrained JSON payload.

    The generator intentionally accepts a payload instead of calling an LLM
    directly, so callers can cache and inspect model output before retrieval
    consumes it.
    """
    del bucket_info
    existing_texts = {
        _clean_text(str(item.get("text") or item.get("query") or "")).lower()
        for item in existing_variants or []
        if isinstance(item, dict)
    }
    payload = payload or {}
    try:
        confidence = float(payload.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence < min_confidence:
        return []
    reason = _clean_text(payload.get("reason")) or None
    field_map = (
        ("possible_method_names", "method_name"),
        ("possible_dataset_names", "dataset_name"),
        ("possible_benchmark_names", "benchmark_name"),
        ("possible_acronyms", "acronym"),
        ("title_like_queries", "title_like"),
        ("entity_like_queries", "entity_like"),
    )
    variants: list[QueryVariant] = []
    seen = {_clean_text(query).lower(), *existing_texts}
    generic_rejections = {
        "machine learning",
        "language models",
        "large language models",
        "natural language processing",
        "deep learning",
        "neural networks",
    }
    for field, guess_type in field_map:
        values = payload.get(field) or []
        if not isinstance(values, list):
            continue
        for value in values:
            text = _clean_text(str(value or ""))
            key = text.lower()
            if not text or key in seen or key in generic_rejections:
                continue
            if len(text.split()) > 14:
                continue
            seen.add(key)
            variants.append(
                QueryVariant(
                    text=text,
                    source="entity_title_guess",
                    guess_type=guess_type,
                    confidence=confidence,
                    reason=reason,
                )
            )
            if len(variants) >= max_variants:
                return variants
    return variants
