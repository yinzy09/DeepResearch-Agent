import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ORGANIZATION_CONFIG = ROOT_DIR / "configs" / "organizations.json"
DEFAULT_DOMAIN_PROFILE_CONFIG = ROOT_DIR / "configs" / "domain_profiles.json"

FALLBACK_ORGANIZATIONS: tuple[dict[str, Any], ...] = (
    {
        "canonical": "MIT",
        "aliases": ["MIT", "Massachusetts Institute of Technology"],
        "openalex_ids": ["I63966007"],
    },
    {
        "canonical": "CMU",
        "aliases": ["CMU", "Carnegie Mellon University"],
        "openalex_ids": ["I74973139"],
    },
    {
        "canonical": "Stanford",
        "aliases": ["Stanford", "Stanford University"],
        "openalex_ids": ["I97018004"],
    },
    {
        "canonical": "Tsinghua University",
        "aliases": ["Tsinghua University", "清华大学", "清华"],
        "openalex_ids": ["I99065089"],
    },
    {
        "canonical": "Peking University",
        "aliases": ["Peking University", "北京大学", "北大"],
        "openalex_ids": ["I20231570"],
    },
    {
        "canonical": "USTC",
        "aliases": ["USTC", "University of Science and Technology of China", "中国科学技术大学", "中科大"],
        "openalex_ids": ["I126520041"],
    },
    {
        "canonical": "ByteDance",
        "aliases": ["ByteDance", "Bytedance", "字节跳动", "字节"],
        "openalex_ids": ["I4405256866"],
    },
)

FALLBACK_DOMAIN_PROFILES: dict[str, dict[str, Any]] = {
    "ai_agents": {
        "canonical_topic": "AI agents",
        "default_category": "cs.AI",
        "markers": [" agent", "agents", "agentic", "智能体"],
        "negative_markers": [
            "anticancer",
            "drug",
            "drugs",
            "chemical",
            "chemotherapy",
            "hepatitis",
            "virus",
            "bacteria",
            "药物",
            "抗癌",
            "病毒",
            "细菌",
        ],
        "recent_markers": ["latest", "recent", "newest", "最新", "最近"],
        "generic_topics": ["agent", "agents", "ai agent", "ai agents", "智能体"],
        "prefix_when_missing": ["agent"],
        "prefix_exclusions": ["ai", "multi-agent"],
        "topic_prefix": "AI",
        "query_variants": ["AI agents", "LLM agents", "autonomous agents", "multi-agent systems"],
    }
}


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _clean_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [str(value).strip() for value in values if str(value or "").strip()]


@lru_cache(maxsize=1)
def organization_records() -> tuple[dict[str, Any], ...]:
    path = Path(os.getenv("ORGANIZATION_CONFIG", str(DEFAULT_ORGANIZATION_CONFIG)))
    payload = _load_json(path)
    raw_records = payload.get("organizations") if isinstance(payload, dict) else None
    if not isinstance(raw_records, list):
        return FALLBACK_ORGANIZATIONS

    records: list[dict[str, Any]] = []
    for item in raw_records:
        if not isinstance(item, dict):
            continue
        canonical = str(item.get("canonical") or "").strip()
        aliases = _clean_list(item.get("aliases"))
        if not canonical:
            continue
        aliases = list(dict.fromkeys([canonical, *aliases]))
        records.append(
            {
                "canonical": canonical,
                "aliases": aliases,
                "openalex_ids": _clean_list(item.get("openalex_ids")),
            }
        )
    return tuple(records) if records else FALLBACK_ORGANIZATIONS


def organization_aliases(organization: str | None) -> list[str]:
    text = str(organization or "").strip()
    if not text:
        return []
    lowered = text.lower()
    aliases = [text]
    for record in organization_records():
        record_aliases = [str(alias) for alias in record.get("aliases", [])]
        if lowered == str(record.get("canonical", "")).lower() or any(lowered == alias.lower() for alias in record_aliases):
            aliases.extend(record_aliases)
            break
    return [alias for alias in dict.fromkeys(aliases) if alias]


def match_known_organization(text: str | None) -> str | None:
    haystack = str(text or "")
    lowered = haystack.lower()
    for record in organization_records():
        canonical = str(record.get("canonical") or "").strip()
        for alias in sorted(record.get("aliases", []), key=lambda value: len(str(value)), reverse=True):
            alias_text = str(alias or "").strip()
            if not alias_text:
                continue
            if alias_text.isascii():
                pattern = rf"\b{re.escape(alias_text)}\b"
                if re.search(pattern, lowered if alias_text.islower() else haystack, re.IGNORECASE):
                    return canonical
            elif alias_text in haystack:
                return canonical
    return None


def openalex_institution_ids(organization: str | None) -> list[str]:
    text = str(organization or "").strip()
    if not text:
        return []
    lowered = text.lower()
    for record in organization_records():
        aliases = [str(alias) for alias in record.get("aliases", [])]
        if lowered == str(record.get("canonical", "")).lower() or any(lowered == alias.lower() for alias in aliases):
            return _clean_list(record.get("openalex_ids"))
    return []


def remove_known_organization_terms(text: str | None) -> str:
    cleaned = str(text or "")
    if not cleaned:
        return ""
    aliases = [
        alias
        for record in organization_records()
        for alias in record.get("aliases", [])
        if str(alias or "").strip()
    ]
    for alias in sorted(set(aliases), key=len, reverse=True):
        if str(alias).isascii():
            cleaned = re.sub(rf"\b{re.escape(str(alias))}\b", " ", cleaned, flags=re.IGNORECASE)
        else:
            cleaned = cleaned.replace(str(alias), " ")
    return re.sub(r"\s+", " ", cleaned).strip()


@lru_cache(maxsize=1)
def domain_profiles() -> dict[str, dict[str, Any]]:
    path = Path(os.getenv("DOMAIN_PROFILE_CONFIG", str(DEFAULT_DOMAIN_PROFILE_CONFIG)))
    payload = _load_json(path)
    profiles = payload.get("profiles") if isinstance(payload, dict) else None
    if not isinstance(profiles, dict):
        return FALLBACK_DOMAIN_PROFILES
    normalized: dict[str, dict[str, Any]] = {}
    for name, profile in profiles.items():
        if not isinstance(profile, dict):
            continue
        normalized[str(name)] = {
            "canonical_topic": str(profile.get("canonical_topic") or "").strip(),
            "default_category": str(profile.get("default_category") or "").strip(),
            "markers": _clean_list(profile.get("markers")),
            "negative_markers": _clean_list(profile.get("negative_markers")),
            "recent_markers": _clean_list(profile.get("recent_markers")),
            "generic_topics": [item.lower() for item in _clean_list(profile.get("generic_topics"))],
            "prefix_when_missing": [item.lower() for item in _clean_list(profile.get("prefix_when_missing"))],
            "prefix_exclusions": [item.lower() for item in _clean_list(profile.get("prefix_exclusions"))],
            "topic_prefix": str(profile.get("topic_prefix") or "").strip(),
            "query_variants": _clean_list(profile.get("query_variants")),
        }
    return normalized or FALLBACK_DOMAIN_PROFILES


def domain_profile(name: str) -> dict[str, Any]:
    return domain_profiles().get(name, FALLBACK_DOMAIN_PROFILES.get(name, {}))


def _text_contains_marker(text: str, marker: str) -> bool:
    lowered_text = str(text or "").lower()
    lowered_marker = str(marker or "").strip().lower()
    if not lowered_marker:
        return False
    if not lowered_marker.isascii():
        return lowered_marker in lowered_text
    if " " in lowered_marker or "." in lowered_marker or "-" in lowered_marker:
        return lowered_marker in lowered_text
    return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(lowered_marker)}(?![A-Za-z0-9])", lowered_text))


def match_domain_profile(query: str | None, topic: str | None = None) -> tuple[str, dict[str, Any]] | None:
    combined = f"{query or ''} {topic or ''}".strip()
    if not combined:
        return None
    for name, profile in domain_profiles().items():
        markers = _clean_list(profile.get("markers"))
        if markers and not any(_text_contains_marker(combined, marker) for marker in markers):
            continue
        negative_markers = _clean_list(profile.get("negative_markers"))
        if any(_text_contains_marker(combined, marker) for marker in negative_markers):
            continue
        return name, profile
    return None


def normalize_domain_topic(profile: dict[str, Any], topic: str | None, query: str | None = None) -> str | None:
    canonical_topic = str(profile.get("canonical_topic") or "").strip()
    cleaned_topic = str(topic or "").strip()
    lowered_topic = cleaned_topic.lower()
    lowered_query = str(query or "").strip().lower()

    if any(marker.lower() in lowered_query for marker in _clean_list(profile.get("recent_markers"))):
        return canonical_topic or cleaned_topic or None
    if not cleaned_topic or lowered_topic in set(profile.get("generic_topics") or []):
        return canonical_topic or cleaned_topic or None

    prefix_markers = set(profile.get("prefix_when_missing") or [])
    prefix_exclusions = set(profile.get("prefix_exclusions") or [])
    topic_prefix = str(profile.get("topic_prefix") or "").strip()
    if (
        topic_prefix
        and any(marker in lowered_topic for marker in prefix_markers)
        and not any(marker in lowered_topic for marker in prefix_exclusions)
    ):
        return f"{topic_prefix} {cleaned_topic}".strip()
    return cleaned_topic or canonical_topic or None


def domain_query_variants(query: str | None, topic: str | None = None) -> list[str]:
    matched = match_domain_profile(query, topic)
    if not matched:
        return []
    _, profile = matched
    return _clean_list(profile.get("query_variants"))
