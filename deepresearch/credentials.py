"""Safe, provider-neutral API credential loading.

Configuration placeholders must never reach HTTP authorization headers.  The
helpers intentionally return an empty value for malformed credentials while
never logging or exposing the configured value itself.
"""

from __future__ import annotations

import os
import re
from typing import Literal


CredentialStatus = Literal["missing", "invalid", "configured"]
_PLACEHOLDER_VALUES = {
    "...",
    "xxx",
    "changeme",
    "pending",
    "placeholder",
    "replace_me",
    "todo",
    "your_api_key",
    "your_key_here",
}


def is_usable_credential(value: str | None) -> bool:
    candidate = str(value or "").strip()
    if not candidate or not candidate.isascii():
        return False
    if any(character.isspace() or ord(character) < 32 for character in candidate):
        return False
    normalized = re.sub(r"[^a-z0-9]+", "_", candidate.casefold()).strip("_")
    if not normalized or normalized in _PLACEHOLDER_VALUES:
        return False
    if normalized.startswith("your_") and "key" in normalized:
        return False
    return True


def api_credential(*names: str) -> str:
    """Return the first usable configured credential, or an empty string."""

    for name in names:
        value = os.getenv(name, "").strip()
        if is_usable_credential(value):
            return value
    return ""


def api_credential_status(name: str) -> CredentialStatus:
    raw = os.getenv(name, "")
    if not str(raw).strip():
        return "missing"
    return "configured" if is_usable_credential(raw) else "invalid"


__all__ = ["CredentialStatus", "api_credential", "api_credential_status", "is_usable_credential"]
