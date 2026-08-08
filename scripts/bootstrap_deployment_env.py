"""Prepare local deployment-only secrets without printing their values."""

from __future__ import annotations

import argparse
import os
import re
import secrets
import string
import tempfile
from pathlib import Path


PASSWORD_KEY = "POSTGRES_PASSWORD"
PASSWORD_PATTERN = re.compile(r"^POSTGRES_PASSWORD=(.*)$", re.MULTILINE)
PASSWORD_ALPHABET = string.ascii_letters + string.digits + "._~-"
MIN_PASSWORD_LENGTH = 32


def password_is_strong(value: str) -> bool:
    return (
        len(value) >= MIN_PASSWORD_LENGTH
        and all(character in PASSWORD_ALPHABET for character in value)
        and len(set(value)) >= 12
    )


def read_password(env_text: str) -> str | None:
    matches = PASSWORD_PATTERN.findall(env_text)
    return matches[-1].strip() if matches else None


def generate_password(length: int = 48) -> str:
    return "".join(secrets.choice(PASSWORD_ALPHABET) for _ in range(length))


def update_password(env_path: Path, *, force: bool = False) -> str:
    env_text = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    current = read_password(env_text)
    if not force and current is not None and password_is_strong(current):
        return "already-strong"

    replacement = f"{PASSWORD_KEY}={generate_password()}"
    if PASSWORD_PATTERN.search(env_text):
        updated = PASSWORD_PATTERN.sub(replacement, env_text)
    else:
        separator = "" if not env_text or env_text.endswith(("\n", "\r")) else os.linesep
        updated = f"{env_text}{separator}{replacement}{os.linesep}"

    env_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=env_path.parent,
        delete=False,
        newline="",
    ) as handle:
        handle.write(updated)
        temporary_path = Path(handle.name)
    os.replace(temporary_path, env_path)
    if os.name != "nt":
        env_path.chmod(0o600)
    return "rotated"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    if arguments.check:
        if not arguments.env_file.exists():
            print(f"{PASSWORD_KEY}=missing")
            return 1
        password = read_password(arguments.env_file.read_text(encoding="utf-8"))
        status = "strong" if password is not None and password_is_strong(password) else "weak"
        print(f"{PASSWORD_KEY}={status}")
        return 0 if status == "strong" else 1

    status = update_password(arguments.env_file, force=arguments.force)
    print(f"{PASSWORD_KEY}={status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
