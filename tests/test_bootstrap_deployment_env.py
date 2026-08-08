from pathlib import Path

from scripts.bootstrap_deployment_env import (
    MIN_PASSWORD_LENGTH,
    password_is_strong,
    read_password,
    update_password,
)


def test_password_policy_rejects_short_or_unsafe_values() -> None:
    assert not password_is_strong("short")
    assert not password_is_strong("a" * MIN_PASSWORD_LENGTH)
    assert not password_is_strong("unsafe/password with spaces" * 2)


def test_update_password_preserves_other_environment_values(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=keep-me\nPOSTGRES_PASSWORD=weak\n", encoding="utf-8")

    assert update_password(env_path) == "rotated"

    updated = env_path.read_text(encoding="utf-8")
    password = read_password(updated)
    assert "OPENAI_API_KEY=keep-me" in updated
    assert "POSTGRES_PASSWORD=weak" not in updated
    assert password is not None and password_is_strong(password)


def test_update_password_is_idempotent_for_strong_values(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    strong = "Abcdefghijklmnopqrstuvwxyz0123456789._~-"
    env_path.write_text(f"POSTGRES_PASSWORD={strong}\n", encoding="utf-8")

    assert update_password(env_path) == "already-strong"
    assert read_password(env_path.read_text(encoding="utf-8")) == strong
