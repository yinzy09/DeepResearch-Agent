from __future__ import annotations

import os
import tempfile
import unittest

from sqlalchemy import text

from deepresearch.storage import (
    create_user,
    create_user_session,
    delete_user_session,
    ensure_structured_storage_ready,
    get_active_session,
    get_structured_store_engine,
    now_utc_timestamp,
    reset_storage_runtime,
    touch_user_session,
    utc_timestamp_after_hours,
)


class SessionSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_backend = os.environ.get("STORAGE_BACKEND")
        self.previous_path = os.environ.get("SQLITE_STORAGE_DB_PATH")
        os.environ["STORAGE_BACKEND"] = "sqlite"
        os.environ["SQLITE_STORAGE_DB_PATH"] = os.path.join(self.temp_dir.name, "sessions.db")
        reset_storage_runtime()

    def tearDown(self) -> None:
        reset_storage_runtime()
        if self.previous_backend is None:
            os.environ.pop("STORAGE_BACKEND", None)
        else:
            os.environ["STORAGE_BACKEND"] = self.previous_backend
        if self.previous_path is None:
            os.environ.pop("SQLITE_STORAGE_DB_PATH", None)
        else:
            os.environ["SQLITE_STORAGE_DB_PATH"] = self.previous_path
        self.temp_dir.cleanup()

    def test_new_bearer_token_is_never_stored_in_replayable_form(self) -> None:
        user = create_user("session-user", "password-hash")
        session = create_user_session(user["user_id"])
        token = session["session_id"]
        with get_structured_store_engine().connect() as connection:
            stored = str(connection.execute(text("SELECT session_id FROM user_sessions")).scalar_one())
        self.assertTrue(token.startswith("ses_"))
        self.assertTrue(stored.startswith("sha256:"))
        self.assertNotEqual(stored, token)
        self.assertIsNotNone(get_active_session(token))
        touch_user_session(token)
        delete_user_session(token)
        self.assertIsNone(get_active_session(token))

    def test_legacy_plaintext_session_is_hashed_without_invalidating_client_token(self) -> None:
        user = create_user("legacy-session-user", "password-hash")
        token = "ses_legacy-high-entropy-client-token"
        with get_structured_store_engine().begin() as connection:
            connection.execute(
                text(
                    """INSERT INTO user_sessions(session_id, user_id, created_at, expires_at, last_seen_at)
                       VALUES (:session_id, :user_id, :created_at, :expires_at, :last_seen_at)"""
                ),
                {
                    "session_id": token,
                    "user_id": user["user_id"],
                    "created_at": now_utc_timestamp(),
                    "expires_at": utc_timestamp_after_hours(1),
                    "last_seen_at": now_utc_timestamp(),
                },
            )
        reset_storage_runtime()
        ensure_structured_storage_ready()

        with get_structured_store_engine().connect() as connection:
            stored = str(connection.execute(text("SELECT session_id FROM user_sessions")).scalar_one())
        self.assertTrue(stored.startswith("sha256:"))
        self.assertNotEqual(stored, token)
        self.assertIsNotNone(get_active_session(token))


if __name__ == "__main__":
    unittest.main()
