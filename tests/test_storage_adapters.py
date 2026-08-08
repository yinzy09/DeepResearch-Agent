from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deepresearch.storage import (
    _psycopg_postgres_url,
    _sqlalchemy_postgres_url,
    get_structured_store_engine,
    reset_storage_runtime,
)


class StorageAdapterTests(unittest.TestCase):
    def tearDown(self) -> None:
        reset_storage_runtime()

    def test_postgres_url_is_normalized_for_each_driver_contract(self) -> None:
        configured = "postgresql+psycopg://user:password@db.internal/research"
        with patch.dict(os.environ, {"DATABASE_URL": configured}, clear=False):
            self.assertEqual(_sqlalchemy_postgres_url(), configured)
            self.assertEqual(
                _psycopg_postgres_url(),
                "postgresql://user:password@db.internal/research",
            )

    def test_legacy_postgres_scheme_is_normalized_without_touching_credentials(self) -> None:
        configured = "postgres://user:p%40ss@db.internal/research?sslmode=require"
        with patch.dict(os.environ, {"DATABASE_URL": configured}, clear=False):
            self.assertEqual(
                _psycopg_postgres_url(),
                "postgresql://user:p%40ss@db.internal/research?sslmode=require",
            )

    def test_sqlite_engine_enables_wal_and_a_bounded_busy_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "structured.db"
            with patch.dict(
                os.environ,
                {
                    "STORAGE_BACKEND": "sqlite",
                    "SQLITE_STORAGE_DB_PATH": str(database_path),
                    "SQLITE_BUSY_TIMEOUT_SECONDS": "7",
                },
                clear=False,
            ):
                reset_storage_runtime()
                try:
                    engine = get_structured_store_engine()
                    with engine.connect() as connection:
                        journal_mode = connection.exec_driver_sql("PRAGMA journal_mode").scalar_one()
                        busy_timeout = connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one()

                    self.assertEqual(str(journal_mode).casefold(), "wal")
                    self.assertEqual(int(busy_timeout), 7000)
                finally:
                    reset_storage_runtime()

    def test_sqlite_wal_bootstrap_closes_its_direct_connection(self) -> None:
        created_connections: list[sqlite3.Connection] = []
        real_connect = sqlite3.connect

        def tracked_connect(*args, **kwargs):
            connection = real_connect(*args, **kwargs)
            created_connections.append(connection)
            return connection

        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "structured.db"
            with (
                patch.dict(
                    os.environ,
                    {
                        "STORAGE_BACKEND": "sqlite",
                        "SQLITE_STORAGE_DB_PATH": str(database_path),
                    },
                    clear=False,
                ),
                patch("deepresearch.storage.sqlite3.connect", side_effect=tracked_connect),
            ):
                reset_storage_runtime()
                try:
                    get_structured_store_engine()
                finally:
                    reset_storage_runtime()

            self.assertEqual(len(created_connections), 1)
            with self.assertRaises(sqlite3.ProgrammingError):
                created_connections[0].execute("SELECT 1")


if __name__ == "__main__":
    unittest.main()
