from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import inspect, text

from deepresearch.migrations import run_migrations, validate_schema
from deepresearch.storage import get_structured_store_engine, reset_storage_runtime


class MigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_backend = os.environ.get("STORAGE_BACKEND")
        self.previous_path = os.environ.get("SQLITE_STORAGE_DB_PATH")
        self.previous_legacy_index = os.environ.get("LEGACY_HYBRID_INDEX_PATH")
        os.environ["STORAGE_BACKEND"] = "sqlite"
        os.environ["SQLITE_STORAGE_DB_PATH"] = os.path.join(self.temp_dir.name, "migrations.db")
        os.environ["LEGACY_HYBRID_INDEX_PATH"] = os.path.join(self.temp_dir.name, "missing.jsonl")
        reset_storage_runtime()

    def tearDown(self) -> None:
        reset_storage_runtime()
        for name, previous in (
            ("STORAGE_BACKEND", self.previous_backend),
            ("SQLITE_STORAGE_DB_PATH", self.previous_path),
            ("LEGACY_HYBRID_INDEX_PATH", self.previous_legacy_index),
        ):
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous
        self.temp_dir.cleanup()

    def test_versioned_migration_is_idempotent_and_validates_contract(self) -> None:
        before = validate_schema()
        self.assertFalse(before["passed"])
        self.assertEqual(
            before["pending_versions"],
            ["20260720_001", "20260720_002", "20260730_003", "20260730_004", "20260730_005"],
        )
        self.assertNotIn("app_schema_migrations", inspect(get_structured_store_engine()).get_table_names())

        with ThreadPoolExecutor(max_workers=2) as executor:
            concurrent = list(executor.map(lambda _: run_migrations(), range(2)))
        second = run_migrations()
        self.assertTrue(all(report["passed"] for report in concurrent))
        self.assertTrue(second["passed"])
        self.assertEqual(
            second["applied_versions"],
            ["20260720_001", "20260720_002", "20260730_003", "20260730_004", "20260730_005"],
        )
        with get_structured_store_engine().connect() as connection:
            count = connection.execute(text("SELECT count(*) FROM app_schema_migrations")).scalar_one()
        self.assertEqual(count, 5)


if __name__ == "__main__":
    unittest.main()
