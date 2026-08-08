"""Serialized, versioned schema migration entrypoint for production startup."""

from __future__ import annotations

import argparse
import json
import threading
from dataclasses import dataclass
from typing import Callable

from sqlalchemy import inspect, text

from .research_projects import ensure_research_project_storage_ready
from .storage import (
    _migrate_plaintext_session_ids,
    ensure_structured_storage_ready,
    get_storage_backend,
    get_structured_store_engine,
    now_utc_timestamp,
)


MIGRATION_LOCK_ID = 2_026_072_001
MIGRATION_PROCESS_LOCK = threading.Lock()
REQUIRED_TABLE_COLUMNS = {
    "users": {"user_id", "username", "password_hash"},
    "user_profiles": {
        "user_id",
        "profile_json",
        "memory_enabled",
        "cross_thread_enabled",
        "auto_memory_enabled",
    },
    "chat_threads": {"thread_id", "user_id", "title"},
    "chat_messages": {"message_id", "thread_id", "user_id", "role", "content"},
    "turn_memories": {
        "memory_id",
        "user_id",
        "thread_id",
        "memory_scope",
        "is_pinned",
        "updated_at",
        "deleted_at",
    },
    "research_projects": {"project_id", "user_id", "scope"},
    "chat_research_contexts": {"thread_id", "user_id", "project_id"},
    "chat_research_turns": {
        "turn_id",
        "client_turn_id",
        "thread_id",
        "user_id",
        "project_id",
        "run_id",
        "assistant_message_id",
        "delivery_status",
    },
    "research_runs": {"run_id", "status", "scope", "row_version", "worker_id", "heartbeat_at"},
    "research_run_steps": {"run_id", "step_id", "status", "attempt"},
    "research_papers": {"paper_id", "project_id", "run_id", "canonical_key"},
    "source_documents": {"document_id", "paper_id", "content_sha256"},
    "evidence_spans": {"evidence_id", "paper_id", "document_id", "page_number", "char_start"},
    "research_claims": {"claim_id", "verification_status"},
    "claim_citations": {"citation_id", "claim_id", "evidence_id"},
    "research_reports": {"report_id", "run_id", "version_no", "report_kind"},
    "hybrid_chunks": {"chunk_id", "page_content", "embedding"},
}


@dataclass(frozen=True)
class Migration:
    version: str
    description: str
    apply: Callable[[], None]


def _apply_v2_schema() -> None:
    ensure_structured_storage_ready()
    ensure_research_project_storage_ready()


def _apply_session_token_hashing() -> None:
    ensure_structured_storage_ready()
    _migrate_plaintext_session_ids()


def _apply_conversation_memory_schema() -> None:
    ensure_structured_storage_ready()


def _apply_conversational_agent_schema() -> None:
    ensure_research_project_storage_ready()


def _apply_run_scope_snapshot_schema() -> None:
    ensure_research_project_storage_ready()


MIGRATIONS = (
    Migration("20260720_001", "baseline durable research schema", _apply_v2_schema),
    Migration("20260720_002", "hash persisted bearer session identifiers", _apply_session_token_hashing),
    Migration(
        "20260730_003",
        "add scoped conversation memory and user profiles",
        _apply_conversation_memory_schema,
    ),
    Migration(
        "20260730_004",
        "add hidden durable research tasks for the conversational agent",
        _apply_conversational_agent_schema,
    ),
    Migration(
        "20260730_005",
        "snapshot execution scope on every durable research run",
        _apply_run_scope_snapshot_schema,
    ),
)


def _ensure_ledger() -> None:
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text(
                """CREATE TABLE IF NOT EXISTS app_schema_migrations (
                       version TEXT PRIMARY KEY,
                       description TEXT NOT NULL,
                       applied_at TEXT NOT NULL
                   )"""
            )
        )


def _applied_versions() -> set[str]:
    if "app_schema_migrations" not in set(inspect(get_structured_store_engine()).get_table_names()):
        return set()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(text("SELECT version FROM app_schema_migrations")).fetchall()
    return {str(row[0]) for row in rows}


def validate_schema() -> dict[str, object]:
    inspector = inspect(get_structured_store_engine())
    tables = set(inspector.get_table_names())
    missing_tables = sorted(set(REQUIRED_TABLE_COLUMNS) - tables)
    missing_columns: dict[str, list[str]] = {}
    for table, required in REQUIRED_TABLE_COLUMNS.items():
        if table not in tables:
            continue
        existing = {str(column["name"]) for column in inspector.get_columns(table)}
        missing = sorted(required - existing)
        if missing:
            missing_columns[table] = missing
    pending = [migration.version for migration in MIGRATIONS if migration.version not in _applied_versions()]
    return {
        "passed": not missing_tables and not missing_columns and not pending,
        "backend": get_storage_backend(),
        "applied_versions": sorted(_applied_versions()),
        "pending_versions": pending,
        "missing_tables": missing_tables,
        "missing_columns": missing_columns,
    }


def run_migrations() -> dict[str, object]:
    with MIGRATION_PROCESS_LOCK:
        return _run_migrations_locked()


def _run_migrations_locked() -> dict[str, object]:
    engine = get_structured_store_engine()
    with engine.connect() as lock_connection:
        postgres = get_storage_backend() == "postgresql"
        if postgres:
            lock_connection.execute(text("SELECT pg_advisory_lock(:lock_id)"), {"lock_id": MIGRATION_LOCK_ID})
        try:
            _ensure_ledger()
            applied = _applied_versions()
            for migration in MIGRATIONS:
                if migration.version in applied:
                    continue
                migration.apply()
                with engine.begin() as connection:
                    connection.execute(
                        text(
                            """INSERT INTO app_schema_migrations(version, description, applied_at)
                               VALUES (:version, :description, :applied_at)"""
                        ),
                        {
                            "version": migration.version,
                            "description": migration.description,
                            "applied_at": now_utc_timestamp(),
                        },
                    )
                applied.add(migration.version)
        finally:
            if postgres:
                lock_connection.execute(text("SELECT pg_advisory_unlock(:lock_id)"), {"lock_id": MIGRATION_LOCK_ID})
                lock_connection.commit()
    report = validate_schema()
    if not report["passed"]:
        raise RuntimeError("schema migration validation failed")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply or verify DeepResearch schema migrations")
    parser.add_argument("--check", action="store_true", help="verify without applying pending migrations")
    args = parser.parse_args()
    report = validate_schema() if args.check else run_migrations()
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
