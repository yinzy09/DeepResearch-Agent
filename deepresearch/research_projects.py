"""Persistent project, research-run, paper, evidence, and report records.

This module deliberately keeps research assets separate from conversational
memory.  It is the persistence seam for the v2 project-oriented API, and it
works with both the existing SQLite fallback and PostgreSQL deployments.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from time import sleep
from typing import Any
from uuid import uuid4

from sqlalchemy import bindparam, inspect, text
from sqlalchemy.exc import IntegrityError, OperationalError

from .storage import ensure_structured_storage_ready, get_structured_store_engine, now_utc_timestamp


def _json(value: Any) -> str:
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


def _decode(row: dict[str, Any], *fields: str) -> dict[str, Any]:
    result = dict(row)
    for field in fields:
        raw = result.get(field)
        if isinstance(raw, str):
            try:
                result[field] = json.loads(raw)
            except json.JSONDecodeError:
                result[field] = {} if field.endswith(("scope", "plan", "metrics", "metadata")) else []
    return result


def ensure_research_project_storage_ready() -> None:
    ensure_structured_storage_ready()
    statements = (
        """
        CREATE TABLE IF NOT EXISTS research_projects (
            project_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            title TEXT NOT NULL,
            research_question TEXT NOT NULL,
            scope TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS chat_research_contexts (
            thread_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            project_id TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS research_runs (
            run_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            status TEXT NOT NULL,
            query TEXT NOT NULL,
            research_plan TEXT NOT NULL,
            scope TEXT,
            normalized_request TEXT,
            metrics TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            updated_at TEXT NOT NULL,
            plan_version INTEGER NOT NULL DEFAULT 1,
            current_step TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            row_version INTEGER NOT NULL DEFAULT 0,
            event_sequence INTEGER NOT NULL DEFAULT 0,
            worker_id TEXT,
            heartbeat_at TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS chat_research_turns (
            turn_id TEXT PRIMARY KEY,
            client_turn_id TEXT NOT NULL,
            thread_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            run_id TEXT NOT NULL UNIQUE,
            user_message_id TEXT NOT NULL,
            assistant_message_id TEXT NOT NULL UNIQUE,
            delivery_status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(user_id, thread_id, client_turn_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS research_run_events (
            event_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            sequence_no INTEGER NOT NULL,
            event_type TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS research_run_steps (
            run_id TEXT NOT NULL,
            step_id TEXT NOT NULL,
            sequence_no INTEGER NOT NULL,
            step_kind TEXT NOT NULL,
            status TEXT NOT NULL,
            attempt INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 3,
            input_payload TEXT NOT NULL,
            output_payload TEXT,
            error_message TEXT,
            started_at TEXT,
            completed_at TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (run_id, step_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS research_papers (
            paper_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            canonical_key TEXT NOT NULL,
            title TEXT NOT NULL,
            year INTEGER,
            authors TEXT NOT NULL,
            abstract TEXT,
            source_name TEXT,
            source_url TEXT,
            pdf_url TEXT,
            relevance_score REAL,
            inclusion_status TEXT NOT NULL DEFAULT 'candidate',
            metadata TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS evidence_spans (
            evidence_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            paper_id TEXT NOT NULL,
            document_id TEXT,
            text TEXT NOT NULL,
            document_kind TEXT NOT NULL,
            page_number INTEGER,
            section_name TEXT,
            char_start INTEGER,
            char_end INTEGER,
            source_url TEXT,
            extraction_method TEXT,
            is_full_text INTEGER NOT NULL DEFAULT 0,
            confidence REAL NOT NULL DEFAULT 0.5,
            provenance TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS source_documents (
            document_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            paper_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            source_url TEXT,
            local_uri TEXT,
            content_sha256 TEXT,
            license_name TEXT,
            access_status TEXT NOT NULL,
            parser_name TEXT,
            parser_version TEXT,
            page_count INTEGER,
            metadata TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS research_reports (
            report_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            version_no INTEGER NOT NULL,
            report_kind TEXT NOT NULL DEFAULT 'draft',
            status TEXT NOT NULL,
            content TEXT NOT NULL,
            metadata TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS evidence_matrix_rows (
            row_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            subquestion TEXT NOT NULL,
            paper_id TEXT NOT NULL,
            evidence_ids TEXT NOT NULL,
            method TEXT,
            population_or_dataset TEXT,
            finding TEXT,
            limitation TEXT,
            quality_score REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS research_claims (
            claim_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            claim_text TEXT NOT NULL,
            claim_type TEXT NOT NULL,
            strength TEXT NOT NULL,
            verification_status TEXT NOT NULL,
            verification_notes TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS claim_citations (
            citation_id TEXT PRIMARY KEY,
            claim_id TEXT NOT NULL,
            evidence_id TEXT NOT NULL,
            paper_id TEXT NOT NULL,
            support_score REAL NOT NULL,
            relation TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_research_projects_user_updated ON research_projects(user_id, updated_at)",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_chat_research_context_user_thread ON chat_research_contexts(user_id, thread_id)",
        "CREATE INDEX IF NOT EXISTS idx_chat_research_turns_thread_created ON chat_research_turns(thread_id, created_at)",
        "CREATE INDEX IF NOT EXISTS idx_research_runs_project_created ON research_runs(project_id, created_at)",
        "CREATE INDEX IF NOT EXISTS idx_research_events_run_sequence ON research_run_events(run_id, sequence_no)",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_research_events_run_sequence ON research_run_events(run_id, sequence_no)",
        "CREATE INDEX IF NOT EXISTS idx_research_steps_run_sequence ON research_run_steps(run_id, sequence_no)",
        "CREATE INDEX IF NOT EXISTS idx_research_papers_project_run ON research_papers(project_id, run_id)",
        "CREATE INDEX IF NOT EXISTS idx_evidence_project_paper ON evidence_spans(project_id, paper_id)",
        "CREATE INDEX IF NOT EXISTS idx_documents_project_paper ON source_documents(project_id, paper_id)",
        "CREATE INDEX IF NOT EXISTS idx_research_reports_project_created ON research_reports(project_id, created_at)",
        "CREATE INDEX IF NOT EXISTS idx_matrix_project_run ON evidence_matrix_rows(project_id, run_id)",
        "CREATE INDEX IF NOT EXISTS idx_claims_project_run ON research_claims(project_id, run_id)",
        "CREATE INDEX IF NOT EXISTS idx_citations_claim ON claim_citations(claim_id)",
    )
    with get_structured_store_engine().begin() as connection:
        for statement in statements:
            connection.execute(text(statement))
    _ensure_research_columns()
    with get_structured_store_engine().begin() as connection:
        connection.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS uq_research_reports_run_kind ON research_reports(run_id, report_kind)"))
        connection.execute(
            text(
                """UPDATE research_runs
                   SET event_sequence = COALESCE((
                       SELECT MAX(sequence_no) FROM research_run_events e WHERE e.run_id = research_runs.run_id
                   ), 0)
                   WHERE event_sequence = 0"""
            )
        )


def _ensure_research_columns() -> None:
    engine = get_structured_store_engine()
    inspector = inspect(engine)
    existing = {column["name"] for column in inspector.get_columns("research_runs")}
    expected = {
        "scope": "TEXT",
        "updated_at": "TEXT",
        "plan_version": "INTEGER NOT NULL DEFAULT 1",
        "current_step": "TEXT",
        "cancel_requested": "INTEGER NOT NULL DEFAULT 0",
        "row_version": "INTEGER NOT NULL DEFAULT 0",
        "event_sequence": "INTEGER NOT NULL DEFAULT 0",
        "worker_id": "TEXT",
        "heartbeat_at": "TEXT",
    }
    with engine.begin() as connection:
        for column, definition in expected.items():
            if column not in existing:
                connection.execute(text(f"ALTER TABLE research_runs ADD COLUMN {column} {definition}"))
        connection.execute(text("UPDATE research_runs SET updated_at = created_at WHERE updated_at IS NULL"))
        report_columns = {column["name"] for column in inspector.get_columns("research_reports")}
        if "report_kind" not in report_columns:
            connection.execute(text("ALTER TABLE research_reports ADD COLUMN report_kind TEXT NOT NULL DEFAULT 'draft'"))
        evidence_columns = {column["name"] for column in inspector.get_columns("evidence_spans")}
        evidence_expected = {
            "document_id": "TEXT",
            "char_start": "INTEGER",
            "char_end": "INTEGER",
            "extraction_method": "TEXT",
            "is_full_text": "INTEGER NOT NULL DEFAULT 0",
        }
        for column, definition in evidence_expected.items():
            if column not in evidence_columns:
                connection.execute(text(f"ALTER TABLE evidence_spans ADD COLUMN {column} {definition}"))


def _one(query: str, params: dict[str, Any]) -> dict[str, Any] | None:
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        row = connection.execute(text(query), params).mappings().first()
    return dict(row) if row else None


def create_research_project(user_id: str, title: str, research_question: str, scope: dict[str, Any] | None = None) -> dict[str, Any]:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    record = {
        "project_id": uuid4().hex,
        "user_id": user_id,
        "title": title.strip() or "Untitled research project",
        "research_question": research_question.strip(),
        "scope": _json(scope or {}),
        "created_at": now,
        "updated_at": now,
    }
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text(
                """INSERT INTO research_projects(
                    project_id, user_id, title, research_question, scope, created_at, updated_at
                ) VALUES (:project_id, :user_id, :title, :research_question, :scope, :created_at, :updated_at)"""
            ),
            record,
        )
    return _decode(record, "scope")


def get_research_project_for_user(project_id: str, user_id: str) -> dict[str, Any] | None:
    row = _one(
        "SELECT * FROM research_projects WHERE project_id = :project_id AND user_id = :user_id",
        {"project_id": project_id, "user_id": user_id},
    )
    return _decode(row, "scope") if row else None


def list_research_projects_for_user(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text(
                """SELECT p.*
                   FROM research_projects p
                   LEFT JOIN chat_research_contexts c ON c.project_id = p.project_id
                   WHERE p.user_id = :user_id AND c.project_id IS NULL
                   ORDER BY p.updated_at DESC LIMIT :limit"""
            ),
            {"user_id": user_id, "limit": max(1, min(limit, 100))},
        ).mappings().all()
    return [_decode(dict(row), "scope") for row in rows]


def get_chat_research_context_for_user(user_id: str, thread_id: str) -> dict[str, Any] | None:
    """Return the hidden durable-project context owned by a chat Thread."""

    row = _one(
        """SELECT c.thread_id, c.user_id, c.project_id, c.created_at, c.updated_at,
                  p.title, p.research_question, p.scope
           FROM chat_research_contexts c
           JOIN research_projects p ON p.project_id = c.project_id
           WHERE c.user_id = :user_id AND c.thread_id = :thread_id
             AND p.user_id = :user_id""",
        {"user_id": user_id, "thread_id": thread_id},
    )
    return _decode(row, "scope") if row else None


def get_or_create_chat_research_project(
    user_id: str,
    thread_id: str,
    title: str,
    research_question: str,
    scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one internal research project per chat Thread.

    The unique Thread mapping is the product boundary: durable project assets
    remain auditable but are not exposed as work the user must manually manage.
    """

    existing = get_chat_research_context_for_user(user_id, thread_id)
    if existing:
        return existing

    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    project_id = uuid4().hex
    project = {
        "project_id": project_id,
        "user_id": user_id,
        "title": title.strip() or "Research conversation",
        "research_question": research_question.strip(),
        "scope": _json(scope or {}),
        "created_at": now,
        "updated_at": now,
    }
    try:
        with get_structured_store_engine().begin() as connection:
            connection.execute(
                text(
                    """INSERT INTO research_projects(
                           project_id, user_id, title, research_question, scope, created_at, updated_at
                       ) VALUES (
                           :project_id, :user_id, :title, :research_question, :scope, :created_at, :updated_at
                       )"""
                ),
                project,
            )
            connection.execute(
                text(
                    """INSERT INTO chat_research_contexts(
                           thread_id, user_id, project_id, created_at, updated_at
                       ) VALUES (
                           :thread_id, :user_id, :project_id, :created_at, :updated_at
                       )"""
                ),
                {
                    "thread_id": thread_id,
                    "user_id": user_id,
                    "project_id": project_id,
                    "created_at": now,
                    "updated_at": now,
                },
            )
    except IntegrityError:
        # Another request for the same Thread won the unique mapping race.
        existing = get_chat_research_context_for_user(user_id, thread_id)
        if existing:
            return existing
        raise
    return {
        "thread_id": thread_id,
        **_decode(project, "scope"),
    }


def get_chat_research_turn_for_client(
    user_id: str,
    thread_id: str,
    client_turn_id: str,
) -> dict[str, Any] | None:
    row = _one(
        """SELECT * FROM chat_research_turns
           WHERE user_id = :user_id AND thread_id = :thread_id
             AND client_turn_id = :client_turn_id""",
        {
            "user_id": user_id,
            "thread_id": thread_id,
            "client_turn_id": client_turn_id,
        },
    )
    return row


def get_chat_research_turn_for_run(run_id: str, user_id: str) -> dict[str, Any] | None:
    return _one(
        "SELECT * FROM chat_research_turns WHERE run_id = :run_id AND user_id = :user_id",
        {"run_id": run_id, "user_id": user_id},
    )


def register_chat_research_turn(
    *,
    user_id: str,
    thread_id: str,
    project_id: str,
    run_id: str,
    client_turn_id: str,
    user_message_id: str,
    assistant_message_id: str,
) -> tuple[dict[str, Any], bool]:
    """Link one idempotent chat turn to its background research Run."""

    existing = get_chat_research_turn_for_client(user_id, thread_id, client_turn_id)
    if existing:
        return existing, False
    now = now_utc_timestamp()
    record = {
        "turn_id": uuid4().hex,
        "client_turn_id": client_turn_id,
        "thread_id": thread_id,
        "user_id": user_id,
        "project_id": project_id,
        "run_id": run_id,
        "user_message_id": user_message_id,
        "assistant_message_id": assistant_message_id,
        "delivery_status": "pending",
        "created_at": now,
        "updated_at": now,
    }
    try:
        with get_structured_store_engine().begin() as connection:
            connection.execute(
                text(
                    """INSERT INTO chat_research_turns(
                           turn_id, client_turn_id, thread_id, user_id, project_id, run_id,
                           user_message_id, assistant_message_id, delivery_status, created_at, updated_at
                       ) VALUES (
                           :turn_id, :client_turn_id, :thread_id, :user_id, :project_id, :run_id,
                           :user_message_id, :assistant_message_id, :delivery_status, :created_at, :updated_at
                       )"""
                ),
                record,
            )
            connection.execute(
                text(
                    """UPDATE chat_research_contexts SET updated_at = :updated_at
                       WHERE user_id = :user_id AND thread_id = :thread_id
                         AND project_id = :project_id"""
                ),
                record,
            )
    except IntegrityError:
        existing = get_chat_research_turn_for_client(user_id, thread_id, client_turn_id)
        if existing:
            return existing, False
        raise
    return record, True


def mark_chat_research_turn_delivered(run_id: str, user_id: str) -> bool:
    """Atomically elect the process that performs post-delivery memory work."""

    ensure_research_project_storage_ready()
    with get_structured_store_engine().begin() as connection:
        result = connection.execute(
            text(
                """UPDATE chat_research_turns
                   SET delivery_status = 'delivered', updated_at = :updated_at
                   WHERE run_id = :run_id AND user_id = :user_id
                     AND delivery_status <> 'delivered'"""
            ),
            {"run_id": run_id, "user_id": user_id, "updated_at": now_utc_timestamp()},
        )
    return result.rowcount == 1


def list_pending_chat_research_deliveries(limit: int = 50) -> list[dict[str, Any]]:
    """List terminal chat-originated Runs whose assistant message is pending."""

    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text(
                """SELECT t.*, r.status AS run_status
                   FROM chat_research_turns t
                   JOIN research_runs r ON r.run_id = t.run_id AND r.user_id = t.user_id
                   WHERE t.delivery_status <> 'delivered'
                     AND r.status IN ('completed', 'failed', 'cancelled')
                   ORDER BY r.completed_at ASC, t.created_at ASC
                   LIMIT :limit"""
            ),
            {"limit": max(1, min(int(limit), 500))},
        ).mappings().all()
    return [dict(row) for row in rows]


def create_research_run(
    project_id: str,
    user_id: str,
    query: str,
    research_plan: list[dict[str, Any]],
    *,
    status: str = "queued",
    scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    record = {
        "run_id": uuid4().hex,
        "project_id": project_id,
        "user_id": user_id,
        "status": status,
        "query": query.strip(),
        "research_plan": _json(research_plan),
        "scope": _json(scope) if scope is not None else None,
        "normalized_request": None,
        "metrics": _json({}),
        "error_message": None,
        "created_at": now,
        "started_at": None,
        "completed_at": None,
        "updated_at": now,
        "plan_version": 1,
        "current_step": None,
        "cancel_requested": 0,
        "row_version": 0,
        "event_sequence": 0,
        "worker_id": None,
        "heartbeat_at": None,
    }
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text(
                """INSERT INTO research_runs(
                    run_id, project_id, user_id, status, query, research_plan, scope, normalized_request,
                    metrics, error_message, created_at, started_at, completed_at
                    , updated_at, plan_version, current_step, cancel_requested, row_version,
                    event_sequence, worker_id, heartbeat_at
                ) VALUES (
                    :run_id, :project_id, :user_id, :status, :query, :research_plan, :scope, :normalized_request,
                    :metrics, :error_message, :created_at, :started_at, :completed_at,
                    :updated_at, :plan_version, :current_step, :cancel_requested, :row_version,
                    :event_sequence, :worker_id, :heartbeat_at
                )"""
            ),
            record,
        )
        connection.execute(
            text("UPDATE research_projects SET updated_at = :updated_at WHERE project_id = :project_id"),
            {"updated_at": now, "project_id": project_id},
        )
    append_run_event(record["run_id"], status, {"query": record["query"]})
    return _decode(record, "research_plan", "scope", "metrics")


def update_research_run_plan(
    run_id: str,
    user_id: str,
    research_plan: list[dict[str, Any]],
    *,
    approve: bool,
) -> dict[str, Any] | None:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    target_status = "queued" if approve else "awaiting_plan_approval"
    with get_structured_store_engine().begin() as connection:
        result = connection.execute(
            text(
                """UPDATE research_runs
                   SET research_plan = :research_plan, plan_version = plan_version + 1,
                       status = :status, updated_at = :updated_at, row_version = row_version + 1
                   WHERE run_id = :run_id AND user_id = :user_id
                     AND status = 'awaiting_plan_approval'"""
            ),
            {
                "run_id": run_id,
                "user_id": user_id,
                "research_plan": _json(research_plan),
                "status": target_status,
                "updated_at": now,
            },
        )
    if result.rowcount != 1:
        return None
    append_run_event(run_id, "plan_approved" if approve else "plan_updated", {"research_plan": research_plan})
    return get_research_run_for_user(run_id, user_id)


def update_research_run(run_id: str, *, status: str, normalized_request: dict[str, Any] | None = None, metrics: dict[str, Any] | None = None, error_message: str | None = None, started: bool = False, completed: bool = False) -> None:
    ensure_research_project_storage_ready()
    params: dict[str, Any] = {
        "run_id": run_id,
        "status": status,
        "error_message": error_message,
        "updated_at": now_utc_timestamp(),
        "set_normalized_request": normalized_request is not None,
        "normalized_request": _json(normalized_request) if normalized_request is not None else None,
        "set_metrics": metrics is not None,
        "metrics": _json(metrics) if metrics is not None else None,
        "set_started": started,
        "started_at": now_utc_timestamp() if started else None,
        "set_completed": completed,
        "completed_at": now_utc_timestamp() if completed else None,
    }
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text(
                """UPDATE research_runs
                   SET status = :status,
                       error_message = :error_message,
                       updated_at = :updated_at,
                       row_version = row_version + 1,
                       normalized_request = CASE WHEN :set_normalized_request THEN :normalized_request ELSE normalized_request END,
                       metrics = CASE WHEN :set_metrics THEN :metrics ELSE metrics END,
                       started_at = CASE WHEN :set_started THEN :started_at ELSE started_at END,
                       completed_at = CASE WHEN :set_completed THEN :completed_at ELSE completed_at END,
                       current_step = CASE WHEN :set_completed THEN NULL ELSE current_step END,
                       worker_id = CASE WHEN :set_completed THEN NULL ELSE worker_id END
                   WHERE run_id = :run_id"""
            ),
            params,
        )


def append_run_event(run_id: str, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    ensure_research_project_storage_ready()
    for attempt in range(5):
        try:
            with get_structured_store_engine().begin() as connection:
                sequence_no = connection.execute(
                    text(
                        """UPDATE research_runs
                           SET event_sequence = event_sequence + 1, updated_at = :updated_at
                           WHERE run_id = :run_id
                           RETURNING event_sequence"""
                    ),
                    {"run_id": run_id, "updated_at": now_utc_timestamp()},
                ).scalar_one()
                record = {
                    "event_id": uuid4().hex,
                    "run_id": run_id,
                    "sequence_no": int(sequence_no),
                    "event_type": event_type,
                    "payload": _json(payload),
                    "created_at": now_utc_timestamp(),
                }
                connection.execute(
                    text("""INSERT INTO research_run_events(event_id, run_id, sequence_no, event_type, payload, created_at)
                            VALUES (:event_id, :run_id, :sequence_no, :event_type, :payload, :created_at)"""),
                    record,
                )
            return _decode(record, "payload")
        except (IntegrityError, OperationalError):
            if attempt == 4:
                raise
            sleep(0.01 * (attempt + 1))
    raise RuntimeError("unable to append research event")


def get_research_run_for_user(run_id: str, user_id: str) -> dict[str, Any] | None:
    row = _one(
        "SELECT * FROM research_runs WHERE run_id = :run_id AND user_id = :user_id",
        {"run_id": run_id, "user_id": user_id},
    )
    return _decode(row, "research_plan", "scope", "normalized_request", "metrics") if row else None


def list_project_runs(project_id: str, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    if not get_research_project_for_user(project_id, user_id):
        return []
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text(
                """SELECT * FROM research_runs
                   WHERE project_id = :project_id AND user_id = :user_id
                   ORDER BY created_at DESC LIMIT :limit"""
            ),
            {"project_id": project_id, "user_id": user_id, "limit": max(1, min(limit, 100))},
        ).mappings().all()
    return [_decode(dict(row), "research_plan", "scope", "normalized_request", "metrics") for row in rows]


def list_research_run_events(run_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_run_for_user(run_id, user_id):
        return []
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text("SELECT * FROM research_run_events WHERE run_id = :run_id ORDER BY sequence_no ASC"),
            {"run_id": run_id},
        ).mappings().all()
    return [_decode(dict(row), "payload") for row in rows]


def list_research_run_events_after(
    run_id: str,
    user_id: str,
    after_sequence: int = 0,
    limit: int = 200,
) -> list[dict[str, Any]]:
    if not get_research_run_for_user(run_id, user_id):
        return []
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text(
                """SELECT * FROM research_run_events
                   WHERE run_id = :run_id AND sequence_no > :after_sequence
                   ORDER BY sequence_no ASC LIMIT :limit"""
            ),
            {
                "run_id": run_id,
                "after_sequence": max(int(after_sequence), 0),
                "limit": max(1, min(int(limit), 1000)),
            },
        ).mappings().all()
    return [_decode(dict(row), "payload") for row in rows]


def claim_research_run(run_id: str, user_id: str, worker_id: str) -> bool:
    """Lease a queued run so only one worker executes it."""
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    stale_before = (datetime.now(timezone.utc) - timedelta(seconds=max(_worker_lease_seconds(), 60))).strftime("%Y-%m-%d %H:%M:%S")
    with get_structured_store_engine().begin() as connection:
        result = connection.execute(
            text(
                """UPDATE research_runs
                   SET worker_id = :worker_id, heartbeat_at = :heartbeat_at,
                       updated_at = :updated_at, row_version = row_version + 1
                   WHERE run_id = :run_id AND user_id = :user_id
                     AND cancel_requested = 0
                     AND (
                         (status = 'queued' AND (worker_id IS NULL OR heartbeat_at IS NULL OR heartbeat_at < :stale_before))
                         OR (
                             status IN ('planning', 'clarifying', 'discovering', 'screening', 'ingesting',
                                        'extracting', 'synthesizing', 'verifying')
                             AND (worker_id = :worker_id OR heartbeat_at IS NULL OR heartbeat_at < :stale_before)
                         )
                     )"""
            ),
            {
                "run_id": run_id,
                "user_id": user_id,
                "worker_id": worker_id,
                "heartbeat_at": now,
                "updated_at": now,
                "stale_before": stale_before,
            },
        )
    return result.rowcount == 1


def heartbeat_research_run(run_id: str, worker_id: str, current_step: str | None = None) -> bool:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    with get_structured_store_engine().begin() as connection:
        result = connection.execute(
            text(
                """UPDATE research_runs
                   SET heartbeat_at = :heartbeat_at, current_step = COALESCE(:current_step, current_step),
                       updated_at = :updated_at, row_version = row_version + 1
                   WHERE run_id = :run_id AND worker_id = :worker_id"""
            ),
            {
                "run_id": run_id,
                "worker_id": worker_id,
                "heartbeat_at": now,
                "current_step": current_step,
                "updated_at": now,
            },
        )
    return result.rowcount == 1


def list_runnable_research_runs(limit: int = 20) -> list[dict[str, Any]]:
    """Return queued runs and stale active leases for worker recovery."""
    ensure_research_project_storage_ready()
    stale_before = (datetime.now(timezone.utc) - timedelta(seconds=max(_worker_lease_seconds(), 60))).strftime("%Y-%m-%d %H:%M:%S")
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text(
                """SELECT * FROM research_runs
                   WHERE cancel_requested = 0
                     AND (
                         (status = 'queued' AND (worker_id IS NULL OR heartbeat_at IS NULL OR heartbeat_at < :stale_before))
                         OR (
                             status IN ('planning', 'clarifying', 'discovering', 'screening', 'ingesting',
                                        'extracting', 'synthesizing', 'verifying')
                             AND worker_id IS NOT NULL
                             AND (heartbeat_at IS NULL OR heartbeat_at < :stale_before)
                         )
                     )
                   ORDER BY created_at ASC
                   LIMIT :limit"""
            ),
            {"stale_before": stale_before, "limit": max(1, min(int(limit), 200))},
        ).mappings().all()
    return [_decode(dict(row), "research_plan", "scope", "normalized_request", "metrics") for row in rows]


def _worker_lease_seconds() -> int:
    try:
        return int(os.getenv("RESEARCH_WORKER_LEASE_SECONDS", "900"))
    except (TypeError, ValueError):
        return 900


def request_research_run_cancel(run_id: str, user_id: str) -> bool:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    with get_structured_store_engine().begin() as connection:
        result = connection.execute(
            text(
                """UPDATE research_runs
                   SET cancel_requested = 1, updated_at = :updated_at, row_version = row_version + 1
                   WHERE run_id = :run_id AND user_id = :user_id
                     AND status NOT IN ('completed', 'failed', 'cancelled')"""
            ),
            {"run_id": run_id, "user_id": user_id, "updated_at": now},
        )
    if result.rowcount == 1:
        append_run_event(run_id, "cancel_requested", {})
        return True
    return False


def mark_research_run_cancelled(run_id: str, worker_id: str | None = None) -> None:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    params: dict[str, Any] = {"run_id": run_id, "updated_at": now, "completed_at": now}
    if worker_id:
        params["worker_id"] = worker_id
        statement = text(
            """UPDATE research_runs
               SET status = 'cancelled', completed_at = :completed_at, updated_at = :updated_at,
                   current_step = NULL, worker_id = NULL, row_version = row_version + 1
               WHERE run_id = :run_id AND worker_id = :worker_id"""
        )
    else:
        statement = text(
            """UPDATE research_runs
               SET status = 'cancelled', completed_at = :completed_at, updated_at = :updated_at,
                   current_step = NULL, worker_id = NULL, row_version = row_version + 1
               WHERE run_id = :run_id"""
        )
    with get_structured_store_engine().begin() as connection:
        connection.execute(statement, params)
    append_run_event(run_id, "cancelled", {})


def resume_research_run(run_id: str, user_id: str) -> dict[str, Any] | None:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    with get_structured_store_engine().begin() as connection:
        result = connection.execute(
            text(
                """UPDATE research_runs
                   SET status = 'queued', cancel_requested = 0, error_message = NULL,
                       completed_at = NULL, worker_id = NULL, heartbeat_at = NULL,
                       current_step = NULL, updated_at = :updated_at, row_version = row_version + 1
                   WHERE run_id = :run_id AND user_id = :user_id
                     AND status IN ('failed', 'cancelled')"""
            ),
            {"run_id": run_id, "user_id": user_id, "updated_at": now},
        )
    if result.rowcount != 1:
        return None
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text(
                """UPDATE research_run_steps
                   SET status = 'pending', attempt = 0, error_message = NULL,
                       started_at = NULL, completed_at = NULL, updated_at = :updated_at
                   WHERE run_id = :run_id AND status = 'failed'"""
            ),
            {"run_id": run_id, "updated_at": now},
        )
    append_run_event(run_id, "resumed", {})
    return get_research_run_for_user(run_id, user_id)


def run_cancel_requested(run_id: str, user_id: str) -> bool:
    row = _one(
        "SELECT cancel_requested FROM research_runs WHERE run_id = :run_id AND user_id = :user_id",
        {"run_id": run_id, "user_id": user_id},
    )
    return bool(row and row.get("cancel_requested"))


def start_research_run_step(
    run_id: str,
    step_id: str,
    sequence_no: int,
    step_kind: str,
    input_payload: dict[str, Any],
    max_attempts: int = 3,
) -> dict[str, Any]:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text(
                """INSERT INTO research_run_steps(
                       run_id, step_id, sequence_no, step_kind, status, attempt, max_attempts,
                       input_payload, output_payload, error_message, started_at, completed_at, updated_at
                   ) VALUES (
                       :run_id, :step_id, :sequence_no, :step_kind, 'pending', 0, :max_attempts,
                       :input_payload, NULL, NULL, NULL, NULL, :updated_at
                   ) ON CONFLICT(run_id, step_id) DO NOTHING"""
            ),
            {
                "run_id": run_id,
                "step_id": step_id,
                "sequence_no": sequence_no,
                "step_kind": step_kind,
                "max_attempts": max_attempts,
                "input_payload": _json(input_payload),
                "updated_at": now,
            },
        )
        row = connection.execute(
            text("SELECT * FROM research_run_steps WHERE run_id = :run_id AND step_id = :step_id"),
            {"run_id": run_id, "step_id": step_id},
        ).mappings().one()
        if row["status"] != "completed":
            connection.execute(
                text(
                    """UPDATE research_run_steps
                       SET status = 'running', attempt = attempt + 1, input_payload = :input_payload,
                           error_message = NULL, started_at = COALESCE(started_at, :started_at), updated_at = :updated_at
                       WHERE run_id = :run_id AND step_id = :step_id"""
                ),
                {
                    "run_id": run_id,
                    "step_id": step_id,
                    "input_payload": _json(input_payload),
                    "started_at": now,
                    "updated_at": now,
                },
            )
    return get_research_run_step(run_id, step_id) or {}


def complete_research_run_step(run_id: str, step_id: str, output_payload: dict[str, Any]) -> None:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text(
                """UPDATE research_run_steps
                   SET status = 'completed', output_payload = :output_payload,
                       error_message = NULL, completed_at = :completed_at, updated_at = :updated_at
                   WHERE run_id = :run_id AND step_id = :step_id"""
            ),
            {
                "run_id": run_id,
                "step_id": step_id,
                "output_payload": _json(output_payload),
                "completed_at": now,
                "updated_at": now,
            },
        )


def fail_research_run_step(run_id: str, step_id: str, error_message: str) -> None:
    ensure_research_project_storage_ready()
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text(
                """UPDATE research_run_steps
                   SET status = 'failed', error_message = :error_message, updated_at = :updated_at
                   WHERE run_id = :run_id AND step_id = :step_id"""
            ),
            {
                "run_id": run_id,
                "step_id": step_id,
                "error_message": str(error_message)[:4000],
                "updated_at": now_utc_timestamp(),
            },
        )


def get_research_run_step(run_id: str, step_id: str) -> dict[str, Any] | None:
    row = _one(
        "SELECT * FROM research_run_steps WHERE run_id = :run_id AND step_id = :step_id",
        {"run_id": run_id, "step_id": step_id},
    )
    return _decode(row, "input_payload", "output_payload") if row else None


def list_research_run_steps(run_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_run_for_user(run_id, user_id):
        return []
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text("SELECT * FROM research_run_steps WHERE run_id = :run_id ORDER BY sequence_no ASC"),
            {"run_id": run_id},
        ).mappings().all()
    return [_decode(dict(row), "input_payload", "output_payload") for row in rows]


def replace_run_papers_and_evidence(project_id: str, run_id: str, papers: list[dict[str, Any]], evidence: list[dict[str, Any]]) -> None:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    with get_structured_store_engine().begin() as connection:
        connection.execute(text("DELETE FROM evidence_spans WHERE run_id = :run_id"), {"run_id": run_id})
        connection.execute(text("DELETE FROM research_papers WHERE run_id = :run_id"), {"run_id": run_id})
        if papers:
            connection.execute(
                text("""INSERT INTO research_papers(
                    paper_id, project_id, run_id, canonical_key, title, year, authors, abstract, source_name,
                    source_url, pdf_url, relevance_score, inclusion_status, metadata, created_at
                ) VALUES (
                    :paper_id, :project_id, :run_id, :canonical_key, :title, :year, :authors, :abstract, :source_name,
                    :source_url, :pdf_url, :relevance_score, :inclusion_status, :metadata, :created_at
                )"""),
                [{**paper, "project_id": project_id, "run_id": run_id, "authors": _json(paper.get("authors", [])), "metadata": _json(paper.get("metadata", {})), "created_at": now} for paper in papers],
            )
        if evidence:
            connection.execute(
                text("""INSERT INTO evidence_spans(
                    evidence_id, project_id, run_id, paper_id, document_id, text, document_kind, page_number, section_name,
                    char_start, char_end, source_url, extraction_method, is_full_text, confidence, provenance, created_at
                ) VALUES (
                    :evidence_id, :project_id, :run_id, :paper_id, :document_id, :text, :document_kind, :page_number, :section_name,
                    :char_start, :char_end, :source_url, :extraction_method, :is_full_text, :confidence, :provenance, :created_at
                )"""),
                [
                    {
                        **item,
                        "project_id": project_id,
                        "run_id": run_id,
                        "document_id": item.get("document_id"),
                        "char_start": item.get("char_start"),
                        "char_end": item.get("char_end"),
                        "extraction_method": item.get("extraction_method"),
                        "is_full_text": int(bool(item.get("is_full_text"))),
                        "provenance": _json(item.get("provenance", {})),
                        "created_at": now,
                    }
                    for item in evidence
                ],
            )


def upsert_source_documents_and_evidence(
    project_id: str,
    run_id: str,
    documents: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> None:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    with get_structured_store_engine().begin() as connection:
        for document in documents:
            record = {
                **document,
                "project_id": project_id,
                "run_id": run_id,
                "metadata": _json(document.get("metadata", {})),
                "created_at": now,
            }
            connection.execute(
                text(
                    """INSERT INTO source_documents(
                           document_id, project_id, run_id, paper_id, kind, source_url, local_uri,
                           content_sha256, license_name, access_status, parser_name, parser_version,
                           page_count, metadata, created_at
                       ) VALUES (
                           :document_id, :project_id, :run_id, :paper_id, :kind, :source_url, :local_uri,
                           :content_sha256, :license_name, :access_status, :parser_name, :parser_version,
                           :page_count, :metadata, :created_at
                       ) ON CONFLICT(document_id) DO UPDATE SET
                           source_url = excluded.source_url, local_uri = excluded.local_uri,
                           access_status = excluded.access_status, parser_name = excluded.parser_name,
                           parser_version = excluded.parser_version, page_count = excluded.page_count,
                           metadata = excluded.metadata"""
                ),
                record,
            )
        for item in evidence:
            record = {
                **item,
                "project_id": project_id,
                "run_id": run_id,
                "document_kind": item.get("document_kind") or "pdf",
                "section_name": item.get("section_name"),
                "is_full_text": int(bool(item.get("is_full_text"))),
                "provenance": _json(item.get("provenance", {})),
                "created_at": now,
            }
            connection.execute(
                text(
                    """INSERT INTO evidence_spans(
                           evidence_id, project_id, run_id, paper_id, document_id, text, document_kind,
                           page_number, section_name, char_start, char_end, source_url, extraction_method,
                           is_full_text, confidence, provenance, created_at
                       ) VALUES (
                           :evidence_id, :project_id, :run_id, :paper_id, :document_id, :text, :document_kind,
                           :page_number, :section_name, :char_start, :char_end, :source_url, :extraction_method,
                           :is_full_text, :confidence, :provenance, :created_at
                       ) ON CONFLICT(evidence_id) DO UPDATE SET
                           text = excluded.text, page_number = excluded.page_number,
                           section_name = excluded.section_name, char_start = excluded.char_start,
                           char_end = excluded.char_end, confidence = excluded.confidence,
                           provenance = excluded.provenance"""
                ),
                record,
            )


def create_research_report(
    project_id: str,
    run_id: str,
    content: str,
    metadata: dict[str, Any],
    *,
    status: str = "draft",
) -> dict[str, Any]:
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        version_no = int(connection.execute(
            text("SELECT COALESCE(MAX(version_no), 0) FROM research_reports WHERE project_id = :project_id"),
            {"project_id": project_id},
        ).scalar_one()) + 1
    record = {
        "report_id": uuid4().hex,
        "project_id": project_id,
        "run_id": run_id,
        "version_no": version_no,
        "report_kind": str(metadata.get("report_kind") or "draft"),
        "status": _report_status(status),
        "content": content,
        "metadata": _json(metadata),
        "created_at": now_utc_timestamp(),
    }
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text("""INSERT INTO research_reports(report_id, project_id, run_id, version_no, report_kind, status, content, metadata, created_at)
                    VALUES (:report_id, :project_id, :run_id, :version_no, :report_kind, :status, :content, :metadata, :created_at)"""),
            record,
        )
    return _decode(record, "metadata")


def upsert_research_report(
    project_id: str,
    run_id: str,
    report_kind: str,
    content: str,
    metadata: dict[str, Any],
    *,
    status: str = "draft",
) -> dict[str, Any]:
    """Idempotently materialize one report artifact for a workflow step."""
    ensure_research_project_storage_ready()
    existing = _one(
        "SELECT * FROM research_reports WHERE run_id = :run_id AND report_kind = :report_kind",
        {"run_id": run_id, "report_kind": report_kind},
    )
    payload = {**metadata, "report_kind": report_kind}
    resolved_status = _report_status(status)
    if existing:
        with get_structured_store_engine().begin() as connection:
            connection.execute(
                text(
                    """UPDATE research_reports SET content = :content, metadata = :metadata, status = :status
                       WHERE report_id = :report_id"""
                ),
                {
                    "report_id": existing["report_id"],
                    "content": content,
                    "metadata": _json(payload),
                    "status": resolved_status,
                },
            )
        refreshed = _one("SELECT * FROM research_reports WHERE report_id = :report_id", {"report_id": existing["report_id"]})
        return _decode(refreshed, "metadata") if refreshed else {}
    return create_research_report(project_id, run_id, content, payload, status=resolved_status)


def _report_status(value: str) -> str:
    normalized = str(value or "draft").strip().casefold()
    return normalized if normalized in {"draft", "verified", "limited", "insufficient"} else "draft"


def list_project_papers(project_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_project_for_user(project_id, user_id):
        return []
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text("SELECT * FROM research_papers WHERE project_id = :project_id ORDER BY relevance_score DESC, created_at DESC"),
            {"project_id": project_id},
        ).mappings().all()
    return [_decode(dict(row), "authors", "metadata") for row in rows]


def list_run_papers(run_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_run_for_user(run_id, user_id):
        return []
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text("SELECT * FROM research_papers WHERE run_id = :run_id ORDER BY relevance_score DESC, created_at DESC"),
            {"run_id": run_id},
        ).mappings().all()
    return [_decode(dict(row), "authors", "metadata") for row in rows]


def list_project_evidence(project_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_project_for_user(project_id, user_id):
        return []
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text("SELECT * FROM evidence_spans WHERE project_id = :project_id ORDER BY created_at DESC"),
            {"project_id": project_id},
        ).mappings().all()
    return [_decode(dict(row), "provenance") for row in rows]


def list_run_evidence(run_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_run_for_user(run_id, user_id):
        return []
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text("SELECT * FROM evidence_spans WHERE run_id = :run_id ORDER BY is_full_text DESC, created_at ASC"),
            {"run_id": run_id},
        ).mappings().all()
    return [_decode(dict(row), "provenance") for row in rows]


def replace_synthesis_artifacts(
    project_id: str,
    run_id: str,
    matrix_rows: list[dict[str, Any]],
    claims: list[dict[str, Any]],
) -> None:
    ensure_research_project_storage_ready()
    now = now_utc_timestamp()
    with get_structured_store_engine().begin() as connection:
        claim_ids = connection.execute(
            text("SELECT claim_id FROM research_claims WHERE run_id = :run_id"),
            {"run_id": run_id},
        ).scalars().all()
        if claim_ids:
            connection.execute(
                text("DELETE FROM claim_citations WHERE claim_id IN :claim_ids").bindparams(bindparam("claim_ids", expanding=True)),
                {"claim_ids": list(claim_ids)},
            )
        connection.execute(text("DELETE FROM research_claims WHERE run_id = :run_id"), {"run_id": run_id})
        connection.execute(text("DELETE FROM evidence_matrix_rows WHERE run_id = :run_id"), {"run_id": run_id})
        for row in matrix_rows:
            connection.execute(
                text(
                    """INSERT INTO evidence_matrix_rows(
                           row_id, project_id, run_id, subquestion, paper_id, evidence_ids,
                           method, population_or_dataset, finding, limitation, quality_score, created_at
                       ) VALUES (
                           :row_id, :project_id, :run_id, :subquestion, :paper_id, :evidence_ids,
                           :method, :population_or_dataset, :finding, :limitation, :quality_score, :created_at
                       )"""
                ),
                {**row, "project_id": project_id, "run_id": run_id, "evidence_ids": _json(row.get("evidence_ids", [])), "created_at": now},
            )
        for claim in claims:
            connection.execute(
                text(
                    """INSERT INTO research_claims(
                           claim_id, project_id, run_id, claim_text, claim_type, strength,
                           verification_status, verification_notes, created_at
                       ) VALUES (
                           :claim_id, :project_id, :run_id, :claim_text, :claim_type, :strength,
                           :verification_status, :verification_notes, :created_at
                       )"""
                ),
                {
                    "claim_id": claim["claim_id"],
                    "project_id": project_id,
                    "run_id": run_id,
                    "claim_text": claim["text"],
                    "claim_type": claim["claim_type"],
                    "strength": claim["strength"],
                    "verification_status": claim["verification_status"],
                    "verification_notes": _json(claim.get("verification_notes", [])),
                    "created_at": now,
                },
            )
            for citation in claim.get("citations", []):
                connection.execute(
                    text(
                        """INSERT INTO claim_citations(
                               citation_id, claim_id, evidence_id, paper_id, support_score, relation, created_at
                           ) VALUES (
                               :citation_id, :claim_id, :evidence_id, :paper_id, :support_score, :relation, :created_at
                           )"""
                    ),
                    {**citation, "claim_id": claim["claim_id"], "created_at": now},
                )


def list_project_matrix(project_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_project_for_user(project_id, user_id):
        return []
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text("SELECT * FROM evidence_matrix_rows WHERE project_id = :project_id ORDER BY created_at DESC"),
            {"project_id": project_id},
        ).mappings().all()
    return [_decode(dict(row), "evidence_ids") for row in rows]


def list_project_claims(project_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_project_for_user(project_id, user_id):
        return []
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        claim_rows = connection.execute(
            text("SELECT * FROM research_claims WHERE project_id = :project_id ORDER BY created_at DESC"),
            {"project_id": project_id},
        ).mappings().all()
        citations = connection.execute(
            text(
                """SELECT c.* FROM claim_citations c
                   JOIN research_claims rc ON rc.claim_id = c.claim_id
                   WHERE rc.project_id = :project_id ORDER BY c.created_at ASC"""
            ),
            {"project_id": project_id},
        ).mappings().all()
    citations_by_claim: dict[str, list[dict[str, Any]]] = {}
    for citation in citations:
        citations_by_claim.setdefault(str(citation["claim_id"]), []).append(dict(citation))
    output = []
    for row in claim_rows:
        claim = _decode(dict(row), "verification_notes")
        claim["citations"] = citations_by_claim.get(str(row["claim_id"]), [])
        output.append(claim)
    return output


def list_project_documents(project_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_project_for_user(project_id, user_id):
        return []
    ensure_research_project_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text("SELECT * FROM source_documents WHERE project_id = :project_id ORDER BY created_at DESC"),
            {"project_id": project_id},
        ).mappings().all()
    return [_decode(dict(row), "metadata") for row in rows]


def list_project_reports(project_id: str, user_id: str) -> list[dict[str, Any]]:
    if not get_research_project_for_user(project_id, user_id):
        return []
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(
            text("SELECT * FROM research_reports WHERE project_id = :project_id ORDER BY version_no DESC"),
            {"project_id": project_id},
        ).mappings().all()
    return [_decode(dict(row), "metadata") for row in rows]


def get_project_report_for_user(project_id: str, report_id: str, user_id: str) -> dict[str, Any] | None:
    if not get_research_project_for_user(project_id, user_id):
        return None
    row = _one(
        """SELECT * FROM research_reports
           WHERE project_id = :project_id AND report_id = :report_id""",
        {"project_id": project_id, "report_id": report_id},
    )
    return _decode(row, "metadata") if row else None


def get_research_report_for_run(run_id: str, user_id: str) -> dict[str, Any] | None:
    """Fetch the verified report for exactly one user-owned Run."""

    row = _one(
        """SELECT rr.*
           FROM research_reports rr
           JOIN research_runs r ON r.run_id = rr.run_id
           WHERE rr.run_id = :run_id AND r.user_id = :user_id
             AND rr.report_kind = 'verified_review'""",
        {"run_id": run_id, "user_id": user_id},
    )
    return _decode(row, "metadata") if row else None
