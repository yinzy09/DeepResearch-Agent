import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator, Optional
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import OperationalError

from .application.agent_routing import AgentRouteDecision, route_agent_turn
from .chat_research import (
    TERMINAL_RUN_STATUSES,
    execute_research_run_with_chat_delivery,
    materialize_chat_research_turn,
)
from .domain import AuthorRef, ResearchScope
from .application.report_export import EXPORT_FORMATS, export_report
from .conversation_memory import (
    MEMORY_KINDS,
    MEMORY_SCOPES,
    create_manual_memory,
    delete_thread_memories_for_user,
    delete_turn_memory_for_user,
    list_turn_memories_for_user,
    update_turn_memory_for_user,
)
from .credentials import api_credential, api_credential_status
from .error_policy import public_error
from .model_providers import chat_model_route
from .observability import metrics_payload, observe_http
from .research_harness import build_structured_request
from .storage import (
    count_registered_users,
    create_chat_thread,
    create_user,
    create_user_session,
    delete_chat_thread_for_user,
    derive_thread_title,
    delete_user_session,
    ensure_structured_storage_ready,
    get_active_session,
    get_chat_thread_for_user,
    get_storage_backend,
    get_user_profile,
    get_user_by_username,
    list_chat_messages_for_user,
    list_chat_threads_for_user,
    save_chat_message,
    touch_user_session,
    update_chat_thread_title_for_user,
    update_chat_thread_activity,
    upsert_user_profile,
)
from .research_projects import (
    create_research_project,
    create_research_run,
    get_chat_research_turn_for_client,
    get_or_create_chat_research_project,
    get_research_project_for_user,
    get_research_run_for_user,
    get_project_report_for_user,
    list_project_evidence,
    list_project_documents,
    list_project_claims,
    list_project_matrix,
    list_project_papers,
    list_project_reports,
    list_project_runs,
    list_run_papers,
    list_research_projects_for_user,
    list_research_run_events,
    list_research_run_events_after,
    list_research_run_steps,
    register_chat_research_turn,
    request_research_run_cancel,
    resume_research_run,
    update_research_run_plan,
)
from .research_run_service import build_project_plan, validate_project_execution_plan

load_dotenv()

app = FastAPI(title="DeepResearch API Server", version="2.0.0")
ACCESS_LOGGER = logging.getLogger("deepresearch.access")
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
FALLBACK_UI_PATH = FRONTEND_DIR / "fallback_ui.html"
RESEARCH_WORKBENCH_PATH = FRONTEND_DIR / "research_workbench.html"
CHAT_WORKSPACE_PATH = FRONTEND_DIR / "chat_workspace.html"
_THREAD_RUN_LOCKS: dict[str, threading.Lock] = {}
_THREAD_RUN_LOCKS_GUARD = threading.Lock()
_RESEARCH_RUN_EXECUTOR = ThreadPoolExecutor(max_workers=max(1, int(os.getenv("RESEARCH_RUN_WORKERS", "2"))))

USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
SESSION_COOKIE_NAME = os.getenv("SESSION_COOKIE_NAME", "deepresearch_session")
PASSWORD_HASH_ITERATIONS = int(os.getenv("PASSWORD_HASH_ITERATIONS", "390000"))
@lru_cache(maxsize=1)
def get_agent_executor():
    missing = _runtime_missing_env()
    if missing:
        raise RuntimeError(f"Runtime configuration is incomplete: {', '.join(missing)}")

    try:
        from .agent import create_research_agent
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"Missing runtime dependency: {exc.name}") from exc

    return create_research_agent()


class ResearchRequest(BaseModel):
    query: str
    thread_id: Optional[str] = None
    client_turn_id: Optional[str] = None


class ResearchResponse(BaseModel):
    thread_id: str
    answer: str
    metrics: dict
    status: str


class RegisterRequest(BaseModel):
    username: str
    password: str
    display_name: Optional[str] = None
    email: Optional[str] = None


class LoginRequest(BaseModel):
    username: str
    password: str


class UserResponse(BaseModel):
    user_id: str
    username: str
    display_name: Optional[str] = None
    email: Optional[str] = None
    created_at: str


class AuthResponse(BaseModel):
    user: UserResponse
    session_token: str
    expires_at: str


class CreateThreadRequest(BaseModel):
    title: Optional[str] = None


class UpdateThreadRequest(BaseModel):
    title: str


class ThreadResponse(BaseModel):
    thread_id: str
    title: str
    created_at: str
    updated_at: str
    last_query: Optional[str] = None
    message_count: int = 0


class DeleteThreadResponse(BaseModel):
    status: str
    thread_id: str


class ChatMessageResponse(BaseModel):
    message_id: str
    thread_id: str
    user_id: str
    role: str
    content: str
    metrics: dict
    status: Optional[str] = None
    created_at: str


class UpdateProfileRequest(BaseModel):
    preferred_name: Optional[str] = None
    preferred_language: Optional[str] = None
    response_style: Optional[str] = None
    research_interests: Optional[list[str]] = None
    stable_facts: Optional[list[str]] = None
    custom_instructions: Optional[str] = None
    memory_enabled: Optional[bool] = None
    cross_thread_enabled: Optional[bool] = None
    auto_memory_enabled: Optional[bool] = None


class CreateMemoryRequest(BaseModel):
    summary: str
    thread_id: Optional[str] = None
    memory_kind: str = "preference"
    memory_scope: str = "global"
    importance_score: float = 0.9
    is_pinned: bool = True


class UpdateMemoryRequest(BaseModel):
    summary: Optional[str] = None
    memory_kind: Optional[str] = None
    memory_scope: Optional[str] = None
    thread_id: Optional[str] = None
    importance_score: Optional[float] = None
    is_pinned: Optional[bool] = None


def _profile_text(value: Any, *, field: str, limit: int) -> str:
    cleaned = " ".join(str(value or "").split()).strip()
    if len(cleaned) > limit:
        raise ValueError(f"{field} must be at most {limit} characters")
    return cleaned


def _profile_list(value: Any, *, field: str, max_items: int, item_limit: int) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    if len(value) > max_items:
        raise ValueError(f"{field} must contain at most {max_items} items")
    result: list[str] = []
    for item in value:
        cleaned = _profile_text(item, field=field, limit=item_limit)
        if cleaned and cleaned not in result:
            result.append(cleaned)
    return result


class CreateResearchProjectRequest(BaseModel):
    title: str
    research_question: str
    scope: ResearchScope | None = None


class CreateResearchRunRequest(BaseModel):
    query: Optional[str] = None
    wait: bool = False
    approve_plan: bool = False


class UpdateResearchPlanRequest(BaseModel):
    research_plan: list[dict[str, Any]]
    approve: bool = False


class PaperProvenanceResponse(BaseModel):
    source_query: Optional[str] = None
    source_queries: list[str] = Field(default_factory=list)
    source_rank: Optional[int] = None
    retrieval_score: float = 0.0
    retrieval_routes: list[str] = Field(default_factory=list)
    rank_observations: list[dict[str, Any]] = Field(default_factory=list)


class ResearchPaperResponse(BaseModel):
    """Stable, run-scoped paper handoff for UI and downstream graph consumers."""

    paper_id: str
    paper_id_scope: str = "research_run"
    project_id: str
    run_id: str
    final_rank: int
    canonical_key: str
    identifiers: dict[str, str] = Field(default_factory=dict)
    title: str
    year: Optional[int] = None
    authors: list[AuthorRef] = Field(default_factory=list)
    abstract: Optional[str] = None
    venue: Optional[str] = None
    source_providers: list[str] = Field(default_factory=list)
    source_url: Optional[str] = None
    pdf_url: Optional[str] = None
    citation_count: Optional[int] = None
    categories: list[str] = Field(default_factory=list)
    is_open_access: Optional[bool] = None
    relevance_score: float = 0.0
    inclusion_status: str
    inclusion_reason: Optional[str] = None
    provenance: PaperProvenanceResponse
    created_at: str


def _research_paper_response(row: dict[str, Any], *, final_rank: int) -> dict[str, Any]:
    metadata = dict(row.get("metadata") or {})
    source_providers = list(metadata.get("merged_providers") or [])
    if not source_providers:
        source_providers = [
            value.strip()
            for value in str(row.get("source_name") or "").split(",")
            if value.strip()
        ]
    authors: list[dict[str, Any]] = []
    for author in list(row.get("authors") or []):
        if isinstance(author, dict) and str(author.get("name") or "").strip():
            authors.append(author)
        elif str(author or "").strip():
            authors.append({"name": str(author).strip(), "orcid": None, "affiliations": []})
    source_queries = [
        str(value).strip()
        for value in list(metadata.get("source_queries") or [])
        if str(value or "").strip()
    ]
    source_query = str(metadata.get("source_query") or "").strip() or None
    if source_query and source_query not in source_queries:
        source_queries.insert(0, source_query)
    return {
        "paper_id": str(row["paper_id"]),
        "paper_id_scope": "research_run",
        "project_id": str(row["project_id"]),
        "run_id": str(row["run_id"]),
        "final_rank": final_rank,
        "canonical_key": str(row["canonical_key"]),
        "identifiers": dict(metadata.get("identifiers") or {}),
        "title": str(row["title"]),
        "year": row.get("year"),
        "authors": authors,
        "abstract": str(row.get("abstract") or "").strip() or None,
        "venue": metadata.get("venue"),
        "source_providers": source_providers,
        "source_url": row.get("source_url"),
        "pdf_url": row.get("pdf_url"),
        "citation_count": metadata.get("citation_count"),
        "categories": list(metadata.get("categories") or []),
        "is_open_access": metadata.get("is_open_access"),
        "relevance_score": float(row.get("relevance_score") or 0.0),
        "inclusion_status": str(row.get("inclusion_status") or "candidate"),
        "inclusion_reason": metadata.get("inclusion_reason"),
        "provenance": {
            "source_query": source_query,
            "source_queries": source_queries,
            "source_rank": metadata.get("source_rank"),
            "retrieval_score": float(metadata.get("retrieval_score") or 0.0),
            "retrieval_routes": list(metadata.get("retrieval_routes") or []),
            "rank_observations": list(metadata.get("rank_observations") or []),
        },
        "created_at": str(row["created_at"]),
    }


def _bool_env(name: str, default: bool = False) -> bool:
    raw = str(os.getenv(name, str(default))).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _runtime_capabilities() -> dict[str, Any]:
    openalex_status = api_credential_status("OPENALEX_API_KEY")
    semantic_scholar_status = api_credential_status("SEMANTIC_SCHOLAR_API_KEY")
    llm_route = chat_model_route(default_model="gpt-4.1-mini")
    llm_status = llm_route.credential_status
    openalex_keyed = openalex_status == "configured"
    semantic_scholar_keyed = semantic_scholar_status == "configured"
    semantic_scholar_enabled = _bool_env("SEMANTIC_SCHOLAR_SEARCH_ENABLED", semantic_scholar_keyed)
    llm_configured = llm_route.configured
    warnings: list[str] = []
    if not openalex_keyed and not semantic_scholar_keyed:
        warnings.append("semantic_discovery_credentials_missing")
    if not llm_configured:
        warnings.append("llm_synthesis_disabled_extractive_fallback_active")
    for provider, status in (
        ("openalex", openalex_status),
        ("semantic_scholar", semantic_scholar_status),
        ("llm", llm_status),
    ):
        if status == "invalid":
            warnings.append(f"{provider}_credential_invalid")
    return {
        "quality_mode": "full" if not warnings else "degraded",
        "providers": {
            "openalex": "keyed" if openalex_keyed else f"disabled_{openalex_status}_key",
            "semantic_scholar": (
                "disabled"
                if not semantic_scholar_enabled
                else "keyed"
                if semantic_scholar_keyed
                else f"disabled_{semantic_scholar_status}_key"
            ),
            "crossref": "public",
            "arxiv": "public",
        },
        "claim_generation": "structured_llm" if llm_configured else "extractive_fallback",
        "model_gateway": llm_route.provider,
        "full_text_ingestion": "authorized_open_access_only",
        "warnings": warnings,
    }


def _strict_readiness_missing() -> list[str]:
    missing: list[str] = []
    llm_route = chat_model_route(default_model="gpt-4.1-mini")
    if not llm_route.configured:
        missing.append(llm_route.credential_env)
    if not (api_credential("OPENALEX_API_KEY") or api_credential("SEMANTIC_SCHOLAR_API_KEY")):
        missing.append("OPENALEX_API_KEY|SEMANTIC_SCHOLAR_API_KEY")
    return missing


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    supplied = str(request.headers.get("x-request-id") or "")[:128]
    request_id = supplied if re.fullmatch(r"[A-Za-z0-9_.:-]+", supplied) else uuid4().hex
    request.state.request_id = request_id
    started = perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception:
        ACCESS_LOGGER.exception("request_failed request_id=%s method=%s path=%s", request_id, request.method, request.url.path)
        raise
    finally:
        route = request.scope.get("route")
        route_path = getattr(route, "path", None) or "unmatched"
        observe_http(route_path, request.method, status_code, perf_counter() - started)
        ACCESS_LOGGER.info(
            "request_complete request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            status_code,
            (perf_counter() - started) * 1000,
        )
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


def _submit_research_run(run_id: str, user_id: str) -> str:
    mode = str(os.getenv("RESEARCH_EXECUTION_MODE", "local")).strip().lower()
    if mode == "worker":
        return "durable_worker"
    _RESEARCH_RUN_EXECUTOR.submit(execute_research_run_with_chat_delivery, run_id, user_id)
    return "local_background"


def _session_ttl_hours() -> int:
    try:
        return max(int(os.getenv("SESSION_TTL_HOURS", "168")), 1)
    except ValueError:
        return 168


def _registration_open() -> bool:
    return count_registered_users() == 0 or _bool_env("ALLOW_PUBLIC_REGISTRATION", default=False)


def _runtime_missing_env() -> list[str]:
    missing = []
    llm_route = chat_model_route(default_model="gpt-4.1-mini")
    if not llm_route.configured:
        missing.append(llm_route.credential_env)
    return missing


def _normalize_username(username: str) -> str:
    return str(username or "").strip().lower()


def _validate_credentials_payload(username: str, password: str) -> tuple[str, str]:
    normalized_username = _normalize_username(username)
    if not USERNAME_PATTERN.fullmatch(normalized_username):
        raise HTTPException(
            status_code=422,
            detail="Username must be 3-32 chars and contain only letters, numbers, dot, dash, or underscore.",
        )
    if len(str(password or "")) < 8:
        raise HTTPException(status_code=422, detail="Password must be at least 8 characters.")
    return normalized_username, str(password)


def _hash_password(password: str) -> str:
    salt = os.urandom(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_HASH_ITERATIONS)
    return f"{PASSWORD_HASH_ITERATIONS}${salt.hex()}${derived.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        raw_iterations, salt_hex, digest_hex = str(stored_hash or "").split("$", 2)
        iterations = int(raw_iterations)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except Exception:
        return False

    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(candidate, expected)


def _public_user(user_row: dict[str, Any]) -> dict[str, Any]:
    return {
        "user_id": user_row["user_id"],
        "username": user_row["username"],
        "display_name": user_row.get("display_name"),
        "email": user_row.get("email"),
        "created_at": user_row["created_at"],
    }


def _set_session_cookie(response: Response, session_token: str, expires_at: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_token,
        httponly=True,
        secure=_bool_env("SECURE_SESSION_COOKIES", default=False),
        samesite="lax",
        max_age=_session_ttl_hours() * 3600,
    )
    response.headers["X-Session-Expires-At"] = expires_at


def _clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=SESSION_COOKIE_NAME, samesite="lax")


def _extract_session_token(
    authorization: str | None,
    session_cookie: str | None,
) -> str | None:
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return token.strip()
    if session_cookie:
        return session_cookie.strip()
    return None


def get_current_user(
    authorization: str | None = Header(default=None),
    session_cookie: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
) -> dict[str, Any]:
    session_token = _extract_session_token(authorization, session_cookie)
    if not session_token:
        raise HTTPException(status_code=401, detail="Authentication required.")

    session = get_active_session(session_token)
    if not session:
        raise HTTPException(status_code=401, detail="Session expired or invalid.")

    try:
        touch_user_session(
            session_token,
            previous_last_seen_at=session.get("last_seen_at"),
        )
    except OperationalError:
        # last_seen_at is operational telemetry, not an authentication gate.
        # A valid fixed-expiry session should remain usable while a short
        # SQLite writer is finishing its transaction.
        ACCESS_LOGGER.warning("session_touch_degraded error_type=OperationalError")
    return {
        **session["user"],
        "session_id": session["session_id"],
        "session_expires_at": session["expires_at"],
    }


def _preflight_request(
    query: str,
    user_id: str | None = None,
    thread_id: str | None = None,
) -> tuple[dict[str, Any], float]:
    started_at = perf_counter()
    heuristic_request = build_structured_request(query, {})
    latency = round(perf_counter() - started_at, 4)
    return heuristic_request, latency


def _base_agent_input(query: str, preflight_latency: float, thread_id: str, user_id: str) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage

    return {
        "input": query,
        "user_id": user_id,
        "thread_id": thread_id,
        "user_profile": get_user_profile(user_id),
        "preflight_request": {},
        "messages": [HumanMessage(content=query)],
        "metrics": {"00_Harness_Preflight": preflight_latency},
    }


def _agent_input_with_preflight(
    query: str,
    preflight_latency: float,
    thread_id: str,
    user_id: str,
    preflight_request: dict[str, Any],
) -> dict[str, Any]:
    payload = _base_agent_input(query, preflight_latency, thread_id, user_id)
    payload["preflight_request"] = preflight_request
    return payload


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                parts.append(str(text) if text is not None else json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    if content is None:
        return ""
    return str(content)


def _try_extract_final_answer(messages: list[Any]) -> str:
    from langchain_core.messages import AIMessage

    for message in reversed(messages or []):
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            text = _stringify_content(getattr(message, "content", ""))
            if text:
                return text
    return ""


def _extract_final_answer(messages: list[Any]) -> str:
    captured = _try_extract_final_answer(messages)
    if captured:
        return captured
    return "Analysis completed."


def _truncate(text: str, limit: int = 1200) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + " ..."


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n"


def _format_stream_error(
    exc: Exception,
    stage: str,
    *,
    support_id: str | None = None,
) -> dict[str, Any]:
    error = public_error(exc, operation=stage)
    payload = {
        "stage": stage,
        "error_type": error.category,
        "detail": error.detail,
        "retryable": error.retryable,
    }
    if support_id:
        payload["support_id"] = support_id
    return payload


def _lock_for_thread(thread_id: str) -> threading.Lock:
    with _THREAD_RUN_LOCKS_GUARD:
        lock = _THREAD_RUN_LOCKS.get(thread_id)
        if lock is None:
            lock = threading.Lock()
            _THREAD_RUN_LOCKS[thread_id] = lock
        return lock


def _locked_stream(thread_id: str, stream: Iterator[str], lock: threading.Lock) -> Iterator[str]:
    try:
        yield from stream
    finally:
        lock.release()


def _request_trace_fields(request: dict[str, Any] | None) -> dict[str, Any]:
    request = request or {}
    return {
        "intent": request.get("intent"),
        "topic": request.get("topic"),
        "paper_title": request.get("paper_title"),
        "author": request.get("author"),
        "organization": request.get("organization"),
        "year": request.get("year"),
        "category": request.get("category"),
        "citation_count": request.get("citation_count"),
        "count": request.get("count"),
        "final_mode": request.get("final_mode"),
    }


def _build_preflight_trace(
    query: str,
    preflight_request: dict[str, Any] | None,
    preflight_latency: float,
) -> dict[str, Any]:
    request = preflight_request or {}
    risk_flags = list(request.get("risk_flags") or [])
    inherited = bool(
        request.get("context_source_query")
        or "context_inherited_from_previous_turn" in risk_flags
        or "context_available_from_previous_turn" in risk_flags
    )
    return {
        "stage": "preflight",
        "decision": "clarify" if request.get("intent") == "clarify" else "call_agent",
        "query": query,
        "fields": _request_trace_fields(request),
        "risk_flags": risk_flags,
        "inherited_context": inherited,
        "context_source_query": request.get("context_source_query"),
        "normalization_trace": list(request.get("normalization_trace") or []),
        "latency_seconds": preflight_latency,
    }


def _build_planner_trace(normalized_request: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage": "planner",
        "decision": normalized_request.get("intent"),
        "fields": _request_trace_fields(normalized_request),
        "risk_flags": list(normalized_request.get("risk_flags") or []),
        "normalization_trace": list(normalized_request.get("normalization_trace") or []),
    }


def _build_tool_trace(detail: str) -> dict[str, Any]:
    detail = str(detail or "")
    return {
        "stage": "tools",
        "decision": "retrieval_empty" if "No papers were found" in detail else "retrieval_returned",
        "has_ranked_results": "ranked_results:" in detail,
        "retrieval_empty": "No papers were found" in detail,
        "used_relaxed_organization_fallback": "unverified_relaxed_fallback" in detail,
        "preview": _truncate(detail, limit=500),
    }


def _resolve_thread_for_user(user_id: str, requested_thread_id: str | None, query: str) -> dict[str, Any]:
    if requested_thread_id:
        thread = get_chat_thread_for_user(user_id, requested_thread_id)
        if not thread:
            raise HTTPException(status_code=404, detail="Chat thread not found.")
        updated_thread = update_chat_thread_activity(requested_thread_id, query=query)
        return updated_thread or thread

    return create_chat_thread(
        user_id=user_id,
        title=derive_thread_title(query),
        last_query=query,
    )


def _persist_user_message(user_id: str, thread_id: str, query: str) -> dict[str, Any]:
    return save_chat_message(
        user_id=user_id,
        thread_id=thread_id,
        role="user",
        content=query,
    )


def _persist_assistant_message(
    user_id: str,
    thread_id: str,
    answer: str,
    metrics: dict[str, Any],
    status: str,
) -> dict[str, Any]:
    return save_chat_message(
        user_id=user_id,
        thread_id=thread_id,
        role="assistant",
        content=answer,
        metrics=metrics,
        status=status,
    )


def _recover_agent_result(
    executor: Any,
    *,
    query: str,
    preflight_latency: float,
    thread_id: str,
    user_id: str,
    preflight_request: dict[str, Any],
    config: dict[str, Any],
    stream_started: bool,
) -> tuple[dict[str, Any], str]:
    """Bounded recovery for a failed LangGraph stream.

    A failed superstep is first resumed from its durable checkpoint.  If that
    cannot produce an answer, one clean recovery execution uses a separate
    checkpoint namespace while retaining the original Thread memory scope.
    """

    failures: list[Exception] = []
    if stream_started:
        try:
            resumed = executor.invoke(None, config=config)
            if isinstance(resumed, dict) and _try_extract_final_answer(resumed.get("messages", [])):
                return resumed, "checkpoint_resume"
        except Exception as exc:
            failures.append(exc)

    recovery_config = {
        "configurable": {
            "thread_id": f"{thread_id}:recovery:{uuid4().hex[:12]}",
        }
    }
    try:
        recovered = executor.invoke(
            _agent_input_with_preflight(
                query,
                preflight_latency,
                thread_id,
                user_id,
                preflight_request,
            ),
            config=recovery_config if stream_started else config,
        )
        if not isinstance(recovered, dict):
            raise RuntimeError("Agent recovery returned an invalid state.")
        return recovered, "clean_retry" if stream_started else "non_streaming_fallback"
    except Exception as exc:
        failures.append(exc)
        raise failures[-1]


def _stream_updates(
    current_user_id: str,
    current_thread_id: str,
    query: str,
    preflight_latency: float,
    preflight_request: dict[str, Any] | None = None,
    support_id: str | None = None,
) -> Iterator[str]:
    metrics: dict[str, Any] = {"00_Harness_Preflight": preflight_latency}
    decision_trace: list[dict[str, Any]] = [
        _build_preflight_trace(query, preflight_request or {}, preflight_latency)
    ]
    metrics["decision_trace"] = decision_trace
    status = "success"
    final_answer = ""
    config = {"configurable": {"thread_id": current_thread_id}}
    stream_started = False
    support_id = support_id or f"thread-{current_thread_id[:12]}"
    last_node = "preflight"

    yield _sse_event(
        "status",
        {
            "stage": "preflight",
            "label": "Harness preflight completed",
            "state": "running",
            "detail": _truncate(
                f"thread_id={current_thread_id} | preflight={json.dumps(preflight_request or {}, ensure_ascii=False)}",
                limit=1800,
            ),
        },
    )
    yield _sse_event(
        "trace",
        {
            "trace": decision_trace[-1],
        },
    )

    try:
        executor = get_agent_executor()
        for chunk in executor.stream(
            _agent_input_with_preflight(
                query,
                preflight_latency,
                current_thread_id,
                current_user_id,
                preflight_request or {},
            ),
            config=config,
            stream_mode="updates",
        ):
            stream_started = True
            if not isinstance(chunk, dict):
                continue

            for node_name, node_payload in chunk.items():
                if not isinstance(node_payload, dict):
                    continue
                last_node = str(node_name)

                node_metrics = node_payload.get("metrics", {})
                if isinstance(node_metrics, dict):
                    metrics.update(node_metrics)

                if node_name == "memory_router":
                    candidates = node_payload.get("memory_candidates", [])
                    recalled = node_payload.get("recalled_memories", [])
                    candidate_preview = ", ".join(
                        [
                            f"{item.get('memory_id')}({item.get('score', 0.0):.2f}/{item.get('storage_tier', 'salient')})"
                            for item in candidates[:3]
                        ]
                    ) or "none"
                    recalled_preview = ", ".join(item.get("memory_id", "unknown") for item in recalled[:2]) or "none"
                    yield _sse_event(
                        "update",
                        {
                            "node": "memory_router",
                            "label": "Memory router evaluated prior turns",
                            "detail": f"candidates={candidate_preview} | recalled={recalled_preview}",
                        },
                    )
                elif node_name == "planner":
                    normalized = node_payload.get("normalized_request", {})
                    planner_trace = _build_planner_trace(normalized)
                    decision_trace.append(planner_trace)
                    metrics["decision_trace"] = decision_trace
                    yield _sse_event(
                        "trace",
                        {
                            "trace": planner_trace,
                        },
                    )
                    yield _sse_event(
                        "update",
                        {
                            "node": "planner",
                            "label": "Planner normalized the request",
                            "detail": _truncate(
                                json.dumps(
                                    normalized,
                                    ensure_ascii=False,
                                ),
                                limit=1500,
                            ),
                        },
                    )
                elif node_name == "executor":
                    messages = node_payload.get("messages", [])
                    message = messages[-1] if messages else None
                    goal = _stringify_content(getattr(message, "content", ""))
                    tool_calls = getattr(message, "tool_calls", []) or []
                    tool_names = [call.get("name", "tool") for call in tool_calls if isinstance(call, dict)]
                    detail = goal or "Executor prepared the next step."
                    if tool_names:
                        detail = f"{detail} | tool_calls={', '.join(tool_names)}"
                    yield _sse_event(
                        "update",
                        {
                            "node": "executor",
                            "label": "Executor scheduled the next action",
                            "detail": _truncate(detail),
                        },
                    )
                elif node_name == "tools":
                    messages = node_payload.get("messages", [])
                    tool_message = messages[-1] if messages else None
                    preview = _truncate(_stringify_content(getattr(tool_message, "content", "")), limit=1600)
                    tool_trace = _build_tool_trace(preview)
                    decision_trace.append(tool_trace)
                    metrics["decision_trace"] = decision_trace
                    yield _sse_event(
                        "trace",
                        {
                            "trace": tool_trace,
                        },
                    )
                    yield _sse_event(
                        "update",
                        {
                            "node": "tools",
                            "label": "Tool execution returned",
                            "detail": preview or "Tool execution completed.",
                        },
                    )
                elif node_name == "observer":
                    past_steps = node_payload.get("past_steps", [])
                    if past_steps:
                        yield _sse_event(
                            "update",
                            {
                                "node": "observer",
                                "label": "Observer recorded the latest result",
                                "detail": _truncate(str(past_steps[-1]), limit=1200),
                            },
                        )
                elif node_name == "synthesizer":
                    messages = node_payload.get("messages", [])
                    final_answer = _extract_final_answer(messages)
                    synthesis_trace = {
                        "stage": "synthesizer",
                        "decision": "answer_generated" if final_answer else "answer_missing",
                        "answer_chars": len(final_answer or ""),
                    }
                    decision_trace.append(synthesis_trace)
                    metrics["decision_trace"] = decision_trace
                    yield _sse_event(
                        "trace",
                        {
                            "trace": synthesis_trace,
                        },
                    )
                    yield _sse_event(
                        "answer",
                        {
                            "answer": final_answer,
                        },
                    )
                elif node_name == "memory_writer":
                    memory_status = str(node_payload.get("memory_write_status") or "unknown")
                    written_memory = node_payload.get("written_memory") or {}
                    metrics["memory_write_status"] = memory_status
                    labels = {
                        "stored": "Conversation memory stored",
                        "disabled": "Conversation memory disabled",
                        "disabled_by_user": "Conversation memory disabled by user",
                        "skipped_empty_turn": "Conversation memory skipped",
                        "degraded": "Conversation memory unavailable",
                    }
                    yield _sse_event(
                        "update",
                        {
                            "node": "memory_writer",
                            "label": labels.get(memory_status, "Conversation memory evaluated"),
                            "detail": (
                                f"scope={written_memory.get('memory_scope', 'thread')} | "
                                f"kind={written_memory.get('memory_kind', 'episodic')}"
                                if memory_status == "stored"
                                else f"status={memory_status}"
                            ),
                        },
                    )
    except Exception as stream_exc:
        metrics["stream_failure"] = {
            "stage": "agent_stream",
            "last_node": last_node,
            "error_type": type(stream_exc).__name__,
            "support_id": support_id,
        }
        ACCESS_LOGGER.error(
            "agent_stream_failed support_id=%s thread_id=%s last_node=%s stream_started=%s answer_captured=%s error_type=%s",
            support_id,
            current_thread_id,
            last_node,
            stream_started,
            bool(final_answer),
            type(stream_exc).__name__,
        )
        if final_answer:
            metrics["stream_recovery"] = "answer_preserved"
            yield _sse_event(
                "update",
                {
                    "node": "system",
                    "label": "回答已生成；后处理已降级",
                    "support_id": support_id,
                },
            )
        else:
            try:
                executor = get_agent_executor()
                result, recovery_mode = _recover_agent_result(
                    executor,
                    query=query,
                    preflight_latency=preflight_latency,
                    thread_id=current_thread_id,
                    user_id=current_user_id,
                    preflight_request=preflight_request or {},
                    config=config,
                    stream_started=stream_started,
                )
                metrics.update(result.get("metrics", {}))
                final_answer = _try_extract_final_answer(result.get("messages", []))
                if not final_answer:
                    raise RuntimeError("Agent recovery completed without a final answer.")
                recovery_trace = {
                    "stage": "stream_recovery",
                    "decision": recovery_mode,
                    "support_id": support_id,
                }
                decision_trace.append(recovery_trace)
                metrics["decision_trace"] = decision_trace
                metrics["stream_recovery"] = recovery_mode
                yield _sse_event(
                    "update",
                    {
                        "node": "system",
                        "label": "连接波动已自动恢复",
                        "support_id": support_id,
                    },
                )
                yield _sse_event("answer", {"answer": final_answer})
            except Exception as fallback_exc:
                status = "error"
                metrics["stream_recovery"] = "failed"
                metrics["stream_recovery_error_type"] = type(fallback_exc).__name__
                ACCESS_LOGGER.error(
                    "agent_stream_recovery_failed support_id=%s thread_id=%s error_type=%s",
                    support_id,
                    current_thread_id,
                    type(fallback_exc).__name__,
                )
                failure_answer = (
                    f"这次处理没有完成。请直接重试；如果仍然失败，请提供支持编号 `{support_id}`。"
                    if re.search(r"[\u4e00-\u9fff]", query)
                    else f"This request did not complete. Please retry; if it still fails, provide support ID `{support_id}`."
                )
                _persist_assistant_message(
                    current_user_id,
                    current_thread_id,
                    failure_answer,
                    metrics,
                    "error",
                )
                yield _sse_event(
                    "error",
                    _format_stream_error(
                        fallback_exc,
                        "agent_stream_recovery",
                        support_id=support_id,
                    ),
                )

    if not final_answer and status != "error":
        status = "partial"
        final_answer = "Analysis completed, but no final synthesized answer was captured from the stream."
        partial_trace = {
            "stage": "finalizer",
            "decision": "partial_no_final_answer",
        }
        decision_trace.append(partial_trace)
        metrics["decision_trace"] = decision_trace

    if status != "error":
        _persist_assistant_message(current_user_id, current_thread_id, final_answer, metrics, status)
        yield _sse_event(
            "final",
            {
                "thread_id": current_thread_id,
                "answer": final_answer,
                "metrics": metrics,
                "status": status,
            },
        )


def _invoke_once(req: ResearchRequest, current_user: dict[str, Any]) -> ResearchResponse:
    thread = _resolve_thread_for_user(current_user["user_id"], req.thread_id, req.query)
    current_thread_id = thread["thread_id"]
    heuristic_request, preflight_latency = _preflight_request(
        req.query,
        user_id=current_user["user_id"],
        thread_id=current_thread_id,
    )
    _persist_user_message(current_user["user_id"], current_thread_id, req.query)
    config = {"configurable": {"thread_id": current_thread_id}}

    if heuristic_request["intent"] == "clarify":
        decision_trace = [_build_preflight_trace(req.query, heuristic_request, preflight_latency)]
        metrics = {
            "00_Harness_Preflight": preflight_latency,
            "decision_trace": decision_trace,
        }
        _persist_assistant_message(
            current_user["user_id"],
            current_thread_id,
            heuristic_request["response"],
            metrics,
            "clarify",
        )
        return ResearchResponse(
            thread_id=current_thread_id,
            answer=heuristic_request["response"],
            metrics=metrics,
            status="clarify",
        )

    result = get_agent_executor().invoke(
        _agent_input_with_preflight(
            req.query,
            preflight_latency,
            current_thread_id,
            current_user["user_id"],
            heuristic_request,
        ),
        config=config,
    )
    answer = _extract_final_answer(result.get("messages", []))
    metrics = result.get("metrics", {})
    metrics["decision_trace"] = [
        _build_preflight_trace(req.query, heuristic_request, preflight_latency),
        _build_planner_trace(result.get("normalized_request", {}) or heuristic_request),
        {
            "stage": "finalizer",
            "decision": "answer_generated" if answer else "answer_missing",
            "answer_chars": len(answer or ""),
        },
    ]
    _persist_assistant_message(current_user["user_id"], current_thread_id, answer, metrics, "success")
    return ResearchResponse(
        thread_id=current_thread_id,
        answer=answer,
        metrics=metrics,
        status="success",
    )


@app.get("/")
def read_root():
    return {
        "status": "Online",
        "service": "DeepResearch AI Engine",
        "version": app.version,
        "storage_backend": get_storage_backend(),
        "registration_open": _registration_open(),
    }


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "service": "DeepResearch AI Engine",
        "version": app.version,
    }


@app.get("/app", response_class=HTMLResponse)
def fallback_app():
    if not FALLBACK_UI_PATH.exists():
        raise HTTPException(status_code=404, detail="Fallback UI file not found.")
    return HTMLResponse(FALLBACK_UI_PATH.read_text(encoding="utf-8"))


@app.get("/chat", response_class=HTMLResponse)
def chat_workspace():
    if not CHAT_WORKSPACE_PATH.exists():
        raise HTTPException(status_code=404, detail="Chat workspace file not found.")
    return HTMLResponse(CHAT_WORKSPACE_PATH.read_text(encoding="utf-8"))


@app.get("/research", response_class=HTMLResponse)
def research_workbench():
    if not RESEARCH_WORKBENCH_PATH.exists():
        raise HTTPException(status_code=404, detail="Research workbench file not found.")
    return HTMLResponse(RESEARCH_WORKBENCH_PATH.read_text(encoding="utf-8"))


@app.get("/readyz")
def readyz():
    missing = _strict_readiness_missing() if _bool_env("STRICT_PRODUCTION_READINESS", False) else []
    if missing:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "reason": "missing_runtime_config",
                "missing": missing,
            },
        )

    try:
        ensure_structured_storage_ready()
    except Exception as exc:
        ACCESS_LOGGER.error("readiness storage check failed error_type=%s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "reason": "storage_unavailable",
            },
        ) from exc

    return {
        "status": "ready",
        "service": "DeepResearch AI Engine",
        "version": app.version,
        "storage_backend": get_storage_backend(),
        "registration_open": _registration_open(),
        "capabilities": _runtime_capabilities(),
    }


@app.get("/v2/system/capabilities")
def system_capabilities():
    """Expose effective quality capabilities without returning any secret values."""

    return _runtime_capabilities()


@app.get("/metrics")
def prometheus_metrics(authorization: str | None = Header(default=None)):
    expected = os.getenv("METRICS_BEARER_TOKEN", "").strip()
    if expected:
        supplied = str(authorization or "")
        if not supplied.startswith("Bearer ") or not hmac.compare_digest(supplied[7:], expected):
            raise HTTPException(status_code=401, detail="Metrics authentication required.")
    payload, content_type = metrics_payload()
    return Response(content=payload, media_type=content_type)


@app.post("/auth/register", response_model=AuthResponse)
def register(request: RegisterRequest, response: Response):
    if not _registration_open():
        raise HTTPException(status_code=403, detail="Public registration is disabled.")

    username, password = _validate_credentials_payload(request.username, request.password)
    try:
        user = create_user(
            username=username,
            password_hash=_hash_password(password),
            display_name=request.display_name,
            email=request.email,
        )
    except ValueError as exc:
        if str(exc) == "username_already_exists":
            raise HTTPException(status_code=409, detail="Username already exists.") from exc
        raise

    session = create_user_session(user["user_id"], ttl_hours=_session_ttl_hours())
    _set_session_cookie(response, session["session_id"], session["expires_at"])
    return {
        "user": _public_user(user),
        "session_token": session["session_id"],
        "expires_at": session["expires_at"],
    }


@app.post("/auth/login", response_model=AuthResponse)
def login(request: LoginRequest, response: Response):
    username, password = _validate_credentials_payload(request.username, request.password)
    user = get_user_by_username(username)
    if not user or not _verify_password(password, user.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    session = create_user_session(user["user_id"], ttl_hours=_session_ttl_hours())
    _set_session_cookie(response, session["session_id"], session["expires_at"])
    return {
        "user": _public_user(user),
        "session_token": session["session_id"],
        "expires_at": session["expires_at"],
    }


@app.post("/auth/logout")
def logout(
    response: Response,
    authorization: str | None = Header(default=None),
    session_cookie: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
):
    session_token = _extract_session_token(authorization, session_cookie)
    if session_token:
        delete_user_session(session_token)
    _clear_session_cookie(response)
    return {"status": "logged_out"}


@app.get("/auth/me", response_model=UserResponse)
def me(current_user: dict[str, Any] = Depends(get_current_user)):
    return _public_user(current_user)


@app.get("/v2/projects")
def list_research_projects(current_user: dict[str, Any] = Depends(get_current_user)):
    """List durable research projects, separate from chat threads."""
    return list_research_projects_for_user(current_user["user_id"])


@app.post("/v2/projects", status_code=201)
def create_research_project_endpoint(
    request: CreateResearchProjectRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    if not request.research_question.strip():
        raise HTTPException(status_code=422, detail="research_question must not be empty.")
    return create_research_project(
        user_id=current_user["user_id"],
        title=request.title,
        research_question=request.research_question,
        scope=request.scope.model_dump(mode="json") if request.scope else {},
    )


@app.get("/v2/projects/{project_id}")
def get_research_project(project_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    project = get_research_project_for_user(project_id, current_user["user_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Research project not found.")
    return project


@app.get("/v2/projects/{project_id}/research-runs")
def get_project_research_runs(project_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    project = get_research_project_for_user(project_id, current_user["user_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Research project not found.")
    return list_project_runs(project_id, current_user["user_id"])


@app.post("/v2/projects/{project_id}/research-runs", status_code=202)
def start_research_run(
    project_id: str,
    request: CreateResearchRunRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    project = get_research_project_for_user(project_id, current_user["user_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Research project not found.")
    query = (request.query or project["research_question"]).strip()
    normalized, plan = build_project_plan(query)
    if normalized.get("intent") != "search_papers":
        raise HTTPException(
            status_code=422,
            detail={"message": "A paper-search research question is required.", "normalized_request": normalized},
        )
    if request.wait and not request.approve_plan:
        raise HTTPException(status_code=422, detail="wait=true requires approve_plan=true.")
    initial_status = "queued" if request.approve_plan else "awaiting_plan_approval"
    run = create_research_run(
        project_id,
        current_user["user_id"],
        query,
        plan,
        status=initial_status,
        scope=dict(project.get("scope") or {}),
    )
    if not request.approve_plan:
        return {**run, "execution": "awaiting_plan_approval", "normalized_request": normalized}
    if request.wait:
        execute_research_run_with_chat_delivery(run["run_id"], current_user["user_id"])
        completed = get_research_run_for_user(run["run_id"], current_user["user_id"])
        return {**(completed or run), "execution": "inline"}
    execution = _submit_research_run(run["run_id"], current_user["user_id"])
    return {**run, "execution": execution}


@app.patch("/v2/research-runs/{run_id}/plan")
def update_research_plan(
    run_id: str,
    request: UpdateResearchPlanRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    run = get_research_run_for_user(run_id, current_user["user_id"])
    if not run:
        raise HTTPException(status_code=404, detail="Research run not found.")
    if not request.research_plan:
        raise HTTPException(status_code=422, detail="research_plan must contain at least one step.")
    try:
        validate_project_execution_plan(request.research_plan)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    updated = update_research_run_plan(
        run_id,
        current_user["user_id"],
        request.research_plan,
        approve=request.approve,
    )
    if not updated:
        raise HTTPException(status_code=409, detail=f"Run in status {run['status']} cannot update its plan.")
    execution = "awaiting_plan_approval"
    if request.approve:
        execution = _submit_research_run(run_id, current_user["user_id"])
    return {**updated, "execution": execution}


@app.get("/v2/research-runs/{run_id}")
def get_research_run(run_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    run = get_research_run_for_user(run_id, current_user["user_id"])
    if not run:
        raise HTTPException(status_code=404, detail="Research run not found.")
    return run


@app.get("/v2/research-runs/{run_id}/events")
def get_research_run_events(run_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    run = get_research_run_for_user(run_id, current_user["user_id"])
    if not run:
        raise HTTPException(status_code=404, detail="Research run not found.")
    return list_research_run_events(run_id, current_user["user_id"])


@app.get("/v2/research-runs/{run_id}/events/stream")
def stream_research_run_events(
    run_id: str,
    after: int = 0,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    run = get_research_run_for_user(run_id, current_user["user_id"])
    if not run:
        raise HTTPException(status_code=404, detail="Research run not found.")

    def generate() -> Iterator[str]:
        cursor = max(after, 0)
        idle_polls = 0
        while True:
            events = list_research_run_events_after(run_id, current_user["user_id"], cursor)
            for event in events:
                cursor = int(event["sequence_no"])
                yield _sse_event(
                    "research_event",
                    {
                        "id": cursor,
                        "type": event["event_type"],
                        "payload": event["payload"],
                        "created_at": event["created_at"],
                    },
                )
            latest = get_research_run_for_user(run_id, current_user["user_id"])
            if latest and latest.get("status") in {"completed", "failed", "cancelled"} and not events:
                yield _sse_event("research_stream_end", {"run_id": run_id, "status": latest["status"], "last_event_id": cursor})
                return
            if events:
                idle_polls = 0
            else:
                idle_polls += 1
                if idle_polls % 20 == 0:
                    yield ": keep-alive\n\n"
            time.sleep(0.5)

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/v2/research-runs/{run_id}/steps")
def get_research_run_steps(run_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    run = get_research_run_for_user(run_id, current_user["user_id"])
    if not run:
        raise HTTPException(status_code=404, detail="Research run not found.")
    return list_research_run_steps(run_id, current_user["user_id"])


@app.get(
    "/v2/research-runs/{run_id}/papers",
    response_model=list[ResearchPaperResponse],
)
def get_research_run_papers(
    run_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    """Return one frozen paper set without mixing assets from earlier Runs."""

    run = get_research_run_for_user(run_id, current_user["user_id"])
    if not run:
        raise HTTPException(status_code=404, detail="Research run not found.")
    rows = list_run_papers(run_id, current_user["user_id"])
    return [
        _research_paper_response(row, final_rank=index)
        for index, row in enumerate(rows, start=1)
    ]


@app.post("/v2/research-runs/{run_id}/cancel", status_code=202)
def cancel_research_run(run_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    run = get_research_run_for_user(run_id, current_user["user_id"])
    if not run:
        raise HTTPException(status_code=404, detail="Research run not found.")
    if not request_research_run_cancel(run_id, current_user["user_id"]):
        raise HTTPException(status_code=409, detail=f"Run in status {run['status']} cannot be cancelled.")
    return {"run_id": run_id, "status": "cancel_requested"}


@app.post("/v2/research-runs/{run_id}/resume", status_code=202)
def resume_failed_research_run(run_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    run = get_research_run_for_user(run_id, current_user["user_id"])
    if not run:
        raise HTTPException(status_code=404, detail="Research run not found.")
    resumed = resume_research_run(run_id, current_user["user_id"])
    if not resumed:
        raise HTTPException(status_code=409, detail=f"Run in status {run['status']} cannot be resumed.")
    execution = _submit_research_run(run_id, current_user["user_id"])
    return {**resumed, "execution": execution}


@app.get("/v2/projects/{project_id}/papers")
def get_project_papers(project_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    project = get_research_project_for_user(project_id, current_user["user_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Research project not found.")
    return list_project_papers(project_id, current_user["user_id"])


@app.get("/v2/projects/{project_id}/evidence")
def get_project_evidence(project_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    project = get_research_project_for_user(project_id, current_user["user_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Research project not found.")
    return list_project_evidence(project_id, current_user["user_id"])


@app.get("/v2/projects/{project_id}/documents")
def get_project_documents(project_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    project = get_research_project_for_user(project_id, current_user["user_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Research project not found.")
    return list_project_documents(project_id, current_user["user_id"])


@app.get("/v2/projects/{project_id}/reports")
def get_project_reports(project_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    project = get_research_project_for_user(project_id, current_user["user_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Research project not found.")
    return list_project_reports(project_id, current_user["user_id"])


@app.get("/v2/projects/{project_id}/reports/{report_id}/export")
def export_project_report(
    project_id: str,
    report_id: str,
    format: str = "markdown",
    current_user: dict[str, Any] = Depends(get_current_user),
):
    selected = str(format or "").casefold()
    if selected not in EXPORT_FORMATS:
        raise HTTPException(status_code=422, detail={"message": "Unsupported report format.", "allowed": sorted(EXPORT_FORMATS)})
    report = get_project_report_for_user(project_id, report_id, current_user["user_id"])
    if not report:
        raise HTTPException(status_code=404, detail="Research report not found.")
    payload, media_type, filename = export_report(report, selected)
    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/v2/projects/{project_id}/evidence-matrix")
def get_project_evidence_matrix(project_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    project = get_research_project_for_user(project_id, current_user["user_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Research project not found.")
    return list_project_matrix(project_id, current_user["user_id"])


@app.get("/v2/projects/{project_id}/claims")
def get_project_claims(project_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    project = get_research_project_for_user(project_id, current_user["user_id"])
    if not project:
        raise HTTPException(status_code=404, detail="Research project not found.")
    return list_project_claims(project_id, current_user["user_id"])


@app.get("/v1/threads", response_model=list[ThreadResponse])
def list_threads(current_user: dict[str, Any] = Depends(get_current_user)):
    return list_chat_threads_for_user(current_user["user_id"])


@app.post("/v1/threads", response_model=ThreadResponse)
def create_thread(req: CreateThreadRequest, current_user: dict[str, Any] = Depends(get_current_user)):
    thread = create_chat_thread(
        user_id=current_user["user_id"],
        title=req.title or "New chat",
    )
    return {**thread, "message_count": 0}


@app.patch("/v1/threads/{thread_id}", response_model=ThreadResponse)
def update_thread(
    thread_id: str,
    req: UpdateThreadRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    title = " ".join(str(req.title or "").split()).strip()
    if not title or len(title) > 80:
        raise HTTPException(status_code=422, detail="Thread title must be between 1 and 80 characters.")
    thread = update_chat_thread_title_for_user(current_user["user_id"], thread_id, title)
    if not thread:
        raise HTTPException(status_code=404, detail="Chat thread not found.")
    listed = next(
        (
            item
            for item in list_chat_threads_for_user(current_user["user_id"])
            if item["thread_id"] == thread_id
        ),
        None,
    )
    return listed or {**thread, "message_count": 0}


@app.get("/v1/threads/{thread_id}/messages", response_model=list[ChatMessageResponse])
def get_thread_messages(thread_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    thread = get_chat_thread_for_user(current_user["user_id"], thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Chat thread not found.")
    return list_chat_messages_for_user(current_user["user_id"], thread_id)


@app.get("/v1/threads/{thread_id}/context")
def get_thread_context(thread_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    user_id = current_user["user_id"]
    thread = get_chat_thread_for_user(user_id, thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Chat thread not found.")
    profile = get_user_profile(user_id)
    recent_messages = list_chat_messages_for_user(user_id, thread_id, limit=12)
    thread_memories = list_turn_memories_for_user(
        user_id,
        scope="thread",
        thread_id=thread_id,
        limit=20,
    )
    global_memories = (
        list_turn_memories_for_user(user_id, scope="global", limit=20)
        if profile.get("memory_enabled") and profile.get("cross_thread_enabled")
        else []
    )
    preview_parts = [item["summary"] for item in thread_memories[:3] if item.get("summary")]
    if not preview_parts:
        preview_parts = [
            _truncate(item.get("content", ""), limit=180)
            for item in recent_messages[-4:]
            if item.get("content")
        ]
    return {
        "thread": thread,
        "context_preview": "\n".join(preview_parts),
        "recent_messages": recent_messages,
        "thread_memories": thread_memories,
        "global_memories": global_memories,
        "memory_policy": {
            "memory_enabled": bool(profile.get("memory_enabled")),
            "cross_thread_enabled": bool(profile.get("cross_thread_enabled")),
            "auto_memory_enabled": bool(profile.get("auto_memory_enabled")),
            "cross_thread_rule": "Only memories explicitly scoped as global may cross threads.",
        },
    }


@app.delete("/v1/threads/{thread_id}", response_model=DeleteThreadResponse)
def delete_thread(
    thread_id: str,
    forget_saved_memories: bool = False,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    user_id = current_user["user_id"]
    if not get_chat_thread_for_user(user_id, thread_id):
        raise HTTPException(status_code=404, detail="Chat thread not found.")
    delete_thread_memories_for_user(
        user_id,
        thread_id,
        include_global=forget_saved_memories,
    )
    deleted = delete_chat_thread_for_user(user_id, thread_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat thread not found.")
    return {"status": "deleted", "thread_id": thread_id}


@app.get("/v1/profile")
def get_profile(current_user: dict[str, Any] = Depends(get_current_user)):
    return get_user_profile(current_user["user_id"])


@app.patch("/v1/profile")
def update_profile(
    req: UpdateProfileRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    current = get_user_profile(current_user["user_id"])
    updates = req.model_dump(exclude_unset=True)
    try:
        profile_payload = {
            "preferred_name": _profile_text(
                updates.get("preferred_name", current.get("preferred_name")),
                field="preferred_name",
                limit=80,
            ),
            "preferred_language": _profile_text(
                updates.get("preferred_language", current.get("preferred_language") or "auto"),
                field="preferred_language",
                limit=32,
            ) or "auto",
            "response_style": _profile_text(
                updates.get("response_style", current.get("response_style")),
                field="response_style",
                limit=300,
            ),
            "research_interests": _profile_list(
                updates.get("research_interests", current.get("research_interests", [])),
                field="research_interests",
                max_items=20,
                item_limit=100,
            ),
            "stable_facts": _profile_list(
                updates.get("stable_facts", current.get("stable_facts", [])),
                field="stable_facts",
                max_items=20,
                item_limit=240,
            ),
            "custom_instructions": _profile_text(
                updates.get("custom_instructions", current.get("custom_instructions")),
                field="custom_instructions",
                limit=2000,
            ),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return upsert_user_profile(
        current_user["user_id"],
        profile_payload,
        memory_enabled=bool(updates.get("memory_enabled", current.get("memory_enabled", True))),
        cross_thread_enabled=bool(
            updates.get("cross_thread_enabled", current.get("cross_thread_enabled", True))
        ),
        auto_memory_enabled=bool(
            updates.get("auto_memory_enabled", current.get("auto_memory_enabled", True))
        ),
    )


@app.get("/v1/memories")
def list_memories(
    scope: str = "all",
    thread_id: Optional[str] = None,
    memory_kind: Optional[str] = None,
    q: Optional[str] = None,
    limit: int = 100,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    normalized_scope = str(scope or "all").strip().lower()
    if normalized_scope not in {"all", *MEMORY_SCOPES}:
        raise HTTPException(status_code=422, detail="scope must be all, thread, or global")
    if thread_id and not get_chat_thread_for_user(current_user["user_id"], thread_id):
        raise HTTPException(status_code=404, detail="Chat thread not found.")
    normalized_kind = str(memory_kind or "").strip().lower() or None
    if normalized_kind and normalized_kind not in MEMORY_KINDS:
        raise HTTPException(status_code=422, detail="Unsupported memory kind.")
    return list_turn_memories_for_user(
        current_user["user_id"],
        scope=normalized_scope,
        thread_id=thread_id,
        memory_kind=normalized_kind,
        query=q,
        limit=limit,
    )


@app.post("/v1/memories", status_code=201)
def create_memory(
    req: CreateMemoryRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    if req.thread_id and not get_chat_thread_for_user(current_user["user_id"], req.thread_id):
        raise HTTPException(status_code=404, detail="Chat thread not found.")
    try:
        return create_manual_memory(
            current_user["user_id"],
            req.summary,
            thread_id=req.thread_id,
            memory_kind=req.memory_kind,
            memory_scope=req.memory_scope,
            importance_score=req.importance_score,
            is_pinned=req.is_pinned,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.patch("/v1/memories/{memory_id}")
def update_memory(
    memory_id: str,
    req: UpdateMemoryRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    updates = req.model_dump(exclude_unset=True)
    target_thread_id = str(updates.get("thread_id") or "").strip()
    if target_thread_id and not get_chat_thread_for_user(current_user["user_id"], target_thread_id):
        raise HTTPException(status_code=404, detail="Chat thread not found.")
    try:
        memory = update_turn_memory_for_user(current_user["user_id"], memory_id, updates)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return memory


@app.delete("/v1/memories/{memory_id}")
def delete_memory(memory_id: str, current_user: dict[str, Any] = Depends(get_current_user)):
    if not delete_turn_memory_for_user(current_user["user_id"], memory_id):
        raise HTTPException(status_code=404, detail="Memory not found.")
    return {"status": "deleted", "memory_id": memory_id}


@app.post("/v1/chat", response_model=ResearchResponse)
async def chat_with_agent(req: ResearchRequest, current_user: dict[str, Any] = Depends(get_current_user)):
    try:
        return _invoke_once(req, current_user)
    except RuntimeError as exc:
        error = public_error(exc, operation="chat request")
        raise HTTPException(status_code=503, detail=error.__dict__) from exc
    except HTTPException:
        raise
    except Exception as exc:
        ACCESS_LOGGER.error("chat request failed error_type=%s", type(exc).__name__)
        error = public_error(exc, operation="chat request")
        raise HTTPException(status_code=500, detail=error.__dict__) from exc


@app.post("/v1/chat/stream")
async def chat_with_agent_stream(
    req: ResearchRequest,
    http_request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    thread = _resolve_thread_for_user(current_user["user_id"], req.thread_id, req.query)
    current_thread_id = thread["thread_id"]
    thread_lock = _lock_for_thread(current_thread_id)
    if not thread_lock.acquire(blocking=False):
        return StreamingResponse(
            iter(
                [
                    _sse_event(
                        "error",
                        {
                            "detail": "This chat is still processing the previous request. Please wait for it to finish before sending another message.",
                        },
                    )
                ]
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Thread-ID": current_thread_id,
            },
        )
    try:
        return _legacy_chat_stream_after_lock(
            req,
            current_user,
            current_thread_id,
            thread_lock,
            support_id=str(http_request.state.request_id),
        )
    except HTTPException:
        thread_lock.release()
        raise
    except Exception as exc:
        thread_lock.release()
        ACCESS_LOGGER.error("chat stream request failed error_type=%s", type(exc).__name__)
        error = public_error(exc, operation="chat stream request")
        status_code = 503 if isinstance(exc, RuntimeError) else 500
        raise HTTPException(status_code=status_code, detail=error.__dict__) from exc


def _safe_client_turn_id(value: str | None) -> str:
    candidate = str(value or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_.:-]{8,128}", candidate):
        return candidate
    return f"server-{uuid4().hex}"


def _chat_research_scope(
    thread_id: str,
    normalized_request: dict[str, Any],
    query: str = "",
) -> dict[str, Any]:
    try:
        requested_count = int(normalized_request.get("count") or 0)
    except (TypeError, ValueError):
        requested_count = 0
    max_papers = max(20, min(requested_count, 200)) if requested_count else 20
    scope = ResearchScope.model_validate(
        {
            "review_type": _requested_review_type(query),
            "max_papers": max_papers,
            "require_full_text": True,
            "metadata": {"origin": "chat_agent", "thread_id": thread_id},
            "budget": {
                "max_papers": max(50, max_papers),
                "max_documents": min(max_papers, 8),
                "max_llm_calls": 5,
            },
        }
    )
    return scope.model_dump(mode="json")


def _requested_review_type(query: str) -> str:
    text = str(query or "").casefold()
    if re.search(r"(?:系统(?:性)?综述|systematic review)", text):
        return "systematic"
    if re.search(r"(?:范围综述|scoping review)", text):
        return "scoping"
    if re.search(r"(?:方法综述|methods? review)", text):
        return "method"
    if re.search(r"(?:比较综述|comparative review)", text):
        return "comparative"
    return "narrative"


def _prepare_deep_research_turn(
    *,
    user_id: str,
    thread: dict[str, Any],
    query: str,
    client_turn_id: str,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Persist an idempotent hidden Project/Run for one conversational turn."""

    thread_id = str(thread["thread_id"])
    existing_turn = get_chat_research_turn_for_client(user_id, thread_id, client_turn_id)
    if existing_turn:
        existing_run = get_research_run_for_user(str(existing_turn["run_id"]), user_id)
        if not existing_run:
            raise RuntimeError("The durable chat research turn has no owned run.")
        return existing_turn, existing_run, False

    normalized, plan = build_project_plan(query)
    if normalized.get("intent") != "search_papers":
        raise ValueError("A scholarly research question is required for deep research.")

    run_scope = _chat_research_scope(thread_id, normalized, query)
    project = get_or_create_chat_research_project(
        user_id=user_id,
        thread_id=thread_id,
        title=str(thread.get("title") or derive_thread_title(query)),
        research_question=query,
        scope=run_scope,
    )
    user_message = _persist_user_message(user_id, thread_id, query)
    run = create_research_run(
        str(project["project_id"]),
        user_id,
        query,
        plan,
        status="queued",
        scope=run_scope,
    )
    turn, created = register_chat_research_turn(
        user_id=user_id,
        thread_id=thread_id,
        project_id=str(project["project_id"]),
        run_id=str(run["run_id"]),
        client_turn_id=client_turn_id,
        user_message_id=str(user_message["message_id"]),
        assistant_message_id=f"msg_research_{run['run_id']}",
    )
    if not created:
        # A concurrent retry won the idempotency race.  The unlinked Run must
        # not execute and the caller resumes the canonical turn instead.
        request_research_run_cancel(str(run["run_id"]), user_id)
        canonical_run = get_research_run_for_user(str(turn["run_id"]), user_id)
        if not canonical_run:
            raise RuntimeError("The canonical chat research run is unavailable.")
        return turn, canonical_run, False
    return turn, run, True


_RESEARCH_STATUS_LABELS = {
    "queued": "已接收，正在安排研究任务",
    "planning": "正在理解问题并制定研究路径",
    "discovering": "正在跨来源检索学术资料",
    "screening": "正在筛选和排序候选资料",
    "extracting": "正在提取可验证证据",
    "ingesting": "正在读取可用全文",
    "synthesizing": "正在生成证据约束的结论",
    "verifying": "正在核验主张与引用",
    "completed": "深度研究完成",
    "failed": "深度研究未完成",
    "cancelled": "深度研究已停止",
    "step_started": "开始下一项研究步骤",
    "step_completed": "完成一项研究步骤",
    "step_failed": "一项研究步骤失败",
}


def _research_event_update(event: dict[str, Any]) -> dict[str, Any]:
    event_type = str(event.get("event_type") or "research_update")
    payload = dict(event.get("payload") or {})
    step_id = str(payload.get("step_id") or "").strip()
    label = _RESEARCH_STATUS_LABELS.get(event_type, "Agent 正在推进研究")
    if step_id:
        label = f"{label} · {step_id}"
    return {
        "node": "durable_research",
        "stage": event_type,
        "label": label,
        "sequence_no": int(event.get("sequence_no") or 0),
    }


def _stream_deep_research_updates(
    *,
    user_id: str,
    thread_id: str,
    run_id: str,
    route_decision: AgentRouteDecision,
    support_id: str | None = None,
) -> Iterator[str]:
    """Project durable Run progress and result into the normal chat SSE."""

    route_trace = route_decision.as_trace()
    support_id = support_id or run_id
    yield _sse_event(
        "status",
        {
            "stage": "agent_router",
            "label": "已进入深度研究，后续步骤由 Agent 自动完成",
            "state": "running",
        },
    )
    yield _sse_event("trace", {"trace": route_trace})
    cursor = 0
    idle_polls = 0
    while True:
        events = list_research_run_events_after(run_id, user_id, cursor)
        for event in events:
            cursor = int(event["sequence_no"])
            yield _sse_event("update", _research_event_update(event))

        run = get_research_run_for_user(run_id, user_id)
        if not run:
            yield _sse_event(
                "error",
                {"detail": "The background research run is unavailable.", "support_id": support_id},
            )
            return
        if str(run.get("status")) in TERMINAL_RUN_STATUSES:
            delivered = materialize_chat_research_turn(run_id, user_id)
            if not delivered:
                yield _sse_event(
                    "error",
                    {"detail": "The research result could not be delivered.", "support_id": support_id},
                )
                return
            metrics = dict(delivered["metrics"])
            persisted_trace = [
                item
                for item in list(metrics.get("decision_trace") or [])
                if item.get("stage") != "agent_router"
            ]
            metrics["decision_trace"] = [route_trace, *persisted_trace]
            answer = str(delivered["answer"])
            yield _sse_event("answer", {"answer": answer})
            yield _sse_event(
                "final",
                {
                    "thread_id": thread_id,
                    "answer": answer,
                    "metrics": metrics,
                    "status": str(delivered["status"]),
                },
            )
            return

        if events:
            idle_polls = 0
        else:
            idle_polls += 1
            if idle_polls % 20 == 0:
                yield ": keep-alive\n\n"
        time.sleep(0.5)


def _legacy_chat_stream_after_lock(
    req: ResearchRequest,
    current_user: dict[str, Any],
    current_thread_id: str,
    thread_lock: threading.Lock,
    support_id: str | None = None,
) -> StreamingResponse:
    heuristic_request, preflight_latency = _preflight_request(
        req.query,
        user_id=current_user["user_id"],
        thread_id=current_thread_id,
    )
    _persist_user_message(current_user["user_id"], current_thread_id, req.query)

    if heuristic_request["intent"] == "clarify":
        decision_trace = [_build_preflight_trace(req.query, heuristic_request, preflight_latency)]
        metrics = {
            "00_Harness_Preflight": preflight_latency,
            "decision_trace": decision_trace,
        }
        _persist_assistant_message(
            current_user["user_id"],
            current_thread_id,
            heuristic_request["response"],
            metrics,
            "clarify",
        )
        stream = iter(
            [
                _sse_event(
                    "status",
                    {
                        "stage": "preflight",
                        "label": "Clarification is required",
                        "state": "complete",
                        "detail": "The harness stopped before agent execution.",
                    },
                ),
                _sse_event(
                    "trace",
                    {
                        "trace": decision_trace[-1],
                    },
                ),
                _sse_event(
                    "final",
                    {
                        "thread_id": current_thread_id,
                        "answer": heuristic_request["response"],
                        "metrics": metrics,
                        "status": "clarify",
                    },
                ),
            ]
        )
    else:
        stream = _stream_updates(
            current_user["user_id"],
            current_thread_id,
            req.query,
            preflight_latency,
            heuristic_request,
            support_id=support_id,
        )

    return StreamingResponse(
        _locked_stream(current_thread_id, stream, thread_lock),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Thread-ID": current_thread_id,
        },
    )


@app.post("/v1/agent/stream")
@app.post("/v2/agent/stream")
async def unified_agent_stream(
    req: ResearchRequest,
    http_request: Request,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    """One conversational surface with automatic execution-depth routing."""

    query = str(req.query or "").strip()
    if not query:
        raise HTTPException(status_code=422, detail="query must not be empty.")
    thread = _resolve_thread_for_user(current_user["user_id"], req.thread_id, query)
    current_thread_id = str(thread["thread_id"])
    thread_lock = _lock_for_thread(current_thread_id)
    if not thread_lock.acquire(blocking=False):
        return StreamingResponse(
            iter(
                [
                    _sse_event(
                        "error",
                        {"detail": "This conversation is still processing its previous request."},
                    )
                ]
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Thread-ID": current_thread_id,
            },
        )

    try:
        heuristic_request, preflight_latency = _preflight_request(
            query,
            user_id=current_user["user_id"],
            thread_id=current_thread_id,
        )
        route_decision = route_agent_turn(query, heuristic_request)
        if route_decision.route == "deep_research":
            client_turn_id = _safe_client_turn_id(req.client_turn_id)
            turn, run, _ = _prepare_deep_research_turn(
                user_id=current_user["user_id"],
                thread=thread,
                query=query,
                client_turn_id=client_turn_id,
            )
            if str(run.get("status")) == "queued":
                _submit_research_run(str(run["run_id"]), current_user["user_id"])
            stream = _stream_deep_research_updates(
                user_id=current_user["user_id"],
                thread_id=current_thread_id,
                run_id=str(turn["run_id"]),
                route_decision=route_decision,
                support_id=str(http_request.state.request_id),
            )
        else:
            _persist_user_message(current_user["user_id"], current_thread_id, query)
            if heuristic_request["intent"] == "clarify":
                route_trace = route_decision.as_trace()
                decision_trace = [route_trace, _build_preflight_trace(query, heuristic_request, preflight_latency)]
                metrics = {
                    "00_Harness_Preflight": preflight_latency,
                    "agent_route": "conversation",
                    "support_id": str(http_request.state.request_id),
                    "decision_trace": decision_trace,
                }
                _persist_assistant_message(
                    current_user["user_id"],
                    current_thread_id,
                    heuristic_request["response"],
                    metrics,
                    "clarify",
                )
                stream = iter(
                    [
                        _sse_event(
                            "status",
                            {
                                "stage": "preflight",
                                "label": "需要补充研究范围",
                                "state": "complete",
                            },
                        ),
                        _sse_event("trace", {"trace": route_trace}),
                        _sse_event(
                            "final",
                            {
                                "thread_id": current_thread_id,
                                "answer": heuristic_request["response"],
                                "metrics": metrics,
                                "status": "clarify",
                            },
                        ),
                    ]
                )
            else:
                stream = _stream_updates(
                    current_user["user_id"],
                    current_thread_id,
                    query,
                    preflight_latency,
                    heuristic_request,
                    support_id=str(http_request.state.request_id),
                )
    except HTTPException:
        thread_lock.release()
        raise
    except Exception as exc:
        thread_lock.release()
        ACCESS_LOGGER.error("unified agent request failed error_type=%s", type(exc).__name__)
        error = public_error(exc, operation="unified agent request")
        status_code = 503 if isinstance(exc, RuntimeError) else 500
        raise HTTPException(status_code=status_code, detail=error.__dict__) from exc

    return StreamingResponse(
        _locked_stream(current_thread_id, stream, thread_lock),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Thread-ID": current_thread_id,
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        # Container ingress requires an all-interface default; APP_HOST remains configurable.
        host=os.getenv("APP_HOST", "0.0.0.0"),  # nosec B104
        port=int(os.getenv("APP_PORT", "8000")),
        proxy_headers=True,
    )
