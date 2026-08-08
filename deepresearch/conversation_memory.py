import json
import math
import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langchain_openai import ChatOpenAI
from .llm_json import MemoryCardOutput, extract_json_object, validate_or_repair_json
from sqlalchemy import bindparam, text

from .database import get_embedding_provider
from .model_runtime import chat_model_transport_kwargs
from .model_providers import chat_model_route
from .storage import ensure_structured_storage_ready, get_structured_store_engine, now_utc_timestamp

MAX_MEMORY_CANDIDATES = 24
HIGH_IMPORTANCE_THRESHOLD = 0.80
MID_IMPORTANCE_THRESHOLD = 0.55


def _connect():
    ensure_structured_storage_ready()
    return get_structured_store_engine().connect()


def _memory_scope_sql(user_id: str | None) -> tuple[str, dict[str, Any]]:
    if str(user_id or "").strip():
        # Legacy NULL-owned memories are not shared with authenticated users.
        # This becomes security-critical once explicitly global memories can be
        # recalled across threads.
        return "AND user_id = :user_id", {"user_id": user_id}
    return "AND user_id IS NULL", {}


def _explicit_global_memory_request(text_value: str) -> bool:
    """Recognize an explicit request to retain a preference across conversations."""

    text_value = str(text_value or "")
    lowered = text_value.casefold()
    english_hints = (
        "remember this",
        "remember that",
        "from now on",
        "in every chat",
        "across conversations",
        "my preference is",
    )
    chinese_hints = (
        "记住",
        "以后都",
        "所有对话",
        "每个对话",
        "跨对话",
        "我的偏好",
        "长期记忆",
    )
    return any(hint in lowered for hint in english_hints) or any(
        hint in text_value for hint in chinese_hints
    )


def _make_memory_llm() -> ChatOpenAI | None:
    route = chat_model_route(
        "OPENAI_MEMORY_MODEL",
        ustc_model_env="USTC_MEMORY_MODEL",
        default_model="Qwen/Qwen2.5-7B-Instruct",
    )
    if not route.configured:
        return None
    return ChatOpenAI(
        model=route.model,
        temperature=0,
        openai_api_key=route.api_key,
        base_url=route.base_url,
        **chat_model_transport_kwargs(),
    )


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    return extract_json_object(raw_text)


def _clip_text(value: Any, limit: int = 240) -> str:
    cleaned = " ".join(str(value or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + " ..."


def _clean_keyword_list(values: list[Any], limit: int = 8) -> list[str]:
    cleaned = []
    for value in values:
        token = " ".join(str(value or "").split()).strip()
        if token and token not in cleaned:
            cleaned.append(token)
    return cleaned[:limit]


def _normalize_importance(value: Any, default: float = 0.5) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    return max(0.0, min(score, 1.0))


def _looks_like_constraint(text: str) -> bool:
    lowered = str(text or "").lower()
    hints = (
        "must",
        "only",
        "at least",
        "do not",
        "don't",
        "avoid",
        "必须",
        "只能",
        "至少",
        "不要",
        "限定",
        "约束",
        "记住",
    )
    return any(hint in lowered or hint in text for hint in hints)


def _looks_like_preference(text: str) -> bool:
    lowered = str(text or "").lower()
    hints = (
        "prefer",
        "preference",
        "like to",
        "i want",
        "希望",
        "偏好",
        "倾向",
        "我想要",
        "习惯",
    )
    return any(hint in lowered or hint in text for hint in hints)


def _looks_like_open_loop(text: str) -> bool:
    lowered = str(text or "").lower()
    hints = (
        "continue",
        "next step",
        "follow up",
        "todo",
        "later",
        "continue later",
        "继续",
        "下一步",
        "后面",
        "待办",
        "后续",
        "还要",
    )
    return any(hint in lowered or hint in text for hint in hints)


def _infer_memory_kind(user_input: str, normalized_request: dict[str, Any]) -> str:
    if _looks_like_constraint(user_input):
        return "constraint"
    if _looks_like_preference(user_input):
        return "preference"
    if _looks_like_open_loop(user_input):
        return "task_state"
    if normalized_request.get("paper_title") or normalized_request.get("author"):
        return "reference"
    if normalized_request.get("intent") == "clarify":
        return "ephemeral"
    return "episodic"


def _build_fallback_memory_card(
    user_input: str,
    assistant_answer: str,
    normalized_request: dict[str, Any],
    tool_outputs: list[str],
) -> dict[str, Any]:
    intent = str(normalized_request.get("intent") or "unknown")
    topic = normalized_request.get("topic") or normalized_request.get("paper_title") or user_input
    constraints: list[str] = []
    if normalized_request.get("category"):
        constraints.append(f"category={normalized_request['category']}")
    if normalized_request.get("year"):
        constraints.append(f"year={normalized_request['year']}")
    if normalized_request.get("citation_count"):
        constraints.append(f"min_citations={normalized_request['citation_count']}")

    entities = _clean_keyword_list(
        [
            normalized_request.get("topic"),
            normalized_request.get("paper_title"),
            normalized_request.get("author"),
            normalized_request.get("category"),
        ],
        limit=6,
    )
    tool_takeaways = [_clip_text(item, limit=240) for item in tool_outputs[:2] if str(item).strip()]
    open_loops = [_clip_text(user_input, limit=180)] if _looks_like_open_loop(user_input) else []
    memory_kind = _infer_memory_kind(user_input, normalized_request)

    importance_score = 0.34
    if intent != "clarify":
        importance_score += 0.08
    if entities:
        importance_score += 0.10
    if constraints:
        importance_score += 0.14
    if tool_takeaways:
        importance_score += 0.08
    if open_loops:
        importance_score += 0.16
    if memory_kind in {"constraint", "preference"}:
        importance_score += 0.16
    if normalized_request.get("paper_title"):
        importance_score += 0.10

    importance_score = _normalize_importance(importance_score, default=0.5)
    summary = (
        f"User discussed {topic}. intent={intent}. "
        f"Key constraints: {', '.join(constraints) or 'none'}. "
        f"Assistant outcome: {_clip_text(assistant_answer, limit=220)}"
    ).strip()
    keywords = _clean_keyword_list([intent, *entities, *constraints], limit=8)
    compact_payload = {
        "goal": _clip_text(topic, limit=180),
        "constraints": constraints[:4],
        "decisions": [_clip_text(assistant_answer, limit=180)] if assistant_answer else [],
        "entities": entities,
        "open_loops": open_loops[:3],
        "tool_takeaways": tool_takeaways[:2],
    }
    return {
        "summary": _clip_text(summary, limit=420),
        "keywords": keywords,
        "importance_score": importance_score,
        "memory_kind": memory_kind,
        "compact_payload": compact_payload,
    }


def _normalize_compact_payload(payload: Any, fallback: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return fallback
    normalized = {
        "goal": _clip_text(payload.get("goal") or fallback.get("goal"), limit=180),
        "constraints": _clean_keyword_list(payload.get("constraints", []) if isinstance(payload.get("constraints"), list) else fallback.get("constraints", []), limit=5),
        "decisions": [_clip_text(item, limit=180) for item in (payload.get("decisions", []) if isinstance(payload.get("decisions"), list) else fallback.get("decisions", []))][:4],
        "entities": _clean_keyword_list(payload.get("entities", []) if isinstance(payload.get("entities"), list) else fallback.get("entities", []), limit=6),
        "open_loops": [_clip_text(item, limit=180) for item in (payload.get("open_loops", []) if isinstance(payload.get("open_loops"), list) else fallback.get("open_loops", []))][:4],
        "tool_takeaways": [_clip_text(item, limit=220) for item in (payload.get("tool_takeaways", []) if isinstance(payload.get("tool_takeaways"), list) else fallback.get("tool_takeaways", []))][:3],
    }
    return normalized


def _generate_memory_card(
    user_input: str,
    assistant_answer: str,
    normalized_request: dict[str, Any],
    tool_outputs: list[str],
) -> dict[str, Any]:
    fallback = _build_fallback_memory_card(user_input, assistant_answer, normalized_request, tool_outputs)
    llm = _make_memory_llm()
    if llm is None:
        return fallback

    prompt = (
        "You are writing long-term conversational memory for a research agent.\n"
        "Return JSON only with keys: summary, keywords, importance_score, memory_kind, compact_payload.\n"
        "summary must be one compact English paragraph under 120 words.\n"
        "importance_score must be a float between 0 and 1.\n"
        "memory_kind must be one of: constraint, preference, task_state, decision, reference, episodic, ephemeral.\n"
        "compact_payload must be an object with keys: goal, constraints, decisions, entities, open_loops, tool_takeaways.\n"
        "Preserve only durable facts: user goal, confirmed constraints, chosen direction, key entities, and unresolved needs.\n"
        "Do not include filler, repeated tool logs, or transient chatter.\n\n"
        f"user_input: {user_input}\n"
        f"normalized_request: {json.dumps(normalized_request, ensure_ascii=False)}\n"
        f"tool_outputs: {json.dumps(tool_outputs[:3], ensure_ascii=False)}\n"
        f"assistant_answer: {assistant_answer}\n"
    )

    try:
        response = llm.invoke(prompt)
        payload, _ = validate_or_repair_json(
            llm,
            getattr(response, "content", response),
            MemoryCardOutput,
            context=prompt,
            repair_guidance=(
                "memory_kind must be one of constraint, preference, task_state, decision, reference, episodic, ephemeral. "
                "importance_score must be between 0 and 1, and compact_payload must include the required object fields."
            ),
        )
    except Exception:
        payload = {}

    summary = _clip_text(payload.get("summary") or fallback["summary"], limit=420)
    keywords_raw = payload.get("keywords") if isinstance(payload.get("keywords"), list) else fallback["keywords"]
    importance_score = _normalize_importance(payload.get("importance_score"), default=fallback["importance_score"])
    memory_kind = str(payload.get("memory_kind") or fallback["memory_kind"]).strip().lower() or fallback["memory_kind"]
    compact_payload = _normalize_compact_payload(payload.get("compact_payload"), fallback["compact_payload"])

    return {
        "summary": summary,
        "keywords": _clean_keyword_list(keywords_raw, limit=8),
        "importance_score": importance_score,
        "memory_kind": memory_kind,
        "compact_payload": compact_payload,
    }


def _storage_tier(importance_score: float, memory_kind: str) -> str:
    if importance_score >= HIGH_IMPORTANCE_THRESHOLD or memory_kind in {"constraint", "preference", "decision"}:
        return "critical"
    if importance_score >= MID_IMPORTANCE_THRESHOLD or memory_kind in {"task_state", "reference"}:
        return "salient"
    return "trace"


def _serialize_embedding(vector: list[float] | None) -> str:
    return json.dumps(vector or [])


def _deserialize_embedding(raw_value: str | None) -> list[float]:
    if not raw_value:
        return []
    try:
        payload = json.loads(raw_value)
        return payload if isinstance(payload, list) else []
    except Exception:
        return []


def _serialize_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _deserialize_json(raw_value: str | None, default: Any) -> Any:
    if not raw_value:
        return default
    try:
        return json.loads(raw_value)
    except Exception:
        return default


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in str(text).replace("\n", " ").split() if token.strip()]


def _token_overlap_score(query: str, text: str) -> float:
    query_tokens = set(_tokenize(query))
    text_tokens = set(_tokenize(text))
    if not query_tokens or not text_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens)


def _embed_text(text: str) -> list[float]:
    return get_embedding_provider().embed_query(text)


def _recency_score(created_at: str | None) -> float:
    if not created_at:
        return 0.0
    try:
        created_time = datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return 0.0
    age_days = max((datetime.now(timezone.utc) - created_time).total_seconds() / 86400.0, 0.0)
    return max(0.0, 1.0 - min(age_days, 30.0) / 30.0)


def _reuse_score(access_count: int, recall_count: int) -> float:
    access_signal = min(max(access_count, 0), 8) / 8.0
    recall_signal = min(max(recall_count, 0), 4) / 4.0
    return recall_signal * 0.7 + access_signal * 0.3


def _composite_recall_score(
    relevance_score: float,
    importance_score: float,
    recency_score: float,
    reuse_score: float,
) -> float:
    return (
        relevance_score * 0.55
        + importance_score * 0.25
        + recency_score * 0.10
        + reuse_score * 0.10
    )


def store_turn_memory(
    user_id: str | None,
    thread_id: str,
    user_input: str,
    assistant_answer: str,
    normalized_request: dict[str, Any],
    tool_outputs: list[str],
    conversation_excerpt: list[dict[str, str]],
    source_message_id: str | None = None,
) -> dict[str, Any]:
    memory_card = _generate_memory_card(user_input, assistant_answer, normalized_request, tool_outputs)
    summary = memory_card["summary"]
    keywords = memory_card["keywords"]
    importance_score = _normalize_importance(memory_card["importance_score"], default=0.5)
    memory_kind = memory_card["memory_kind"]
    storage_tier = _storage_tier(importance_score, memory_kind)
    explicit_global = _explicit_global_memory_request(user_input) and memory_kind != "ephemeral"
    memory_scope = "global" if explicit_global else "thread"
    is_pinned = explicit_global

    try:
        embedding = _embed_text(f"{summary}\nkeywords: {', '.join(keywords)}")
    except Exception:
        embedding = []

    full_payload = {
        "user_input": user_input,
        "assistant_answer": assistant_answer,
        "normalized_request": normalized_request,
        "tool_outputs": tool_outputs,
        "conversation_excerpt": conversation_excerpt,
    }
    compact_payload = {
        "summary": summary,
        "memory_kind": memory_kind,
        "goal": memory_card["compact_payload"].get("goal", ""),
        "constraints": memory_card["compact_payload"].get("constraints", []),
        "decisions": memory_card["compact_payload"].get("decisions", []),
        "entities": memory_card["compact_payload"].get("entities", []),
        "open_loops": memory_card["compact_payload"].get("open_loops", []),
        "tool_takeaways": memory_card["compact_payload"].get("tool_takeaways", []),
        "normalized_request": {
            key: normalized_request.get(key)
            for key in ("intent", "topic", "paper_title", "author", "year", "category", "citation_count")
            if normalized_request.get(key) is not None
        },
    }
    memory_id = f"mem_{uuid4().hex[:10]}"
    created_at = now_utc_timestamp()

    connection = _connect()
    try:
        connection.execute(
            text(
                """
                INSERT INTO turn_memories(
                    memory_id, user_id, thread_id, summary, keywords, full_payload, compact_payload, embedding,
                    importance_score, storage_tier, memory_kind, access_count, recall_count,
                    last_recalled_at, memory_scope, source_message_id, is_pinned, source_type,
                    updated_at, deleted_at, created_at
                )
                VALUES (
                    :memory_id, :user_id, :thread_id, :summary, :keywords, :full_payload, :compact_payload, :embedding,
                    :importance_score, :storage_tier, :memory_kind, 0, 0, NULL,
                    :memory_scope, :source_message_id, :is_pinned, 'automatic', :updated_at, NULL, :created_at
                )
                """
            ),
            {
                "memory_id": memory_id,
                "user_id": user_id,
                "thread_id": thread_id,
                "summary": summary,
                "keywords": _serialize_json(keywords),
                "full_payload": _serialize_json(full_payload),
                "compact_payload": _serialize_json(compact_payload),
                "embedding": _serialize_embedding(embedding),
                "importance_score": importance_score,
                "storage_tier": storage_tier,
                "memory_kind": memory_kind,
                "memory_scope": memory_scope,
                "source_message_id": source_message_id,
                "is_pinned": 1 if is_pinned else 0,
                "updated_at": created_at,
                "created_at": created_at,
            },
        )
        connection.commit()
    finally:
        connection.close()

    return {
        "memory_id": memory_id,
        "summary": summary,
        "keywords": keywords,
        "importance_score": round(importance_score, 4),
        "storage_tier": storage_tier,
        "memory_kind": memory_kind,
        "memory_scope": memory_scope,
        "is_pinned": is_pinned,
    }


def search_turn_memories(
    user_id: str | None,
    thread_id: str,
    query: str,
    limit: int = 4,
    include_global: bool = False,
) -> list[dict[str, Any]]:
    if not str(query or "").strip():
        return []

    scope_sql, scope_params = _memory_scope_sql(user_id)
    selected_columns = """
        memory_id, thread_id, summary, keywords, compact_payload, embedding,
        importance_score, storage_tier, memory_kind, access_count, recall_count,
        memory_scope, is_pinned, source_type, updated_at, created_at
    """
    thread_query = f"""
        SELECT {selected_columns}
        FROM turn_memories
        WHERE thread_id = :thread_id
          {scope_sql}
          AND deleted_at IS NULL
        ORDER BY COALESCE(updated_at, created_at) DESC
        LIMIT :limit
        """  # nosec B608
    connection = _connect()
    try:
        rows = list(connection.execute(
            text(thread_query),
            {**scope_params, "thread_id": thread_id, "limit": MAX_MEMORY_CANDIDATES},
        ).fetchall())

        if include_global and str(user_id or "").strip():
            global_query = f"""
                SELECT {selected_columns}
                FROM turn_memories
                WHERE memory_scope = 'global'
                  AND thread_id <> :thread_id
                  {scope_sql}
                  AND deleted_at IS NULL
                ORDER BY is_pinned DESC, COALESCE(updated_at, created_at) DESC
                LIMIT :limit
                """  # nosec B608
            rows.extend(
                connection.execute(
                    text(global_query),
                    {**scope_params, "thread_id": thread_id, "limit": MAX_MEMORY_CANDIDATES},
                ).fetchall()
            )

        if not rows:
            return []

        try:
            query_vector = _embed_text(query)
        except Exception:
            query_vector = []

        scored: list[dict[str, Any]] = []
        for row in rows:
            (
                memory_id,
                source_thread_id,
                summary,
                keywords_raw,
                compact_payload_raw,
                embedding_raw,
                importance_score_raw,
                storage_tier,
                memory_kind,
                access_count,
                recall_count,
                memory_scope,
                is_pinned,
                source_type,
                updated_at,
                created_at,
            ) = row
            keywords = _deserialize_json(keywords_raw, [])
            compact_payload = _deserialize_json(compact_payload_raw, {})
            summary_text = str(summary or "")
            lexical_text = " ".join(
                [
                    summary_text,
                    " ".join(str(item) for item in keywords),
                    " ".join(str(item) for item in compact_payload.get("entities", [])),
                    " ".join(str(item) for item in compact_payload.get("constraints", [])),
                    " ".join(str(item) for item in compact_payload.get("open_loops", [])),
                ]
            )

            semantic_score = _cosine_similarity(query_vector, _deserialize_embedding(embedding_raw)) if query_vector else 0.0
            lexical_score = _token_overlap_score(query, lexical_text)
            relevance_score = semantic_score * 0.70 + lexical_score * 0.30
            importance_score = _normalize_importance(importance_score_raw, default=0.5)
            recency_score = _recency_score(created_at)
            reuse = _reuse_score(int(access_count or 0), int(recall_count or 0))
            overall_score = _composite_recall_score(relevance_score, importance_score, recency_score, reuse)
            if source_thread_id == thread_id:
                overall_score += 0.04
            if bool(is_pinned):
                overall_score += 0.08

            if overall_score <= 0:
                continue

            scored.append(
                {
                    "memory_id": memory_id,
                    "thread_id": source_thread_id,
                    "summary": summary_text,
                    "keywords": keywords,
                    "created_at": created_at,
                    "score": round(overall_score, 4),
                    "relevance_score": round(relevance_score, 4),
                    "importance_score": round(importance_score, 4),
                    "recency_score": round(recency_score, 4),
                    "reuse_score": round(reuse, 4),
                    "storage_tier": storage_tier or "salient",
                    "memory_kind": memory_kind or "episodic",
                    "memory_scope": memory_scope or "thread",
                    "is_pinned": bool(is_pinned),
                    "source_type": source_type or "automatic",
                    "access_count": int(access_count or 0),
                    "recall_count": int(recall_count or 0),
                    "updated_at": updated_at or created_at,
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        selected = scored[:limit]
        if selected:
            if str(user_id or "").strip():
                update_sql = (
                    "UPDATE turn_memories SET access_count = access_count + 1 "
                    "WHERE memory_id = :memory_id AND user_id = :user_id"
                )
                update_params = [
                    {"memory_id": item["memory_id"], "user_id": user_id}
                    for item in selected
                ]
            else:
                update_sql = (
                    "UPDATE turn_memories SET access_count = access_count + 1 "
                    "WHERE memory_id = :memory_id AND user_id IS NULL"
                )
                update_params = [{"memory_id": item["memory_id"]} for item in selected]
            connection.execute(text(update_sql), update_params)
            connection.commit()
        return selected
    finally:
        connection.close()


def _select_payload_for_tier(
    summary: str,
    keywords: list[str],
    full_payload: dict[str, Any],
    compact_payload: dict[str, Any],
    storage_tier: str,
    detail_mode: str,
) -> dict[str, Any]:
    if detail_mode == "full":
        return full_payload
    if detail_mode == "compact":
        return compact_payload or full_payload
    if detail_mode == "summary":
        return {
            "summary": summary,
            "keywords": keywords,
            "entities": compact_payload.get("entities", []),
            "constraints": compact_payload.get("constraints", []),
            "open_loops": compact_payload.get("open_loops", []),
        }

    if storage_tier == "critical":
        return full_payload
    if storage_tier == "salient":
        return compact_payload or full_payload
    return {
        "summary": summary,
        "keywords": keywords,
        "goal": compact_payload.get("goal", ""),
        "constraints": compact_payload.get("constraints", []),
        "entities": compact_payload.get("entities", []),
        "open_loops": compact_payload.get("open_loops", []),
    }


def load_turn_memories(
    user_id: str | None,
    thread_id: str,
    memory_ids: list[str],
    detail_mode: str = "auto",
    allow_global: bool = False,
) -> list[dict[str, Any]]:
    if not memory_ids:
        return []

    scope_sql, scope_params = _memory_scope_sql(user_id)
    thread_scope_sql = (
        "(thread_id = :thread_id OR memory_scope = 'global')"
        if allow_global
        else "thread_id = :thread_id"
    )
    scoped_query = f"""
        SELECT
            memory_id,
            thread_id,
            summary,
            keywords,
            full_payload,
            compact_payload,
            importance_score,
            storage_tier,
            memory_kind,
            access_count,
            recall_count,
            memory_scope,
            is_pinned,
            source_type,
            updated_at,
            created_at
        FROM turn_memories
        WHERE {thread_scope_sql}
          {scope_sql}
          AND deleted_at IS NULL
          AND memory_id IN :memory_ids
        """  # nosec B608
    connection = _connect()
    try:
        rows = connection.execute(
            text(scoped_query).bindparams(bindparam("memory_ids", expanding=True)),
            {**scope_params, "thread_id": thread_id, "memory_ids": memory_ids},
        ).fetchall()

        loaded_ids = [str(row[0]) for row in rows if row and row[0]]
        if loaded_ids:
            timestamp = now_utc_timestamp()
            if str(user_id or "").strip():
                recall_sql = """
                    UPDATE turn_memories
                    SET recall_count = recall_count + 1, last_recalled_at = :timestamp
                    WHERE memory_id = :memory_id AND user_id = :user_id
                """
                recall_params = [
                    {"timestamp": timestamp, "memory_id": memory_id, "user_id": user_id}
                    for memory_id in loaded_ids
                ]
            else:
                recall_sql = """
                    UPDATE turn_memories
                    SET recall_count = recall_count + 1, last_recalled_at = :timestamp
                    WHERE memory_id = :memory_id AND user_id IS NULL
                """
                recall_params = [
                    {"timestamp": timestamp, "memory_id": memory_id}
                    for memory_id in loaded_ids
                ]
            connection.execute(text(recall_sql), recall_params)
            connection.commit()
    finally:
        connection.close()

    records_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        (
            memory_id,
            source_thread_id,
            summary,
            keywords_raw,
            full_payload_raw,
            compact_payload_raw,
            importance_score_raw,
            storage_tier,
            memory_kind,
            access_count,
            recall_count,
            memory_scope,
            is_pinned,
            source_type,
            updated_at,
            created_at,
        ) = row

        full_payload = _deserialize_json(full_payload_raw, {})
        compact_payload = _deserialize_json(compact_payload_raw, {})
        keywords = _deserialize_json(keywords_raw, [])
        chosen_payload = _select_payload_for_tier(
            summary=str(summary or ""),
            keywords=keywords,
            full_payload=full_payload,
            compact_payload=compact_payload,
            storage_tier=storage_tier or "salient",
            detail_mode=detail_mode,
        )

        records_by_id[memory_id] = {
            "memory_id": memory_id,
            "thread_id": source_thread_id,
            "summary": str(summary or ""),
            "keywords": keywords,
            "payload": chosen_payload,
            "compact_payload": compact_payload,
            "importance_score": round(_normalize_importance(importance_score_raw, default=0.5), 4),
            "storage_tier": storage_tier or "salient",
            "memory_kind": memory_kind or "episodic",
            "memory_scope": memory_scope or "thread",
            "is_pinned": bool(is_pinned),
            "source_type": source_type or "automatic",
            "access_count": int(access_count or 0),
            "recall_count": int(recall_count or 0) + 1,
            "updated_at": updated_at or created_at,
            "created_at": created_at,
            "detail_mode": detail_mode if detail_mode != "auto" else (storage_tier or "salient"),
            "has_archival_payload": bool(full_payload),
        }

    return [records_by_id[memory_id] for memory_id in memory_ids if memory_id in records_by_id]


def load_recent_turn_memories(
    user_id: str | None,
    thread_id: str,
    limit: int = 2,
    detail_mode: str = "auto",
) -> list[dict[str, Any]]:
    if not str(thread_id or "").strip():
        return []

    safe_limit = max(1, int(limit))
    scope_sql, scope_params = _memory_scope_sql(user_id)
    scoped_query = f"""
        SELECT memory_id
        FROM turn_memories
        WHERE thread_id = :thread_id
          {scope_sql}
          AND deleted_at IS NULL
        ORDER BY COALESCE(updated_at, created_at) DESC
        LIMIT :limit
        """  # nosec B608
    connection = _connect()
    try:
        rows = connection.execute(
            text(scoped_query),
            {**scope_params, "thread_id": thread_id, "limit": safe_limit},
        ).fetchall()
    finally:
        connection.close()

    memory_ids = [str(row[0]) for row in rows if row and row[0]]
    if not memory_ids:
        return []
    return load_turn_memories(user_id, thread_id, memory_ids, detail_mode=detail_mode)


MEMORY_KINDS = {
    "constraint",
    "preference",
    "task_state",
    "decision",
    "reference",
    "episodic",
    "ephemeral",
}
MEMORY_SCOPES = {"thread", "global"}


def _memory_record_from_mapping(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "memory_id": row["memory_id"],
        "thread_id": row.get("thread_id"),
        "thread_title": row.get("thread_title"),
        "summary": str(row.get("summary") or ""),
        "keywords": _deserialize_json(row.get("keywords"), []),
        "compact_payload": _deserialize_json(row.get("compact_payload"), {}),
        "importance_score": round(_normalize_importance(row.get("importance_score")), 4),
        "storage_tier": row.get("storage_tier") or "salient",
        "memory_kind": row.get("memory_kind") or "episodic",
        "memory_scope": row.get("memory_scope") or "thread",
        "is_pinned": bool(row.get("is_pinned")),
        "source_type": row.get("source_type") or "automatic",
        "source_message_id": row.get("source_message_id"),
        "access_count": int(row.get("access_count") or 0),
        "recall_count": int(row.get("recall_count") or 0),
        "last_recalled_at": row.get("last_recalled_at"),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at") or row.get("created_at"),
    }


def list_turn_memories_for_user(
    user_id: str,
    *,
    scope: str = "all",
    thread_id: str | None = None,
    memory_kind: str | None = None,
    query: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if not str(user_id or "").strip():
        return []
    normalized_scope = str(scope or "all").strip().lower()
    if normalized_scope not in {"all", *MEMORY_SCOPES}:
        raise ValueError("invalid_memory_scope")
    normalized_kind = str(memory_kind or "").strip().lower() or None
    if normalized_kind and normalized_kind not in MEMORY_KINDS:
        raise ValueError("invalid_memory_kind")

    conditions = ["m.user_id = :user_id", "m.deleted_at IS NULL"]
    params: dict[str, Any] = {"user_id": user_id, "limit": max(1, min(int(limit), 200))}
    if normalized_scope != "all":
        conditions.append("m.memory_scope = :memory_scope")
        params["memory_scope"] = normalized_scope
    if thread_id:
        conditions.append("m.thread_id = :thread_id")
        params["thread_id"] = thread_id
    if normalized_kind:
        conditions.append("m.memory_kind = :memory_kind")
        params["memory_kind"] = normalized_kind
    normalized_query = str(query or "").strip().casefold()
    if normalized_query:
        conditions.append("(LOWER(m.summary) LIKE :query OR LOWER(m.keywords) LIKE :query)")
        params["query"] = f"%{normalized_query}%"

    sql = f"""
        SELECT
            m.memory_id, m.thread_id, t.title AS thread_title, m.summary, m.keywords,
            m.compact_payload, m.importance_score, m.storage_tier, m.memory_kind,
            m.memory_scope, m.is_pinned, m.source_type, m.source_message_id,
            m.access_count, m.recall_count, m.last_recalled_at, m.created_at, m.updated_at
        FROM turn_memories m
        LEFT JOIN chat_threads t
          ON t.thread_id = m.thread_id AND t.user_id = m.user_id
        WHERE {' AND '.join(conditions)}
        ORDER BY m.is_pinned DESC, COALESCE(m.updated_at, m.created_at) DESC
        LIMIT :limit
        """  # nosec B608
    ensure_structured_storage_ready()
    with get_structured_store_engine().connect() as connection:
        rows = connection.execute(text(sql), params).mappings().all()
    return [_memory_record_from_mapping(dict(row)) for row in rows]


def get_turn_memory_for_user(user_id: str, memory_id: str) -> dict[str, Any] | None:
    if not str(user_id or "").strip() or not str(memory_id or "").strip():
        return None
    ensure_structured_storage_ready()
    with get_structured_store_engine().connect() as connection:
        row = connection.execute(
            text(
                """
                SELECT
                    m.memory_id, m.thread_id, t.title AS thread_title, m.summary, m.keywords,
                    m.compact_payload, m.importance_score, m.storage_tier, m.memory_kind,
                    m.memory_scope, m.is_pinned, m.source_type, m.source_message_id,
                    m.access_count, m.recall_count, m.last_recalled_at, m.created_at, m.updated_at
                FROM turn_memories m
                LEFT JOIN chat_threads t
                  ON t.thread_id = m.thread_id AND t.user_id = m.user_id
                WHERE m.memory_id = :memory_id AND m.user_id = :user_id
                  AND m.deleted_at IS NULL
                """
            ),
            {"memory_id": memory_id, "user_id": user_id},
        ).mappings().first()
    return _memory_record_from_mapping(dict(row)) if row else None


def create_manual_memory(
    user_id: str,
    summary: str,
    *,
    thread_id: str | None = None,
    memory_kind: str = "preference",
    memory_scope: str = "global",
    importance_score: float = 0.9,
    is_pinned: bool = True,
) -> dict[str, Any]:
    normalized_kind = str(memory_kind or "").strip().lower()
    normalized_scope = str(memory_scope or "").strip().lower()
    if normalized_kind not in MEMORY_KINDS:
        raise ValueError("invalid_memory_kind")
    if normalized_scope not in MEMORY_SCOPES:
        raise ValueError("invalid_memory_scope")
    if normalized_scope == "global" and normalized_kind == "ephemeral":
        raise ValueError("ephemeral_memory_cannot_be_global")
    if normalized_scope == "thread" and not str(thread_id or "").strip():
        raise ValueError("thread_scoped_memory_requires_thread_id")
    summary_text = _clip_text(summary, limit=1000)
    if not summary_text:
        raise ValueError("memory_summary_required")

    score = _normalize_importance(importance_score, default=0.9)
    memory_id = f"mem_{uuid4().hex[:10]}"
    timestamp = now_utc_timestamp()
    source_thread_id = str(thread_id or "global")
    try:
        embedding = _embed_text(summary_text)
    except Exception:
        embedding = []
    compact_payload = {
        "summary": summary_text,
        "goal": "",
        "constraints": [summary_text] if normalized_kind == "constraint" else [],
        "decisions": [summary_text] if normalized_kind == "decision" else [],
        "entities": [],
        "open_loops": [],
        "tool_takeaways": [],
    }
    params = {
        "memory_id": memory_id,
        "user_id": user_id,
        "thread_id": source_thread_id,
        "summary": summary_text,
        "keywords": _serialize_json([]),
        "full_payload": _serialize_json({"source": "manual", "summary": summary_text}),
        "compact_payload": _serialize_json(compact_payload),
        "embedding": _serialize_embedding(embedding),
        "importance_score": score,
        "storage_tier": _storage_tier(score, normalized_kind),
        "memory_kind": normalized_kind,
        "memory_scope": normalized_scope,
        "is_pinned": 1 if is_pinned else 0,
        "created_at": timestamp,
    }
    ensure_structured_storage_ready()
    with get_structured_store_engine().begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO turn_memories(
                    memory_id, user_id, thread_id, summary, keywords, full_payload,
                    compact_payload, embedding, importance_score, storage_tier,
                    memory_kind, access_count, recall_count, last_recalled_at,
                    memory_scope, source_message_id, is_pinned, source_type,
                    updated_at, deleted_at, created_at
                ) VALUES(
                    :memory_id, :user_id, :thread_id, :summary, :keywords, :full_payload,
                    :compact_payload, :embedding, :importance_score, :storage_tier,
                    :memory_kind, 0, 0, NULL, :memory_scope, NULL, :is_pinned,
                    'manual', :created_at, NULL, :created_at
                )
                """
            ),
            params,
        )
    return get_turn_memory_for_user(user_id, memory_id) or {}


def update_turn_memory_for_user(
    user_id: str,
    memory_id: str,
    updates: dict[str, Any],
) -> dict[str, Any] | None:
    current = get_turn_memory_for_user(user_id, memory_id)
    if not current:
        return None
    summary = _clip_text(updates.get("summary", current["summary"]), limit=1000)
    if not summary:
        raise ValueError("memory_summary_required")
    memory_kind = str(updates.get("memory_kind", current["memory_kind"])).strip().lower()
    memory_scope = str(updates.get("memory_scope", current["memory_scope"])).strip().lower()
    thread_id = str(updates.get("thread_id", current.get("thread_id")) or "").strip() or None
    if memory_kind not in MEMORY_KINDS:
        raise ValueError("invalid_memory_kind")
    if memory_scope not in MEMORY_SCOPES:
        raise ValueError("invalid_memory_scope")
    if memory_scope == "global" and memory_kind == "ephemeral":
        raise ValueError("ephemeral_memory_cannot_be_global")
    if memory_scope == "thread" and not thread_id:
        raise ValueError("thread_scoped_memory_requires_thread_id")
    importance = _normalize_importance(
        updates.get("importance_score", current["importance_score"]),
        default=current["importance_score"],
    )
    is_pinned = bool(updates.get("is_pinned", current["is_pinned"]))
    try:
        embedding = _embed_text(summary)
    except Exception:
        embedding = []
    ensure_structured_storage_ready()
    with get_structured_store_engine().begin() as connection:
        result = connection.execute(
            text(
                """
                UPDATE turn_memories
                SET summary = :summary,
                    thread_id = :thread_id,
                    embedding = :embedding,
                    importance_score = :importance_score,
                    storage_tier = :storage_tier,
                    memory_kind = :memory_kind,
                    memory_scope = :memory_scope,
                    is_pinned = :is_pinned,
                    updated_at = :updated_at
                WHERE memory_id = :memory_id AND user_id = :user_id
                  AND deleted_at IS NULL
                """
            ),
            {
                "summary": summary,
                "thread_id": thread_id,
                "embedding": _serialize_embedding(embedding),
                "importance_score": importance,
                "storage_tier": _storage_tier(importance, memory_kind),
                "memory_kind": memory_kind,
                "memory_scope": memory_scope,
                "is_pinned": 1 if is_pinned else 0,
                "updated_at": now_utc_timestamp(),
                "memory_id": memory_id,
                "user_id": user_id,
            },
        )
    if not result.rowcount:
        return None
    return get_turn_memory_for_user(user_id, memory_id)


def delete_turn_memory_for_user(user_id: str, memory_id: str) -> bool:
    ensure_structured_storage_ready()
    timestamp = now_utc_timestamp()
    with get_structured_store_engine().begin() as connection:
        result = connection.execute(
            text(
                """
                UPDATE turn_memories
                SET deleted_at = :deleted_at, updated_at = :updated_at
                WHERE memory_id = :memory_id AND user_id = :user_id
                  AND deleted_at IS NULL
                """
            ),
            {
                "deleted_at": timestamp,
                "updated_at": timestamp,
                "memory_id": memory_id,
                "user_id": user_id,
            },
        )
    return bool(result.rowcount)


def delete_thread_memories_for_user(
    user_id: str,
    thread_id: str,
    *,
    include_global: bool = False,
) -> int:
    scope_condition = "" if include_global else "AND memory_scope = 'thread'"
    sql = f"""
        UPDATE turn_memories
        SET deleted_at = :deleted_at, updated_at = :updated_at
        WHERE user_id = :user_id AND thread_id = :thread_id
          AND deleted_at IS NULL {scope_condition}
        """  # nosec B608
    timestamp = now_utc_timestamp()
    ensure_structured_storage_ready()
    with get_structured_store_engine().begin() as connection:
        result = connection.execute(
            text(sql),
            {
                "deleted_at": timestamp,
                "updated_at": timestamp,
                "user_id": user_id,
                "thread_id": thread_id,
            },
        )
    return int(result.rowcount or 0)
