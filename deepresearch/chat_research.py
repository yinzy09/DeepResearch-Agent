"""Delivery bridge from durable research Runs back into chat Threads."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from .conversation_memory import store_turn_memory
from .research_projects import (
    get_chat_research_turn_for_run,
    get_research_report_for_run,
    get_research_run_for_user,
    mark_chat_research_turn_delivered,
)
from .storage import get_user_profile, save_chat_message


LOGGER = logging.getLogger("deepresearch.chat_research")
TERMINAL_RUN_STATUSES = {"completed", "failed", "cancelled"}


def _prefers_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", str(text or "")))


def _delivery_answer(run: dict[str, Any], user_id: str) -> tuple[str, str]:
    run_status = str(run.get("status") or "")
    chinese = _prefers_chinese(str(run.get("query") or ""))
    if run_status == "completed":
        report = get_research_report_for_run(str(run["run_id"]), user_id)
        if report and str(report.get("run_id")) == str(run["run_id"]):
            report_status = str(report.get("status") or "draft").strip().casefold()
            chat_status = "success" if report_status == "verified" else "partial"
            return str(report.get("content") or "").strip(), chat_status
        if chinese:
            return "研究流程已经完成，但报告产物没有成功装配到对话中。你可以直接让我重试。", "partial"
        return "The research run completed, but its report could not be attached to this conversation. You can ask me to retry.", "partial"

    detail = str(run.get("error_message") or "").strip()
    if run_status == "cancelled":
        return ("这次研究已停止。你可以直接继续提问或换一个范围。" if chinese else
                "This research run was stopped. You can continue here or change the scope."), "cancelled"
    if chinese:
        suffix = f"（{detail}）" if detail else ""
        return f"这次研究没有完成{suffix}。你可以直接在当前对话里重试或调整问题。", "error"
    suffix = f" ({detail})" if detail else ""
    return f"This research run did not complete{suffix}. You can retry or refine the request in this conversation.", "error"


def _delivery_metrics(run: dict[str, Any]) -> dict[str, Any]:
    run_metrics = dict(run.get("metrics") or {})
    trace = list(run_metrics.get("decision_trace") or [])
    trace.insert(
        0,
        {
            "stage": "agent_router",
            "decision": "deep_research",
            "reason": "durable chat research turn",
        },
    )
    trace.append(
        {
            "stage": "durable_research",
            "decision": str(run.get("status") or "unknown"),
            "run_id": str(run.get("run_id") or ""),
            "paper_count": int(run_metrics.get("paper_count") or 0),
            "evidence_count": int(run_metrics.get("evidence_count") or 0),
        }
    )
    return {
        **run_metrics,
        "agent_route": "deep_research",
        "research_run_id": str(run.get("run_id") or ""),
        "decision_trace": trace,
    }


def materialize_chat_research_turn(run_id: str, user_id: str) -> dict[str, Any] | None:
    """Idempotently persist a terminal Run as the assistant's chat message."""

    turn = get_chat_research_turn_for_run(run_id, user_id)
    if not turn:
        return None
    run = get_research_run_for_user(run_id, user_id)
    if not run or str(run.get("status")) not in TERMINAL_RUN_STATUSES:
        return None

    answer, chat_status = _delivery_answer(run, user_id)
    metrics = _delivery_metrics(run)
    message = save_chat_message(
        user_id=user_id,
        thread_id=str(turn["thread_id"]),
        role="assistant",
        content=answer,
        metrics=metrics,
        status=chat_status,
        message_id=str(turn["assistant_message_id"]),
    )

    # The deterministic message id makes the visible delivery idempotent.  The
    # conditional state transition elects exactly one process to write memory.
    first_delivery = mark_chat_research_turn_delivered(run_id, user_id)
    if first_delivery:
        profile = get_user_profile(user_id)
        if profile.get("memory_enabled", True) and profile.get("auto_memory_enabled", True):
            try:
                summary_payload = {
                    key: metrics.get(key)
                    for key in ("paper_count", "evidence_count", "claims_supported", "claims_total")
                    if metrics.get(key) is not None
                }
                store_turn_memory(
                    user_id=user_id,
                    thread_id=str(turn["thread_id"]),
                    user_input=str(run.get("query") or ""),
                    assistant_answer=answer[:8000],
                    normalized_request=dict(run.get("normalized_request") or {}),
                    tool_outputs=[f"durable_research_metrics={json.dumps(summary_payload, ensure_ascii=False)}"],
                    conversation_excerpt=[],
                    source_message_id=str(turn["assistant_message_id"]),
                )
            except Exception:
                # Memory is an enhancement and must never invalidate a report.
                LOGGER.warning("chat research memory delivery degraded run_id=%s", run_id)

    return {
        "thread_id": str(turn["thread_id"]),
        "answer": answer,
        "metrics": metrics,
        "status": chat_status,
        "message": message,
    }


def execute_research_run_with_chat_delivery(run_id: str, user_id: str) -> None:
    """Execute a Run and then deliver it when it originated from chat."""

    from .research_run_service import execute_research_run

    try:
        execute_research_run(run_id, user_id)
    finally:
        try:
            materialize_chat_research_turn(run_id, user_id)
        except Exception:
            # The durable Run remains recoverable even when chat delivery is
            # temporarily unavailable; reconnecting the stream retries it.
            LOGGER.exception("chat research delivery failed run_id=%s", run_id)


__all__ = [
    "TERMINAL_RUN_STATUSES",
    "execute_research_run_with_chat_delivery",
    "materialize_chat_research_turn",
]
