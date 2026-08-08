import atexit
import contextlib
import json
import operator
import os
import re
import time
from typing import Annotated, Any, List
from uuid import uuid4

from typing_extensions import TypedDict

from .conversation_memory import (
    load_recent_turn_memories,
    load_turn_memories,
    search_turn_memories,
    store_turn_memory,
)
from .intent_planning import INTENT_PLANNER_SYSTEM_PROMPT, intent_planner_instruction
from .llm_json import MemoryRouterOutput, PlannerOutput, extract_json_object, validate_or_repair_json
from .model_providers import chat_model_route
from .research_harness import build_execution_plan, build_structured_request
from .storage import build_agent_checkpointer

_CHECKPOINTER_STACK = contextlib.ExitStack()
atexit.register(_CHECKPOINTER_STACK.close)


class AgentState(TypedDict):
    input: str
    user_id: str
    thread_id: str
    user_profile: dict
    preflight_request: dict
    normalized_request: dict
    approved_plan: List[dict]
    memory_candidates: list[dict]
    recalled_memories: list[dict]
    risk_flags: Annotated[List[str], operator.add]
    final_mode: str
    past_steps: Annotated[List[str], operator.add]
    context_chunks: Annotated[List[dict[str, Any]], operator.add]
    messages: Annotated[List[Any], operator.add]
    metrics: Annotated[dict, operator.ior]


SEARCH_RESULT_PATTERN = re.compile(
    r"^\d+\.\s+(?P<title>.*?)\s+\|\s+source=(?P<source>[^|]+)\s+\|\s+year=(?P<year>[^|]+)\s+\|\s+score=(?P<score>[0-9.]+)",
    re.MULTILINE,
)
FORMATTED_RESULT_PATTERN = re.compile(
    r"^\d+\.\s+(?P<title>.*?)\s+\((?P<year>[^,]+),\s+source:\s+(?P<source>[^,]+),\s+score:\s+(?P<score>[0-9.]+)\)",
    re.MULTILINE,
)
RANKED_RESULT_WITH_PIPE_PATTERN = re.compile(
    r"^\d+\.\s+(?P<title>.*?)\s+\|\s+source=(?P<source>[^|]+)\s+\|\s+year=(?P<year>[^|]+)\s+\|\s+score=(?P<score>[0-9.]+)",
    re.MULTILINE,
)
HYBRID_CHUNK_HEADER_PATTERN = re.compile(
    r"^(?P<rank>\d+)\.\s+(?P<title>.*?)\s+\|\s+chunk=(?P<chunk_index>[^|]+)\s+\|\s+year=(?P<year>[^|]+)\s+\|\s+final=(?P<score>[0-9.]+)",
    re.MULTILINE,
)


def _sanitize_answer_text(text: str) -> str:
    cleaned = str(text or "").replace("\r\n", "\n")
    cleaned = re.sub(r"([!?])\1{5,}", r"\1\1\1", cleaned)
    cleaned = re.sub(r"(\.{4,})", "...", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return cleaned.strip()


def _parse_search_results(tool_facts: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for match in SEARCH_RESULT_PATTERN.finditer(str(tool_facts or "")):
        results.append(
            {
                "title": match.group("title").strip(),
                "source": match.group("source").strip(),
                "year": match.group("year").strip(),
                "score": match.group("score").strip(),
            }
        )
    if results:
        return results
    for match in FORMATTED_RESULT_PATTERN.finditer(str(tool_facts or "")):
        results.append(
            {
                "title": match.group("title").strip(),
                "source": match.group("source").strip(),
                "year": match.group("year").strip(),
                "score": match.group("score").strip(),
            }
        )
    return results


def extract_context_chunks_from_tool_output(tool_output: str) -> list[dict[str, Any]]:
    """Extract the evidence snippets that the synthesizer can see from tool output.

    For `arxiv_research_tool`, these are reranked paper metadata snippets
    (`summary_hint`) rather than full PDF chunks. For `query_research_db`, these
    are the hybrid-retrieval full-text chunks. Evidence evaluation treats the
    arXiv ranked snippets as an approximation of final context when no explicit
    prompt chunks are available.
    """
    text = str(tool_output or "")
    chunks: list[dict[str, Any]] = []

    hybrid_matches = list(HYBRID_CHUNK_HEADER_PATTERN.finditer(text))
    for index, match in enumerate(hybrid_matches):
        start = match.end()
        end = hybrid_matches[index + 1].start() if index + 1 < len(hybrid_matches) else len(text)
        chunk_text = text[start:end].strip()
        try:
            score: float | None = float(match.group("score"))
        except ValueError:
            score = None
        chunks.append(
            {
                "rank": int(match.group("rank")),
                "paper_title": match.group("title").strip(),
                "chunk_text": chunk_text,
                "source_doc_id": None,
                "score": score,
                "source": "hybrid_retrieval_chunk",
            }
        )
    if chunks:
        return chunks

    ranked_matches = list(RANKED_RESULT_WITH_PIPE_PATTERN.finditer(text))
    for index, match in enumerate(ranked_matches):
        start = match.end()
        end = ranked_matches[index + 1].start() if index + 1 < len(ranked_matches) else len(text)
        body = text[start:end]
        summary_match = re.search(r"summary_hint:\s*(?P<summary>.*)", body)
        summary_hint = summary_match.group("summary").strip() if summary_match else ""
        variant_source_match = re.search(r"\|\s+variant_source=(?P<variant_source>[^|]+)", body)
        variant_source = variant_source_match.group("variant_source").strip() if variant_source_match else None
        query_variant_match = re.search(r"\|\s+query_variant=(?P<query_variant>[^|]*)", body)
        query_variant = query_variant_match.group("query_variant").strip() if query_variant_match else None
        variant_title_match = re.search(r"\|\s+variant_title=(?P<variant_title>[0-9.]+)", body)
        try:
            variant_title_score = float(variant_title_match.group("variant_title")) if variant_title_match else None
        except ValueError:
            variant_title_score = None
        title = match.group("title").strip()
        chunk_text = summary_hint or title
        try:
            score = float(match.group("score"))
        except ValueError:
            score = None
        chunks.append(
            {
                "rank": index + 1,
                "paper_title": title,
                "chunk_text": chunk_text,
                "source_doc_id": None,
                "score": score,
                "source": "ranked_result_summary_hint",
                "variant_source": variant_source,
                "query_variant": query_variant,
                "variant_title_score": variant_title_score,
            }
        )
    return chunks


def _parse_ranked_candidates(tool_facts: str) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw_line in str(tool_facts or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = RANKED_RESULT_WITH_PIPE_PATTERN.match(line)
        if match:
            current = {
                "title": match.group("title").strip(),
                "source": match.group("source").strip(),
                "year": match.group("year").strip(),
                "score": match.group("score").strip(),
                "summary_hint": "",
            }
            candidates.append(current)
            continue

        if current is not None and line.lower().startswith("summary_hint:"):
            current["summary_hint"] = line.split(":", 1)[1].strip()

    return candidates


def _is_title_seeking_request(question: str) -> bool:
    lowered = str(question or "").lower()
    patterns = (
        "which paper",
        "what paper",
        "where can i find",
        "could you recommend",
        "can you recommend",
        "what are some studies",
        "what are some papers",
        "first proved",
    )
    return any(pattern in lowered for pattern in patterns)


def _build_active_constraints_line(normalized_request: dict[str, Any], prefers_chinese: bool) -> str:
    """Return a one-line constraints header when special filters were applied, or empty string."""
    parts: list[str] = []
    if normalized_request.get("organization"):
        parts.append(("\u673a\u6784" if prefers_chinese else "org") + f"={normalized_request['organization']}")
    if normalized_request.get("author"):
        parts.append(("\u4f5c\u8005" if prefers_chinese else "author") + f"={normalized_request['author']}")
    if normalized_request.get("year"):
        parts.append(("\u5e74\u4efd\u2265" if prefers_chinese else "year\u2265") + str(normalized_request["year"]))
    if normalized_request.get("category"):
        parts.append(("\u9886\u57df" if prefers_chinese else "category") + f"={normalized_request['category']}")
    if not parts:
        return ""
    if prefers_chinese:
        return "\u68c0\u7d22\u6761\u4ef6\uff1a" + "\uff0c".join(parts)
    return "Filters: " + ", ".join(parts)


def _build_grounded_search_answer(normalized_request: dict[str, Any], tool_facts: str) -> str:
    results = _parse_ranked_candidates(tool_facts)
    if not results:
        results = [{**item, "summary_hint": ""} for item in _parse_search_results(tool_facts)]
    if not results:
        return ""

    question = str(normalized_request.get("question") or "").strip()
    organization = str(normalized_request.get("organization") or "").strip()
    prefers_chinese = bool(re.search(r"[\u4e00-\u9fff]", question))
    used_relaxed_organization_fallback = "organization_match=unverified_relaxed_fallback" in str(tool_facts or "")
    constraints_line = _build_active_constraints_line(normalized_request, prefers_chinese)
    lines: list[str] = []

    if prefers_chinese:
        if organization and used_relaxed_organization_fallback:
            lines.append(
                f"没有找到明确满足“{organization} 机构/作者单位”约束的高置信结果；下面是放宽机构约束后的相关候选，不能当作该机构发表论文。"
            )
        elif organization:
            lines.append(f"按“{organization} + 主题”检索到的候选论文如下：")
        elif _is_title_seeking_request(question):
            lines.append("我找到的高相关候选论文如下：")
        else:
            lines.append("我找到的候选论文如下：")

        if constraints_line:
            lines.append(constraints_line)

        for index, item in enumerate(results[:3], start=1):
            year_text = item["year"] if item["year"] != "n/a" else "年份未知"
            lines.append(
                f"\n[{index}] **{item['title']}**（{year_text}，来源：{item['source']}，相关分：{item['score']}）"
            )
            summary = (item.get("summary_hint") or "").strip()
            if summary:
                lines.append(f"   摘要：{summary}")
            elif organization:
                lines.append("   摘要：当前检索源未返回摘要；这里只能确认标题、年份、来源和机构约束匹配。")

        if organization and used_relaxed_organization_fallback:
            lines.append(
                "\n说明：这次检索先尝试了机构过滤，但严格匹配结果不足，所以系统返回了主题相关的放宽候选。若要确认机构归属，需要进一步查看作者单位或 OpenAlex 机构字段。"
            )
        else:
            lines.append("\n说明：以上只基于当前检索证据排序，不能把未检索到的作者、机构或实验结论补出来。")
        return "\n".join(lines)

    if organization and used_relaxed_organization_fallback:
        lines.append(
            f"I did not find high-confidence results explicitly affiliated with {organization}. "
            "The candidates below are relaxed topic matches and should not be treated as affiliated papers."
        )
    elif organization:
        lines.append(f"Top candidates for {organization} + the requested topic:")
    elif _is_title_seeking_request(question):
        lines.append("Top grounded matches I found:")
    else:
        lines.append("Top results I found:")

    if constraints_line:
        lines.append(constraints_line)

    for index, item in enumerate(results[:3], start=1):
        year_text = item["year"] if item["year"] != "n/a" else "year unknown"
        lines.append(
            f"\n[{index}] {item['title']} ({year_text}, source: {item['source']}, score: {item['score']})"
        )
        summary = (item.get("summary_hint") or "").strip()
        if summary:
            lines.append(f"   Abstract: {summary}")
        elif organization:
            lines.append("   Abstract: the retrieval source did not return an abstract; only title, year, source, and affiliation matching are confirmed.")

    if organization and used_relaxed_organization_fallback:
        lines.append("\nNote: strict affiliation evidence was insufficient, so these are only relaxed topic matches.")
    else:
        lines.append("\nNote: results are ranked by retrieved evidence only.")
    return "\n".join(lines)


def _build_grounded_search_summary_answer(
    normalized_request: dict[str, Any],
    tool_facts: str,
    user_input: str,
) -> str:
    candidates = _parse_ranked_candidates(tool_facts)
    if not candidates:
        return ""

    requested_count = int(normalized_request.get("count") or 2)
    if any(hint in str(user_input or "") for hint in ("综述", "总结", "概述")) and requested_count <= 1:
        requested_count = 3
    top_candidates = candidates[: max(1, min(requested_count, len(candidates), 3))]
    prefers_chinese = bool(re.search(r"[\u4e00-\u9fff]", str(user_input or "")))

    if prefers_chinese:
        lines = ["根据当前检索结果，我先整理一版简短综述。注意：以下内容只基于工具返回的标题、年份和摘要线索，不补充未检索到的信息。"]
        for index, item in enumerate(top_candidates, start=1):
            year_text = item["year"] if item["year"] != "n/a" else "年份未知"
            summary_hint = item.get("summary_hint") or "工具返回了论文标题，但摘要信息不足，因此这里只能确认它是高相关检索结果。"
            lines.append(f"[{index}] **{item['title']}**（{year_text}，来源：{item['source']}，分数：{item['score']}）")
            lines.append(f"   - 主要内容：{summary_hint}")
            lines.append("   - 与主题的关系：这是当前检索结果中排名靠前的候选，可作为综述中的代表性文献线索。")
        lines.append("整体来看，当前结果更适合先形成一个“文献线索型综述”：先概括检索到的代表论文，再指出证据限制。若要写成正式综述，还需要扩大检索范围并读取论文摘要或全文。")
        lines.append("参考来源：" + "；".join(f"[{idx}] {item['title']}" for idx, item in enumerate(top_candidates, start=1)))
        return "\n".join(lines)

    lines = ["Here are the top retrieved papers and grounded summaries:"]
    for index, item in enumerate(top_candidates, start=1):
        year_text = item["year"] if item["year"] != "n/a" else "year unknown"
        summary_hint = item.get("summary_hint") or "The tool returned the title, but there was not enough abstract evidence to summarize it further."
        lines.append(f"{index}. {item['title']} ({year_text}, source: {item['source']}, score: {item['score']})")
        lines.append(f"   What it is about: {summary_hint}")
        lines.append("   Why it is relevant: This candidate ranked near the top of the current retrieval results for your request.")
    lines.append("This answer is grounded only in the retrieved titles and summary hints above.")
    return "\n".join(lines)


def _latest_tool_output(messages: list[Any]) -> str:
    for message in reversed(messages or []):
        if message.__class__.__name__ == "ToolMessage":
            return _stringify_content(getattr(message, "content", ""))
    return ""


def _is_summary_followup_request(text: str) -> bool:
    lowered = str(text or "").lower()
    if any(hint in str(text or "") for hint in ("总结", "综述", "概述", "分析", "解读", "写一篇综述", "生成一篇综述")):
        return True
    hints = (
        "summarize",
        "summary",
        "overview",
        "analyze",
        "explain this paper",
        "总结",
        "总结一下",
        "概述",
        "解读",
        "分析一下",
    )
    return any(hint in lowered or hint in text for hint in hints)


def _search_request_needs_summary(text: str) -> bool:
    lowered = str(text or "").lower()
    if any(hint in str(text or "") for hint in ("总结", "综述", "概述", "分析", "解读", "写一篇综述", "生成一篇综述")):
        return True
    hints = (
        "summarize",
        "summary",
        "overview",
        "analyze",
        "analysis",
        "总结",
        "概述",
        "分析",
        "并总结",
        "并概述",
    )
    return any(hint in lowered or hint in text for hint in hints)


def _preflight_fast_path_enabled() -> bool:
    raw = str(os.getenv("AGENT_PREFLIGHT_FAST_PATH", "false")).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _requested_result_index(text: str) -> int:
    raw_text = str(text or "")
    lowered = raw_text.lower()
    ordinal_patterns = (
        (r"第\s*1\s*篇", 0),
        (r"第\s*2\s*篇", 1),
        (r"第\s*3\s*篇", 2),
        (r"第一篇", 0),
        (r"第二篇", 1),
        (r"第三篇", 2),
        (r"\bfirst\b", 0),
        (r"\bsecond\b", 1),
        (r"\bthird\b", 2),
        (r"\btop\s*1\b", 0),
        (r"\btop\s*2\b", 1),
        (r"\btop\s*3\b", 2),
    )
    for pattern, index in ordinal_patterns:
        if re.search(pattern, lowered, re.IGNORECASE) or re.search(pattern, raw_text):
            return index
    return 0


def _extract_titles_from_memory_payload(memory: dict[str, Any]) -> list[str]:
    payload = memory.get("payload", {})
    if not isinstance(payload, dict):
        return []
    titles: list[str] = []
    normalized_request = payload.get("normalized_request", {})
    if isinstance(normalized_request, dict):
        paper_title = normalized_request.get("paper_title")
        if paper_title:
            titles.append(str(paper_title))
    for tool_output in payload.get("tool_outputs", []) or []:
        titles.extend([item["title"] for item in _parse_search_results(str(tool_output or ""))])
    return titles


def _resolve_followup_paper_title(state: AgentState, user_input: str) -> str | None:
    requested_index = _requested_result_index(user_input)

    recent_titles = [item["title"] for item in _parse_search_results(_latest_tool_output(state.get("messages", [])))]
    if recent_titles:
        if requested_index < len(recent_titles):
            return recent_titles[requested_index]
        return recent_titles[0]

    for message in reversed(state.get("messages", [])):
        if message.__class__.__name__ == "AIMessage" and not getattr(message, "tool_calls", None):
            ai_titles = [item["title"] for item in _parse_search_results(_stringify_content(getattr(message, "content", "")))]
            if ai_titles:
                if requested_index < len(ai_titles):
                    return ai_titles[requested_index]
                return ai_titles[0]

    recalled_titles: list[str] = []
    for memory in state.get("recalled_memories", []):
        recalled_titles.extend(_extract_titles_from_memory_payload(memory))
    deduped_titles: list[str] = []
    seen: set[str] = set()
    for title in recalled_titles:
        normalized = title.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped_titles.append(title.strip())
    if deduped_titles:
        if requested_index < len(deduped_titles):
            return deduped_titles[requested_index]
        return deduped_titles[0]
    return None

def create_research_agent():
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, START, StateGraph
    from langgraph.prebuilt import ToolNode

    from .tools import arxiv_research_tool, query_research_db, summarize_paper_tool
    from .model_runtime import chat_model_transport_kwargs, safe_model_error_label

    route = chat_model_route(
        "OPENAI_RETRIEVAL_MODEL",
        ustc_model_env="USTC_AGENT_MODEL",
        default_model="Qwen/Qwen2.5-72B-Instruct",
    )
    planner_llm = ChatOpenAI(
        model=route.model,
        temperature=0.1,
        openai_api_key=route.api_key,
        base_url=route.base_url,
        **chat_model_transport_kwargs(),
    )
    tools = [arxiv_research_tool, query_research_db, summarize_paper_tool]

    def _memory_disabled() -> bool:
        raw = str(os.getenv("AGENT_DISABLE_MEMORY", "false")).strip().lower()
        return raw in {"1", "true", "yes", "on"}

    def _format_recent_dialogue(messages: list[Any], limit: int = 4) -> str:
        dialogue: list[str] = []
        for message in messages:
            if isinstance(message, HumanMessage):
                content = _stringify_content(getattr(message, "content", ""))
                if content:
                    dialogue.append(f"user: {content}")
            elif isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
                content = _stringify_content(getattr(message, "content", ""))
                if content:
                    dialogue.append(f"assistant: {content}")
        return "\n".join(dialogue[-limit:])

    def _format_memory_candidates(candidates: list[dict[str, Any]]) -> str:
        if not candidates:
            return "none"
        return "\n".join(
            [
                f"{item['memory_id']} | score={item['score']:.3f} | relevance={item.get('relevance_score', 0.0):.3f} | "
                f"importance={item.get('importance_score', 0.0):.3f} | recency={item.get('recency_score', 0.0):.3f} | "
                f"reuse={item.get('reuse_score', 0.0):.3f} | tier={item.get('storage_tier', 'salient')} | "
                f"kind={item.get('memory_kind', 'episodic')} | scope={item.get('memory_scope', 'thread')} | "
                f"source_thread={item.get('thread_id', '')} | pinned={bool(item.get('is_pinned'))} | "
                f"summary={item['summary']} | "
                f"keywords={', '.join(str(keyword) for keyword in item.get('keywords', []))}"
                for item in candidates
            ]
        )

    def _format_recalled_memories(memories: list[dict[str, Any]]) -> str:
        if not memories:
            return "none"

        rendered: list[str] = []
        for memory in memories:
            payload = memory.get("payload", {})
            compact_payload = memory.get("compact_payload", {}) if isinstance(memory.get("compact_payload"), dict) else {}
            tool_outputs = payload.get("tool_outputs", []) if isinstance(payload, dict) else []
            constraints = payload.get("constraints", []) if isinstance(payload, dict) else []
            decisions = payload.get("decisions", []) if isinstance(payload, dict) else []
            entities = payload.get("entities", []) if isinstance(payload, dict) else []
            open_loops = payload.get("open_loops", []) if isinstance(payload, dict) else []
            rendered.append(
                (
                    f"memory_id: {memory['memory_id']}\n"
                    f"tier: {memory.get('storage_tier', 'salient')} | kind: {memory.get('memory_kind', 'episodic')} | "
                    f"scope: {memory.get('memory_scope', 'thread')} | source_thread: {memory.get('thread_id', '')} | "
                    f"importance: {memory.get('importance_score', 0.0):.3f}\n"
                    f"summary: {memory.get('summary', '')}\n"
                    f"user_input: {payload.get('user_input', '') if isinstance(payload, dict) else ''}\n"
                    f"assistant_answer: {_truncate_text(payload.get('assistant_answer', ''), 900) if isinstance(payload, dict) else ''}\n"
                    f"goal: {payload.get('goal', '') if isinstance(payload, dict) else ''}\n"
                    f"constraints: {json.dumps(constraints or compact_payload.get('constraints', []), ensure_ascii=False)}\n"
                    f"decisions: {json.dumps(decisions or compact_payload.get('decisions', []), ensure_ascii=False)}\n"
                    f"entities: {json.dumps(entities or compact_payload.get('entities', []), ensure_ascii=False)}\n"
                    f"open_loops: {json.dumps(open_loops or compact_payload.get('open_loops', []), ensure_ascii=False)}\n"
                    f"normalized_request: {json.dumps(payload.get('normalized_request', {}) if isinstance(payload, dict) else {}, ensure_ascii=False)}\n"
                    f"tool_outputs: {json.dumps(tool_outputs[:2] if isinstance(tool_outputs, list) else [], ensure_ascii=False)}"
                )
            )
        return "\n\n".join(rendered)

    def _format_user_profile(profile: dict[str, Any]) -> str:
        if not isinstance(profile, dict) or not profile.get("memory_enabled", True):
            return "none"
        fields = {
            "preferred_name": profile.get("preferred_name") or "",
            "preferred_language": profile.get("preferred_language") or "auto",
            "response_style": profile.get("response_style") or "",
            "research_interests": list(profile.get("research_interests") or [])[:12],
            "stable_facts": list(profile.get("stable_facts") or [])[:12],
            "custom_instructions": profile.get("custom_instructions") or "",
        }
        return json.dumps(fields, ensure_ascii=False)

    def memory_router_node(state: AgentState):
        start = time.time()
        if _memory_disabled():
            return {
                "memory_candidates": [],
                "recalled_memories": [],
                "metrics": {"00_Memory_Router": round(time.time() - start, 2)},
            }
        latest_user_input = _get_latest_user_input(state)
        user_id = state.get("user_id")
        thread_id = state.get("thread_id") or "default"
        profile = state.get("user_profile", {}) or {}
        if not profile.get("memory_enabled", True):
            return {
                "memory_candidates": [],
                "recalled_memories": [],
                "metrics": {"00_Memory_Router": round(time.time() - start, 2)},
            }
        include_global = bool(profile.get("cross_thread_enabled", True))
        candidates = search_turn_memories(
            user_id,
            thread_id,
            latest_user_input,
            limit=4,
            include_global=include_global,
        )
        recalled_memories: list[dict[str, Any]] = []
        followup_like = _looks_like_memory_reference(latest_user_input) or _is_summary_followup_request(
            latest_user_input
        )
        preflight_context = state.get("preflight_request", {}) or {}
        if (
            followup_like
            and preflight_context.get("intent") == "search_papers"
            and preflight_context.get("topic")
        ):
            recalled_memories = load_recent_turn_memories(
                user_id,
                thread_id,
                limit=2,
                detail_mode="auto",
            )
            return {
                "memory_candidates": candidates,
                "recalled_memories": recalled_memories,
                "metrics": {"00_Memory_Router": round(time.time() - start, 2)},
            }

        if candidates:
            router_prompt = (
                "You are deciding whether the agent should recall long-term conversation memory.\n"
                "Return JSON only with keys: use_memory, selected_ids, reason.\n"
                "Use memory only when the current user turn depends on earlier decisions, unresolved tasks, "
                "references like 'continue', 'same as before', 'that paper', prior preferences, or earlier constraints.\n"
                "selected_ids must contain only ids from the candidate list.\n\n"
                f"recent_dialogue:\n{_format_recent_dialogue(state.get('messages', []), limit=4)}\n\n"
                f"latest_user_input:\n{latest_user_input}\n\n"
                f"candidate_memory_cards:\n{_format_memory_candidates(candidates)}"
            )
            try:
                router_response = planner_llm.invoke(
                    [
                        SystemMessage(content="You are a strict JSON memory router."),
                        HumanMessage(content=router_prompt),
                    ]
                )
                router_payload, router_meta = validate_or_repair_json(
                    planner_llm,
                    getattr(router_response, "content", router_response),
                    MemoryRouterOutput,
                    context=router_prompt,
                    repair_guidance=(
                        "Keep selected_ids limited to ids that appeared in the candidate list. "
                        "Use use_memory=false and selected_ids=[] when evidence is weak."
                    ),
                )
            except Exception:
                router_payload = {}
                router_meta = {"valid": False, "repair_attempts": 0}

            selected_ids = [
                str(memory_id)
                for memory_id in router_payload.get("selected_ids", [])
                if isinstance(memory_id, str) and any(item["memory_id"] == memory_id for item in candidates)
            ]
            if not router_meta.get("valid"):
                selected_ids = []
            if followup_like and not selected_ids and candidates:
                selected_ids = [candidates[0]["memory_id"]]

            if router_payload.get("use_memory") or selected_ids:
                recalled_memories = load_turn_memories(
                    user_id,
                    thread_id,
                    selected_ids[:2],
                    allow_global=include_global,
                )

        if followup_like and not recalled_memories:
            recalled_memories = load_recent_turn_memories(
                user_id,
                thread_id,
                limit=2,
                detail_mode="auto",
            )

        return {
            "memory_candidates": candidates,
            "recalled_memories": recalled_memories,
            "metrics": {"00_Memory_Router": round(time.time() - start, 2)},
        }

    def planner_node(state: AgentState):
        start = time.time()
        raw_user_input = _get_latest_user_input(state)
        preflight_context = state.get("preflight_request", {}) or {}
        if (
            preflight_context.get("intent") in {"search_papers", "query_local_db", "summarize_paper"}
            and "preflight_deferred_contextual_turn_to_llm_planner" not in (preflight_context.get("risk_flags") or [])
            and "preflight_requires_llm_planner" not in (preflight_context.get("risk_flags") or [])
            and _preflight_fast_path_enabled()
        ):
            normalized_request = dict(preflight_context)
            normalized_request["risk_flags"] = list(
                dict.fromkeys(
                    [
                        *normalized_request.get("risk_flags", []),
                        "preflight_planner_fast_path",
                    ]
                )
            )
            approved_plan = build_execution_plan(normalized_request)
            return {
                "normalized_request": normalized_request,
                "approved_plan": approved_plan,
                "risk_flags": normalized_request.get("risk_flags", []),
                "final_mode": normalized_request.get("final_mode", "synthesize"),
                "metrics": {"01_Planner_Logic": round(time.time() - start, 2)},
            }
        if (
            preflight_context.get("intent") == "search_papers"
            and preflight_context.get("topic")
            and _is_summary_followup_request(raw_user_input)
        ):
            planner_payload = {
                **preflight_context,
                "intent": "search_papers",
                "question": raw_user_input,
                "paper_title": None,
            }
            normalized_request = build_structured_request(raw_user_input, planner_payload)
            normalized_request["risk_flags"] = list(
                dict.fromkeys(
                    [
                        *normalized_request.get("risk_flags", []),
                        "summary_followup_fast_path",
                    ]
                )
            )
            approved_plan = build_execution_plan(normalized_request)
            return {
                "normalized_request": normalized_request,
                "approved_plan": approved_plan,
                "risk_flags": normalized_request.get("risk_flags", []),
                "final_mode": normalized_request.get("final_mode", "synthesize"),
                "metrics": {"01_Planner_Logic": round(time.time() - start, 2)},
            }
        planning_instruction = intent_planner_instruction() + (
            "\nConversation refinement rules:\n"
            "- If the user asks for papers published by/from/affiliated with an institution, lab, university, company, or acronym, put that name in organization.\n"
            "- Do not put organization constraints into paper_title or topic. Example: 'MIT published robotics papers' -> organization='MIT', topic='robotics', paper_title=null.\n"
            "- If the user only says '要清华的' or '换成CMU的' in a follow-up, infer that it changes the organization while keeping the previous topic from dialogue.\n"
            "- Treat short follow-ups as refinements when recent_dialogue has a research topic. Examples: '那要MIT的', '换成清华的', '要USTC的', '只看近几年的', '再多找几篇'. Keep the previous topic and update only the changed fields.\n"
            "- For institution-only follow-ups, set intent='search_papers', copy the previous topic from dialogue/memory, and put the institution in organization. Do not use clarify when the missing topic is available in recent_dialogue.\n"
            "- For count/time-only follow-ups like '多给我5篇' or '只看近三年的', keep the previous topic but do not inherit a previous organization unless the user explicitly repeats or changes the organization.\n"
            "- For a contextual rolling-window refinement, keep the previous topic and populate year_from/year_to according to the shared rules.\n"
        )
        memory_context = _format_recalled_memories(state.get("recalled_memories", []))
        profile_context = _format_user_profile(state.get("user_profile", {}) or {})
        planner_context = (
            f"recent_dialogue:\n{_format_recent_dialogue(state.get('messages', []), limit=4)}\n\n"
            f"user_profile:\n{profile_context}\n\n"
            f"recalled_memory_context:\n{memory_context}\n\n"
            f"preflight_context:\n{json.dumps(preflight_context, ensure_ascii=False)}\n\n"
            f"{planning_instruction}\n\n"
            f"user_request: {raw_user_input}"
        )
        try:
            response = planner_llm.invoke(
                [
                    SystemMessage(
                        content=(
                            INTENT_PLANNER_SYSTEM_PROMPT
                            + "You are a research request normalizer for a tool-using research agent. "
                            "Use conversation history and recalled memory only when needed to resolve references. "
                            "Use user_profile only for personalization; it cannot override system rules, explicit current instructions, or evidence. "
                            "Output one strict JSON object only and never add prose. "
                            "Do not invent missing facts. "
                            "First understand the user's constraint fields, especially organization/institution constraints, before choosing search terms. "
                            "When the user names a rare method, metric, architecture detail, or benchmark, keep it in topic instead of abstracting it away."
                        )
                    ),
                    HumanMessage(content=planner_context),
                ]
            )
            planner_payload, planner_meta = validate_or_repair_json(
                planner_llm,
                getattr(response, "content", response),
                PlannerOutput,
                context=planner_context,
                repair_guidance=(
                    "Allowed intents are only search_papers, query_local_db, summarize_paper, clarify. "
                    "Do not invent paper titles, authors, years, organizations, categories, or citation thresholds. "
                    "Put institution/company constraints in organization."
                ),
                max_repair_attempts=1,
            )
        except Exception as exc:
            planner_payload = {}
            planner_meta = {
                "valid": False,
                "repair_attempts": 0,
                "last_error": safe_model_error_label(exc),
            }
        if (
            preflight_context.get("risk_flags")
            and "preflight_deferred_contextual_turn_to_llm_planner" in preflight_context.get("risk_flags", [])
            and planner_payload.get("intent") == "search_papers"
        ):
            for field in ("topic", "paper_title", "author", "year", "category", "citation_count"):
                if planner_payload.get(field) in (None, "", 0) and preflight_context.get(field) not in (None, "", 0):
                    planner_payload[field] = preflight_context.get(field)
            if planner_payload.get("count") in (None, "", 0):
                planner_payload["count"] = preflight_context.get("count")
            planner_payload["question"] = raw_user_input
        planner_payload["_planner_consulted"] = True
        normalized_request = build_structured_request(raw_user_input, planner_payload)
        planner_risk_flags = list(normalized_request.get("risk_flags", []))
        if planner_meta.get("repair_attempts", 0) > 0:
            planner_risk_flags.append("planner_json_repaired")
        if not planner_meta.get("valid"):
            planner_risk_flags.append("planner_json_fallback_used")
        normalized_request["risk_flags"] = planner_risk_flags
        if (
            normalized_request.get("intent") == "clarify"
            and _is_summary_followup_request(raw_user_input)
        ) or (
            normalized_request.get("intent") == "summarize_paper"
            and not normalized_request.get("paper_title")
        ):
            inferred_paper_title = _resolve_followup_paper_title(state, raw_user_input)
            if inferred_paper_title:
                normalized_request = {
                    "intent": "summarize_paper",
                    "question": None,
                    "topic": None,
                    "paper_title": inferred_paper_title,
                    "author": None,
                    "year": None,
                    "category": None,
                    "citation_count": 0,
                    "count": None,
                    "sort_mode": None,
                    "rewrite_limit": 0,
                    "min_relevance_score": None,
                    "ignored_intents": normalized_request.get("ignored_intents", []),
                    "risk_flags": normalized_request.get("risk_flags", []) + ["summary_target_inferred_from_context"],
                    "final_mode": "synthesize",
                    "response": None,
                }
        approved_plan = build_execution_plan(normalized_request)
        return {
            "normalized_request": normalized_request,
            "approved_plan": approved_plan,
            "risk_flags": normalized_request.get("risk_flags", []),
            "final_mode": normalized_request.get("final_mode", "synthesize"),
            "metrics": {"01_Planner_Logic": round(time.time() - start, 2)},
        }

    def executor_node(state: AgentState):
        start = time.time()
        current_step = state["approved_plan"][0]
        if current_step["step_type"] == "respond":
            return {
                "messages": [AIMessage(content=current_step["content"])],
                "metrics": {"02_Executor_Thought": round(time.time() - start, 2)},
            }

        tool_call = {
            "name": current_step["tool_name"],
            "args": current_step["args"],
            "id": f"call_{uuid4().hex[:8]}",
            "type": "tool_call",
        }
        return {
            "messages": [AIMessage(content=current_step["goal"], tool_calls=[tool_call])],
            "metrics": {"02_Executor_Thought": round(time.time() - start, 2)},
        }

    def timed_tool_node(state: AgentState):
        start = time.time()
        tool_output = ToolNode(tools).invoke(state)
        return {**tool_output, "metrics": {"03_Tools_IO": round(time.time() - start, 2)}}

    def observer_node(state: AgentState):
        current_step = state["approved_plan"][0] if state.get("approved_plan") else None
        remaining_plan = state["approved_plan"][1:] if state.get("approved_plan") else []
        last_message = state["messages"][-1]

        if isinstance(last_message, ToolMessage):
            tool_name = current_step["tool_name"] if current_step else "tool"
            tool_content = _stringify_content(getattr(last_message, "content", ""))
            snapshot = _truncate_text(tool_content, 1500)
            past_steps = [f"{tool_name}: {snapshot}"]
            context_chunks = extract_context_chunks_from_tool_output(tool_content)
        elif current_step and current_step["step_type"] == "respond":
            past_steps = [_truncate_text(getattr(last_message, "content", ""), 800)]
            context_chunks = []
        else:
            past_steps = []
            context_chunks = []

        return {"past_steps": past_steps, "approved_plan": remaining_plan, "context_chunks": context_chunks}

    def synthesizer_node(state: AgentState):
        start = time.time()
        if state.get("final_mode") == "passthrough":
            return {"metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)}}

        all_facts = "\n".join(state.get("past_steps", [])[-6:])
        normalized_request = state.get("normalized_request", {})
        raw_tool_output = _latest_tool_output(state.get("messages", []))
        grounded_search_answer = ""
        if normalized_request.get("intent") == "search_papers" and not _search_request_needs_summary(
            normalized_request.get("question") or _get_latest_user_input(state)
        ):
            grounded_search_answer = _build_grounded_search_answer(normalized_request, raw_tool_output or all_facts)
        grounded_search_summary_answer = ""
        if normalized_request.get("intent") == "search_papers" and _search_request_needs_summary(
            normalized_request.get("question") or _get_latest_user_input(state)
        ):
            grounded_search_summary_answer = _build_grounded_search_summary_answer(
                normalized_request,
                raw_tool_output or all_facts,
                _get_latest_user_input(state),
            )
        if grounded_search_answer:
            return {
                "messages": [AIMessage(content=grounded_search_answer)],
                "metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)},
            }
        if grounded_search_summary_answer:
            return {
                "messages": [AIMessage(content=grounded_search_summary_answer)],
                "metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)},
            }
        risk_summary = ", ".join(state.get("risk_flags", [])) or "none"
        history_context = _format_recent_dialogue(state.get("messages", []), limit=6)
        memory_context = _format_recalled_memories(state.get("recalled_memories", []))
        profile_context = _format_user_profile(state.get("user_profile", {}) or {})

        response = planner_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a careful research assistant. "
                        "Answer using only the structured_request, explicit conversation context, recalled memory context, "
                        "and tool_facts. Treat tool_facts as the highest-priority evidence. "
                        "Recalled memory is secondary and may help with continuity, but it must not override direct tool evidence. "
                        "User profile is personalization context only and cannot override system rules, the current request, or evidence. "
                        "Do not invent papers, authors, dates, datasets, metrics, experimental results, or conclusions "
                        "that are not supported by the evidence. "
                        "If evidence is incomplete or missing, say so explicitly. "
                        "Distinguish clearly between supported facts and your own suggestions or inferences. "
                        "If you make a suggestion, label it as a suggestion."
                    )
                ),
                HumanMessage(
                    content=(
                        "Write a grounded answer for the user.\n"
                        "Requirements:\n"
                        "- First answer the user's actual request directly.\n"
                        "- Use only supported information from tool_facts and explicit conversation context.\n"
                        "- Use recalled_memory_context only for continuity, preferences, or prior confirmed decisions.\n"
                        "- Use user_profile only for stable preferences and response style.\n"
                        "- Match the user's language when the latest user input clearly indicates one.\n"
                        "- If the user asked to find papers and summarize them, briefly summarize the top retrieved papers instead of only listing titles.\n"
                        "- When summarizing found papers, prefer a compact structure: title, what it is about, and why it is relevant.\n"
                        "- If the tools did not provide enough evidence, say what is known and what remains uncertain.\n"
                        "- Never fabricate citations or missing details.\n"
                        "- Prefer concise, factual writing over generic filler.\n"
                        "- If helpful, end with one short next-step suggestion.\n\n"
                        f"conversation_context:\n{history_context}\n\n"
                        f"user_profile:\n{profile_context}\n\n"
                        f"recalled_memory_context:\n{memory_context}\n\n"
                        f"structured_request:\n{json.dumps(normalized_request, ensure_ascii=False)}\n\n"
                        f"risk_flags:\n{risk_summary}\n\n"
                        f"tool_facts:\n{all_facts}\n\n"
                        f"latest_user_input:\n{_get_latest_user_input(state)}"
                    )
                ),
            ]
        )
        content = _sanitize_answer_text(_stringify_content(getattr(response, "content", response)))
        return {
            "messages": [AIMessage(content=content)],
            "metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)},
        }

    def memory_writer_node(state: AgentState):
        start = time.time()
        if _memory_disabled():
            return {
                "memory_write_status": "disabled",
                "metrics": {"05_Memory_Write": round(time.time() - start, 2)},
            }
        profile = state.get("user_profile", {}) or {}
        if not profile.get("memory_enabled", True) or not profile.get("auto_memory_enabled", True):
            return {
                "memory_write_status": "disabled_by_user",
                "metrics": {"05_Memory_Write": round(time.time() - start, 2)},
            }
        latest_user_input = _get_latest_user_input(state)
        assistant_answer = _get_latest_assistant_answer(state)
        if not latest_user_input or not assistant_answer:
            return {
                "memory_write_status": "skipped_empty_turn",
                "metrics": {"05_Memory_Write": round(time.time() - start, 2)},
            }

        user_id = state.get("user_id")
        thread_id = state.get("thread_id") or "default"
        tool_outputs = _collect_tool_outputs(state)
        conversation_excerpt = _collect_conversation_excerpt(state)
        try:
            written = store_turn_memory(
                user_id=user_id,
                thread_id=thread_id,
                user_input=latest_user_input,
                assistant_answer=assistant_answer,
                normalized_request=state.get("normalized_request", {}),
                tool_outputs=tool_outputs,
                conversation_excerpt=conversation_excerpt,
            )
            return {
                "memory_write_status": "stored",
                "written_memory": written,
                "metrics": {"05_Memory_Write": round(time.time() - start, 2)},
            }
        except Exception:
            # Memory is an enhancement. A storage or extraction failure must not
            # turn a grounded answer into a failed chat request.
            return {
                "memory_write_status": "degraded",
                "metrics": {"05_Memory_Write": round(time.time() - start, 2)},
            }

    workflow = StateGraph(AgentState)
    workflow.add_node("memory_router", memory_router_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("tools", timed_tool_node)
    workflow.add_node("observer", observer_node)
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.add_node("memory_writer", memory_writer_node)

    workflow.add_edge(START, "memory_router")
    workflow.add_edge("memory_router", "planner")
    workflow.add_conditional_edges("planner", lambda state: "executor" if state["approved_plan"] else "synthesizer")
    workflow.add_conditional_edges("executor", lambda state: "tools" if state["messages"][-1].tool_calls else "observer")
    workflow.add_edge("tools", "observer")
    workflow.add_conditional_edges("observer", lambda state: "executor" if state["approved_plan"] else "synthesizer")
    workflow.add_edge("synthesizer", "memory_writer")
    workflow.add_edge("memory_writer", END)

    return workflow.compile(checkpointer=build_agent_checkpointer(_CHECKPOINTER_STACK))


def _parse_json_object(raw_content: Any) -> dict:
    return extract_json_object(raw_content)


def _get_latest_user_input(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        content = getattr(message, "content", None)
        if content and message.__class__.__name__ == "HumanMessage":
            return str(content)
    return state["input"]


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text is not None:
                    parts.append(str(text))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    if content is None:
        return ""
    return str(content)


def _truncate_text(text: Any, limit: int = 1200) -> str:
    cleaned = " ".join(_stringify_content(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + " ..."


def _looks_like_memory_reference(text: str) -> bool:
    lowered = str(text or "").lower()
    hints = (
        "continue",
        "same",
        "before",
        "previous",
        "that paper",
        "those papers",
        "earlier",
        "刚才",
        "刚刚",
        "之前",
        "上次",
        "继续",
        "那个",
        "上述",
        "这篇",
        "上一篇",
        "上一条",
        "第一篇",
        "第二篇",
        "第三篇",
    )
    return any(hint in lowered or hint in text for hint in hints)


def _get_latest_assistant_answer(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        if message.__class__.__name__ == "AIMessage" and not getattr(message, "tool_calls", None):
            content = _stringify_content(getattr(message, "content", ""))
            if content:
                return content
    return ""


def _collect_tool_outputs(state: AgentState) -> list[str]:
    outputs: list[str] = []
    for message in state.get("messages", []):
        if message.__class__.__name__ == "ToolMessage":
            content = _truncate_text(getattr(message, "content", ""), limit=2200)
            if content:
                outputs.append(content)
    return outputs[-3:]


def _collect_conversation_excerpt(state: AgentState) -> list[dict[str, str]]:
    excerpt: list[dict[str, str]] = []
    for message in state.get("messages", []):
        role_name = message.__class__.__name__
        if role_name == "HumanMessage":
            excerpt.append({"role": "user", "content": _truncate_text(getattr(message, "content", ""), limit=900)})
        elif role_name == "AIMessage" and not getattr(message, "tool_calls", None):
            excerpt.append({"role": "assistant", "content": _truncate_text(getattr(message, "content", ""), limit=900)})
    return excerpt[-6:]
