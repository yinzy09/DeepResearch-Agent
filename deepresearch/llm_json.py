import os
import json
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class PlannerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal["search_papers", "query_local_db", "summarize_paper", "clarify"]
    topic: str | None = None
    paper_title: str | None = None
    author: str | None = None
    organization: str | None = None
    year: int | None = None
    year_from: int | None = None
    year_to: int | None = None
    year_is_lower_bound: bool | None = None
    category: str | None = None
    citation_count: int | None = None
    count: int | None = None
    question: str | None = None
    clarification_question: str | None = None
    ignored_intents: list[str] = Field(default_factory=list)


class MemoryRouterOutput(BaseModel):
    use_memory: bool = False
    selected_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class QueryRewriteOutput(BaseModel):
    query: str


class QueryExpansionOutput(BaseModel):
    clue_phrases: list[str] = Field(default_factory=list)
    query_variants: list[str] = Field(default_factory=list)


class CandidateRerankOutput(BaseModel):
    ordered_indices: list[int] = Field(default_factory=list)


class SearchFilterRewriteOutput(BaseModel):
    topic: str | None = None
    author: str | None = None
    category: str | None = None
    query_variants: list[str] = Field(default_factory=list)


class CompactMemoryPayload(BaseModel):
    goal: str = ""
    constraints: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    open_loops: list[str] = Field(default_factory=list)
    tool_takeaways: list[str] = Field(default_factory=list)


class MemoryCardOutput(BaseModel):
    summary: str
    keywords: list[str] = Field(default_factory=list)
    importance_score: float
    memory_kind: Literal["constraint", "preference", "task_state", "decision", "reference", "episodic", "ephemeral"]
    compact_payload: CompactMemoryPayload


def extract_json_object(raw_text: Any) -> dict[str, Any]:
    text = str(raw_text or "").strip()
    fenced = text.replace("```json", "").replace("```", "").strip()
    try:
        payload = json.loads(fenced)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        start = fenced.find("{")
        end = fenced.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {}
        try:
            payload = json.loads(fenced[start : end + 1])
            return payload if isinstance(payload, dict) else {}
        except Exception:
            return {}


def _model_to_dict(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _schema_to_json(schema: type[SchemaT]) -> str:
    if hasattr(schema, "model_json_schema"):
        payload = schema.model_json_schema()
    else:
        payload = schema.schema()
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _validate_payload(schema: type[SchemaT], payload: dict[str, Any]) -> SchemaT:
    if hasattr(schema, "model_validate"):
        return schema.model_validate(payload)
    return schema.parse_obj(payload)


def validate_json_output(raw_text: Any, schema: type[SchemaT]) -> tuple[dict[str, Any], str | None]:
    payload = extract_json_object(raw_text)
    if not payload:
        return {}, "No JSON object could be parsed from the model output."
    try:
        validated = _validate_payload(schema, payload)
        return _model_to_dict(validated), None
    except ValidationError as exc:
        return payload, exc.json()


def validate_or_repair_json(
    llm: Any,
    raw_text: Any,
    schema: type[SchemaT],
    *,
    context: str,
    repair_guidance: str = "",
    max_repair_attempts: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    current_raw = str(raw_text or "")
    repair_attempts = 0
    last_error: str | None = None
    try:
        context_limit = max(1000, int(os.getenv("LLM_JSON_REPAIR_CONTEXT_CHARS", "5000")))
    except ValueError:
        context_limit = 5000
    try:
        raw_limit = max(1000, int(os.getenv("LLM_JSON_REPAIR_RAW_CHARS", "2500")))
    except ValueError:
        raw_limit = 2500

    while True:
        validated_payload, error = validate_json_output(current_raw, schema)
        if error is None:
            return validated_payload, {
                "valid": True,
                "repair_attempts": repair_attempts,
                "last_error": None,
            }

        last_error = error
        if llm is None or repair_attempts >= max_repair_attempts:
            return {}, {
                "valid": False,
                "repair_attempts": repair_attempts,
                "last_error": last_error,
            }

        repair_context = str(context or "")
        if len(repair_context) > context_limit:
            repair_context = repair_context[:context_limit].rstrip() + " ..."
        broken_output = current_raw
        if len(broken_output) > raw_limit:
            broken_output = broken_output[:raw_limit].rstrip() + " ..."
        repair_prompt = (
            "You repair invalid structured outputs for a research agent.\n"
            "Return one JSON object only.\n"
            "Do not add markdown, comments, or explanation.\n"
            "Do not invent unsupported facts.\n"
            "If a field is unknown, prefer null, false, an empty list, or an empty string as appropriate.\n"
        )
        if repair_guidance.strip():
            repair_prompt += repair_guidance.strip() + "\n"
        repair_prompt += (
            f"\nTarget schema:\n{_schema_to_json(schema)}\n\n"
            f"Task context:\n{repair_context}\n\n"
            f"Validation error:\n{last_error}\n\n"
            f"Broken output:\n{broken_output}\n"
        )
        try:
            response = llm.invoke(repair_prompt)
            current_raw = getattr(response, "content", response)
        except Exception as exc:
            return {}, {
                "valid": False,
                "repair_attempts": repair_attempts,
                "last_error": f"{last_error}; repair_invoke_failed={exc}",
            }
        repair_attempts += 1
