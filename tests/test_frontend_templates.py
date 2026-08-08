from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
TEMPLATES = (
    "chat_workspace.html",
    "research_workbench.html",
    "fallback_ui.html",
)


def _contains_repairable_gbk_utf8_mojibake(text: str) -> bool:
    """Catch a common Windows copy/paste corruption without rejecting Chinese."""

    for candidate in re.findall(r"[\u3400-\u9fff]{2,}", text):
        try:
            repaired = candidate.encode("gbk").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if repaired != candidate and re.search(r"[\u3400-\u9fff]", repaired):
            return True
    return False


def test_frontend_templates_are_strict_utf8_and_declare_utf8() -> None:
    for name in TEMPLATES:
        raw = (FRONTEND / name).read_bytes()
        text = raw.decode("utf-8", errors="strict")

        assert '<meta charset="utf-8"' in text.lower(), name
        assert "\ufffd" not in text, name
        assert not _contains_repairable_gbk_utf8_mojibake(text), name


def test_primary_pages_keep_safe_markdown_rendering_contracts() -> None:
    chat = (FRONTEND / "chat_workspace.html").read_text(encoding="utf-8")
    workbench = (FRONTEND / "research_workbench.html").read_text(encoding="utf-8")
    fallback = (FRONTEND / "fallback_ui.html").read_text(encoding="utf-8")

    assert "function renderMarkdown(raw)" in chat
    assert "markdown-table-wrap" in chat
    assert "renderMarkdown(message.content || '')" in chat
    assert "function researchFunnelHTML(message)" in chat
    assert "候选论文不会自动等于正文引用" in chat
    assert "message.metrics = payload.metrics || {}" in chat

    assert '<article id="reportBody"' in workbench
    assert "function renderMarkdown(raw)" in workbench
    assert "function renderReportContent(report)" in workbench
    assert "$('reportBody').innerHTML = renderReportContent(report);" in workbench
    assert "$('reportBody').textContent" not in workbench
    assert "/v2/research-runs/${runId}/papers" in workbench
    assert "有证据论文" in workbench
    assert "正文引用" in workbench

    assert "function md(text)" in fallback
    assert "function setContent(el, content) { el.innerHTML = md(content||\"\"); }" in fallback
