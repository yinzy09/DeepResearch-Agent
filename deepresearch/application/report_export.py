"""Export verified reports without changing their claim/citation content."""

from __future__ import annotations

import io
import json
import re
import textwrap
from typing import Any


EXPORT_FORMATS = {"markdown", "json", "docx", "pdf"}


def export_report(report: dict[str, Any], output_format: str) -> tuple[bytes, str, str]:
    selected = str(output_format or "").strip().casefold()
    if selected not in EXPORT_FORMATS:
        raise ValueError(f"unsupported report format: {output_format}")
    stem = _safe_stem(str(report.get("report_kind") or "research-report"))
    version = int(report.get("version_no") or 1)
    content = str(report.get("content") or "")
    if selected == "markdown":
        return content.encode("utf-8"), "text/markdown; charset=utf-8", f"{stem}-v{version}.md"
    if selected == "json":
        payload = {
            "report_id": report.get("report_id"),
            "project_id": report.get("project_id"),
            "run_id": report.get("run_id"),
            "version_no": version,
            "report_kind": report.get("report_kind"),
            "status": report.get("status"),
            "content": content,
            "metadata": report.get("metadata") or {},
            "created_at": report.get("created_at"),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"), "application/json", f"{stem}-v{version}.json"
    if selected == "docx":
        return _to_docx(content), "application/vnd.openxmlformats-officedocument.wordprocessingml.document", f"{stem}-v{version}.docx"
    return _to_pdf(content), "application/pdf", f"{stem}-v{version}.pdf"


def _to_docx(content: str) -> bytes:
    from docx import Document

    document = Document()
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            document.add_paragraph("")
        elif line.startswith("### "):
            document.add_heading(line[4:], level=3)
        elif line.startswith("## "):
            document.add_heading(line[3:], level=2)
        elif line.startswith("# "):
            document.add_heading(line[2:], level=1)
        elif line.startswith("- "):
            document.add_paragraph(line[2:], style="List Bullet")
        else:
            document.add_paragraph(line)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def _to_pdf(content: str) -> bytes:
    import fitz

    document = fitz.open()
    page = document.new_page(width=595, height=842)
    y = 48.0
    for raw_line in content.splitlines():
        source = raw_line.strip() or " "
        wrapped = textwrap.wrap(source, width=88, replace_whitespace=False, drop_whitespace=False) or [" "]
        for line in wrapped:
            if y > 795:
                page = document.new_page(width=595, height=842)
                y = 48.0
            page.insert_text((42, y), line, fontname="china-s", fontsize=9.5, color=(0.08, 0.10, 0.12))
            y += 14.0
        y += 3.0
    payload = document.tobytes(garbage=4, deflate=True)
    document.close()
    return payload


def _safe_stem(value: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-._").lower()
    return stem[:80] or "research-report"
