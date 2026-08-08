from __future__ import annotations

import json
import unittest
import zipfile
from io import BytesIO

from deepresearch.application.report_export import export_report


class ReportExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = {
            "report_id": "report-1",
            "project_id": "project-1",
            "run_id": "run-1",
            "version_no": 2,
            "report_kind": "verified_review",
            "status": "draft",
            "content": "# 证据综述\n\n## Findings\n\n- Grounded retrieval improved precision.[^1]\n\n[^1]: Example, p. 3.",
            "metadata": {"verification": {"claims_supported": 1}},
            "created_at": "2026-07-20 00:00:00",
        }

    def test_markdown_and_json_preserve_verified_content(self) -> None:
        markdown, markdown_type, filename = export_report(self.report, "markdown")
        self.assertIn("证据综述", markdown.decode("utf-8"))
        self.assertEqual(markdown_type, "text/markdown; charset=utf-8")
        self.assertTrue(filename.endswith("-v2.md"))
        payload, _, _ = export_report(self.report, "json")
        self.assertEqual(json.loads(payload)["metadata"]["verification"]["claims_supported"], 1)

    def test_docx_and_pdf_are_real_document_formats(self) -> None:
        docx_payload, _, _ = export_report(self.report, "docx")
        self.assertTrue(docx_payload.startswith(b"PK"))
        with zipfile.ZipFile(BytesIO(docx_payload)) as archive:
            self.assertIn("[Content_Types].xml", archive.namelist())
            self.assertIn("word/document.xml", archive.namelist())
        pdf_payload, _, _ = export_report(self.report, "pdf")
        self.assertTrue(pdf_payload.startswith(b"%PDF"))
        self.assertGreater(len(pdf_payload), 1000)

    def test_unknown_format_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported"):
            export_report(self.report, "exe")


if __name__ == "__main__":
    unittest.main()
