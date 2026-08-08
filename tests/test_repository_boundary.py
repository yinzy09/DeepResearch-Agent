from __future__ import annotations

from scripts.audit_repository_boundary import MAX_TRACKED_FILE_BYTES, boundary_violations


def test_repository_boundary_allows_formal_project_assets() -> None:
    paths = [
        ".env.example",
        "deepresearch/api.py",
        "docs/architecture/target_architecture.md",
        "frontend/chat_workspace.html",
        "tests/test_api.py",
    ]

    assert boundary_violations(paths, sizes={path: 100 for path in paths}) == []


def test_repository_boundary_rejects_each_local_asset_class() -> None:
    paths = [
        ".env",
        ".local/notes/plan.md",
        "_workspace_review/unrelated/resume.pdf",
        "docs/status/current_state_and_next_steps.md",
        "docs/evaluation/capability_evaluation_2026-08-01.md",
        "eval_dataset/public-fixture.jsonl",
        "eval_dataset/litsearch/governance/development-portfolio-ledger.jsonl",
        "eval_dataset/litsearch/reports/run/result.json",
        "eval_dataset/standard_research_eval.json",
        "deepresearch/evaluation.py",
        "deepresearch/synergy_agent_harness.py",
        "deepresearch/infrastructure/scholarly/frozen_corpus.py",
        "configs/litsearch_clean_gates.json",
        "research_papers/paper.pdf",
        "scripts/debug.py",
        "scripts/evaluate_litsearch_clean.py",
    ]

    violations = boundary_violations(paths, sizes={path: 100 for path in paths})

    assert {item["path"] for item in violations} == set(paths)


def test_repository_boundary_rejects_oversized_file() -> None:
    path = "assets/public-fixture.jsonl"

    violations = boundary_violations(
        [path],
        sizes={path: MAX_TRACKED_FILE_BYTES + 1},
    )

    assert violations == [
        {
            "path": path,
            "reason": f"file exceeds {MAX_TRACKED_FILE_BYTES} byte repository limit",
            "bytes": MAX_TRACKED_FILE_BYTES + 1,
        }
    ]
