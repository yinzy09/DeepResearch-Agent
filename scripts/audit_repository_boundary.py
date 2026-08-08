from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_FILE_BYTES = 10 * 1024 * 1024

LOCAL_ONLY_PREFIXES = (
    ".local/",
    "_workspace_review/",
    ".evaluation-vault/",
    "docs/status/",
    "docs/evaluation/",
    "eval_dataset/",
    "research_papers/",
)

LOCAL_ONLY_FILES = {
    ".env",
    "docs/architecture/query_expansion.md",
    "docs/evaluation/evaluation_optimization_history.md",
    "docs/evaluation/legacy_evaluation_playbook.md",
    "docs/evaluation/litsearch_evaluation_portfolio.md",
    "scripts/analyze_claim_citation_human_review.py",
    "scripts/analyze_generation_human_review.py",
    "scripts/build_evaluation_portfolio.py",
    "scripts/claim_citation_verification.py",
    "scripts/compare_alias_runs.py",
    "scripts/compare_expansion_runs.py",
    "scripts/compare_rerank_runs.py",
    "scripts/debug.py",
    "scripts/evaluation.py",
    "scripts/evaluate_v2_online.py",
    "scripts/litsearch_eval.py",
    "scripts/litsearch_evidence_eval.py",
    "scripts/litsearch_generation_eval.py",
    "scripts/normalization_replay.py",
    "scripts/test_llm.py",
    "eval_dataset/standard_research_eval.json",
    "requirements.evaluation.txt",
}

INTERNAL_EVALUATION_MODULE_PREFIXES = (
    "deepresearch/evaluation",
    "deepresearch/legacy_litsearch_metrics.py",
    "deepresearch/open_world_",
    "deepresearch/research_evaluation.py",
    "deepresearch/scholarly_index.py",
    "deepresearch/scholarqa_",
    "deepresearch/synergy_",
)

PUBLIC_SCRIPT_FILES = {
    "scripts/__init__.py",
    "scripts/README.md",
    "scripts/audit_repository_boundary.py",
    "scripts/bootstrap_deployment_env.py",
    "scripts/verify_v2_container.py",
    "scripts/verify_v2_staging.py",
}

INTERNAL_CONFIG_TOKENS = (
    "evaluation",
    "litsearch",
    "open_world",
    "scholarqa",
    "synergy",
)

PRIVATE_BASENAMES = {
    "auth.json",
    "cookies",
    "login data",
}

LOCAL_BINARY_SUFFIXES = {
    ".docx",
    ".mov",
    ".mp4",
    ".pdf",
    ".ppt",
    ".pptx",
    ".wav",
}


def _tracked_paths() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return [
        raw.decode("utf-8", errors="surrogateescape").replace("\\", "/")
        for raw in result.stdout.split(b"\0")
        if raw
    ]


def boundary_violations(
    paths: list[str],
    *,
    sizes: dict[str, int] | None = None,
) -> list[dict[str, object]]:
    """Return deterministic policy failures for paths present in the Git index."""

    violations: list[dict[str, object]] = []
    for raw_path in sorted(set(paths)):
        path = raw_path.replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        lowered = path.casefold()
        basename = Path(path).name.casefold()
        suffix = Path(path).suffix.casefold()

        reason: str | None = None
        if path in LOCAL_ONLY_FILES:
            reason = "local-only file is tracked"
        elif any(path.startswith(prefix) for prefix in LOCAL_ONLY_PREFIXES):
            reason = "local-only directory is tracked"
        elif any(path.startswith(prefix) for prefix in INTERNAL_EVALUATION_MODULE_PREFIXES):
            reason = "internal evaluation module is tracked"
        elif path == "deepresearch/infrastructure/scholarly/frozen_corpus.py":
            reason = "internal evaluation connector is tracked"
        elif path.startswith("scripts/") and path not in PUBLIC_SCRIPT_FILES:
            reason = "local-only script is tracked"
        elif path.startswith("configs/") and any(token in lowered for token in INTERNAL_CONFIG_TOKENS):
            reason = "internal evaluation configuration is tracked"
        elif path == "configs/v2_evaluation_gates.json":
            reason = "internal evaluation configuration is tracked"
        elif path.startswith("docs/evaluation/capability_evaluation_") and path.endswith(".md"):
            reason = "dated capability report is tracked"
        elif path.startswith("eval_dataset/litsearch/governance/development-") and path.endswith(
            "-ledger.jsonl"
        ):
            reason = "development run ledger is tracked"
        elif basename in PRIVATE_BASENAMES:
            reason = "credential or browser-profile file is tracked"
        elif lowered.startswith("codex-history-backup-"):
            reason = "agent history backup is tracked"
        elif suffix in LOCAL_BINARY_SUFFIXES:
            reason = "local binary artifact is tracked"

        size = sizes.get(raw_path) if sizes is not None else None
        if reason is None and size is not None and size > MAX_TRACKED_FILE_BYTES:
            reason = f"file exceeds {MAX_TRACKED_FILE_BYTES} byte repository limit"

        if reason is not None:
            item: dict[str, object] = {"path": raw_path, "reason": reason}
            if size is not None:
                item["bytes"] = size
            violations.append(item)
    return violations


def _working_tree_sizes(paths: list[str]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for path in paths:
        candidate = ROOT / path
        try:
            sizes[path] = candidate.stat().st_size
        except OSError:
            # A missing working-tree file is handled by Git/status checks; this
            # audit only governs paths still present in the index.
            continue
    return sizes


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fail when Git tracks local, sensitive, generated, or oversized assets."
    )
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    args = parser.parse_args()

    paths = _tracked_paths()
    violations = boundary_violations(paths, sizes=_working_tree_sizes(paths))
    report = {
        "passed": not violations,
        "tracked_file_count": len(paths),
        "max_tracked_file_bytes": MAX_TRACKED_FILE_BYTES,
        "violations": violations,
    }

    if args.output:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
