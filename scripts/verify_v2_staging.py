from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import requests


ROOT = Path(__file__).resolve().parents[1]
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        return int(server.getsockname()[1])


def _wait_for_api(base_url: str, process: subprocess.Popen[Any], timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"API process exited before readiness with code {process.returncode}")
        try:
            response = requests.get(f"{base_url}/healthz", timeout=2)
            if response.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise TimeoutError("API process did not become healthy")


def _request(session: requests.Session, method: str, url: str, **kwargs: Any) -> requests.Response:
    response = session.request(method, url, timeout=30, **kwargs)
    response.raise_for_status()
    return response


def _read_sse(session: requests.Session, url: str) -> dict[str, int | bool]:
    event_count = 0
    stream_ended = False
    with session.get(url, stream=True, timeout=(5, 30)) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines(decode_unicode=True):
            line = str(raw_line or "")
            if line.startswith("event: research_event"):
                event_count += 1
            if line.startswith("event: research_stream_end"):
                stream_ended = True
                break
    return {"events": event_count, "stream_ended": stream_ended}


def _tail(path: Path, limit: int = 30) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a real multi-process API/worker staging verification")
    parser.add_argument(
        "--query",
        default='Find the paper "Attention Is All You Need" and summarize its core architecture',
    )
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--output", default=str(ROOT / "tmp/v2-staging-audit-latest.json"))
    args = parser.parse_args()
    started = time.perf_counter()
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="deepresearch-staging-") as temporary:
        runtime = Path(temporary)
        environment = os.environ.copy()
        for name in list(environment):
            if name.endswith(("_API_KEY", "_TOKEN")):
                environment[name] = ""
        environment.update(
            {
                "PYTHONPATH": str(ROOT),
                "APP_HOST": "127.0.0.1",
                "APP_PORT": str(port),
                "STORAGE_BACKEND": "sqlite",
                "DATABASE_URL": "",
                "SQLITE_STORAGE_DB_PATH": str(runtime / "staging.db"),
                "AGENT_CHECKPOINT_DB_PATH": str(runtime / "checkpoint.db"),
                "LEGACY_CONVERSATION_MEMORY_PATH": str(runtime / "missing-memory.db"),
                "LEGACY_HYBRID_INDEX_PATH": str(runtime / "missing-index.jsonl"),
                "RESEARCH_DOCUMENT_DIR": str(runtime / "documents"),
                "RESEARCH_EXECUTION_MODE": "worker",
                "ALLOW_PUBLIC_REGISTRATION": "true",
                "SECURE_SESSION_COOKIES": "false",
                "DISCOVERY_LLM_QUERY_PLANNING_ENABLED": "false",
                "EVIDENCE_DENSE_RETRIEVAL_ENABLED": "false",
                "OPENAI_API_KEY": "",
                "OPENAI_API_BASE": "",
                "OPENALEX_API_KEY": "",
                "SEMANTIC_SCHOLAR_API_KEY": "",
                "SEMANTIC_SCHOLAR_SEARCH_ENABLED": "false",
                "RESEARCH_WORKER_HEARTBEAT_SECONDS": "1",
                "RESEARCH_WORKER_LEASE_SECONDS": "30",
            }
        )
        api_log = runtime / "api.log"
        worker_log = runtime / "worker.log"
        api_process: subprocess.Popen[Any] | None = None
        report: dict[str, Any] = {"passed": False}
        try:
            migration = subprocess.run(
                [sys.executable, "-m", "deepresearch.migrations"],
                cwd=ROOT,
                env=environment,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if migration.returncode != 0:
                raise RuntimeError("schema migration process failed")
            with api_log.open("w", encoding="utf-8") as log_handle:
                api_process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        "main:app",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--log-level",
                        "warning",
                    ],
                    cwd=ROOT,
                    env=environment,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
                _wait_for_api(base_url, api_process, min(args.timeout, 45.0))

                session = requests.Session()
                username = f"staging-{secrets.token_hex(5)}"
                auth = _request(
                    session,
                    "POST",
                    f"{base_url}/auth/register",
                    json={"username": username, "password": f"S-{secrets.token_urlsafe(24)}"},
                ).json()
                session.headers["Authorization"] = f"Bearer {auth['session_token']}"
                ready = _request(session, "GET", f"{base_url}/readyz").json()
                project = _request(
                    session,
                    "POST",
                    f"{base_url}/v2/projects",
                    json={
                        "title": "Staging release verification",
                        "research_question": args.query,
                        "scope": {
                            "source_names": ["arxiv"],
                            "max_papers": 3,
                            "citation_expansion_depth": 0,
                            "budget": {
                                "max_wall_seconds": max(60, min(int(args.timeout), 600)),
                                "max_papers": 3,
                                "max_documents": 0,
                                "max_query_variants": 2,
                                "max_llm_calls": 0,
                                "max_citation_candidates": 0,
                            },
                        },
                    },
                ).json()
                run = _request(
                    session,
                    "POST",
                    f"{base_url}/v2/projects/{project['project_id']}/research-runs",
                    json={"approve_plan": True},
                ).json()
                if run.get("execution") != "durable_worker":
                    raise RuntimeError("API did not enqueue the run for the durable worker")

                with worker_log.open("w", encoding="utf-8") as worker_handle:
                    worker = subprocess.run(
                        [sys.executable, "-m", "deepresearch.worker", "--once"],
                        cwd=ROOT,
                        env=environment,
                        stdout=worker_handle,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout,
                    )
                if worker.returncode != 0:
                    raise RuntimeError(f"worker process failed with code {worker.returncode}")

                completed = _request(session, "GET", f"{base_url}/v2/research-runs/{run['run_id']}").json()
                if completed.get("status") not in TERMINAL_STATUSES:
                    raise RuntimeError("worker returned without producing a terminal run")
                if completed.get("status") != "completed":
                    raise RuntimeError(f"staging research run ended as {completed.get('status')}")

                project_id = project["project_id"]
                steps = _request(session, "GET", f"{base_url}/v2/research-runs/{run['run_id']}/steps").json()
                papers = _request(session, "GET", f"{base_url}/v2/projects/{project_id}/papers").json()
                evidence = _request(session, "GET", f"{base_url}/v2/projects/{project_id}/evidence").json()
                claims = _request(session, "GET", f"{base_url}/v2/projects/{project_id}/claims").json()
                reports = _request(session, "GET", f"{base_url}/v2/projects/{project_id}/reports").json()
                events = _request(session, "GET", f"{base_url}/v2/research-runs/{run['run_id']}/events").json()
                report = {
                    "passed": False,
                    "run_status": completed.get("status"),
                    "run_metrics": completed.get("metrics"),
                    "artifacts": {
                        "steps": len(steps),
                        "papers": len(papers),
                        "evidence": len(evidence),
                        "claims": len(claims),
                        "reports": len(reports),
                        "events": len(events),
                    },
                    "event_types": [event.get("event_type") for event in events],
                }
                if not papers or not evidence or not claims or not reports:
                    raise RuntimeError("completed run is missing one or more research artifacts")
                if not steps or any(step.get("status") != "completed" for step in steps):
                    raise RuntimeError("completed run contains an incomplete durable step")

                report_id = reports[0]["report_id"]
                export_checks: dict[str, bool] = {}
                for export_format in ("markdown", "json", "docx", "pdf"):
                    payload = _request(
                        session,
                        "GET",
                        f"{base_url}/v2/projects/{project_id}/reports/{report_id}/export?format={export_format}",
                    ).content
                    export_checks[export_format] = {
                        "markdown": payload.startswith(b"#"),
                        "json": payload.lstrip().startswith(b"{"),
                        "docx": payload.startswith(b"PK"),
                        "pdf": payload.startswith(b"%PDF"),
                    }[export_format]
                if not all(export_checks.values()):
                    raise RuntimeError("one or more report export contracts failed")

                sse = _read_sse(session, f"{base_url}/v2/research-runs/{run['run_id']}/events/stream")
                metrics = _request(session, "GET", f"{base_url}/metrics").text
                report = {
                    "passed": bool(sse["stream_ended"] and sse["events"] and "deepresearch_http_requests_total" in metrics),
                    "mode": "multi_process_sqlite_with_live_arxiv",
                    "migration_exit_code": migration.returncode,
                    "api_ready": ready.get("status") == "ready",
                    "worker_exit_code": worker.returncode,
                    "run_status": completed["status"],
                    "artifacts": {
                        "steps": len(steps),
                        "papers": len(papers),
                        "evidence": len(evidence),
                        "claims": len(claims),
                        "reports": len(reports),
                        "events": len(events),
                    },
                    "exports": export_checks,
                    "sse": sse,
                    "metrics_exposed": "deepresearch_http_requests_total" in metrics,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }
                if not report["passed"]:
                    raise RuntimeError("staging verification assertions did not pass")
        except Exception as exc:
            report = {
                **report,
                "passed": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "api_log_tail": _tail(api_log),
                "worker_log_tail": _tail(worker_log),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        finally:
            if api_process is not None and api_process.poll() is None:
                api_process.terminate()
                try:
                    api_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    api_process.kill()
                    api_process.wait(timeout=5)

    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
