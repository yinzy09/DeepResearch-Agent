"""Verify the running Compose topology and its PostgreSQL-backed worker flow."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import requests
import urllib3


ROOT = Path(__file__).resolve().parents[1]
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
RUNNING_SERVICES = {"api", "worker", "postgres", "nginx"}
HARDENED_SERVICES = {"api", "worker", "migrate"}


def _default_docker_binary() -> str:
    configured = os.getenv("DOCKER_CLI_PATH", "").strip()
    if configured and Path(configured).is_file():
        return configured
    windows_docker = Path("E:/Docker/Desktop/resources/bin/docker.exe")
    return shutil.which("docker") or (str(windows_docker) if windows_docker.is_file() else "docker")


def parse_compose_ps(payload: str) -> dict[str, dict[str, Any]]:
    services: dict[str, dict[str, Any]] = {}
    for line in payload.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        services[str(item["Service"])] = item
    return services


def _docker_command(
    docker_bin: str,
    *arguments: str,
    timeout: float = 60,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        [docker_bin, *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip().splitlines()[-1:]
        raise RuntimeError(f"docker command failed ({completed.returncode}): {' '.join(detail)}")
    return completed


def _request(session: requests.Session, method: str, url: str, **kwargs: Any) -> requests.Response:
    response = session.request(method, url, timeout=60, **kwargs)
    response.raise_for_status()
    return response


def _read_sse(session: requests.Session, url: str) -> dict[str, int | bool]:
    event_count = 0
    stream_ended = False
    with session.get(url, stream=True, timeout=(5, 45)) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines(decode_unicode=True):
            line = str(raw_line or "")
            if line.startswith("event: research_event"):
                event_count += 1
            if line.startswith("event: research_stream_end"):
                stream_ended = True
                break
    return {"events": event_count, "stream_ended": stream_ended}


def _container_security(docker_bin: str, container_id: str) -> dict[str, Any]:
    inspected = _docker_command(docker_bin, "inspect", container_id)
    item = json.loads(inspected.stdout)[0]
    host = item["HostConfig"]
    user = str(item["Config"].get("User") or "")
    cap_drop = [str(value).upper() for value in host.get("CapDrop") or []]
    security_options = [str(value) for value in host.get("SecurityOpt") or []]
    checks = {
        "non_root_user": user in {"deepresearch", "10001", "10001:10001"},
        "read_only_rootfs": bool(host.get("ReadonlyRootfs")),
        "all_capabilities_dropped": "ALL" in cap_drop,
        "no_new_privileges": "no-new-privileges:true" in security_options,
    }
    return {"passed": all(checks.values()), "user": user, "checks": checks}


def _assert_topology(docker_bin: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    compose_ps = _docker_command(docker_bin, "compose", "ps", "-a", "--format", "json")
    services = parse_compose_ps(compose_ps.stdout)
    missing = sorted((RUNNING_SERVICES | {"migrate"}) - services.keys())
    if missing:
        raise RuntimeError(f"compose services missing: {', '.join(missing)}")

    status: dict[str, Any] = {}
    for service in sorted(RUNNING_SERVICES):
        item = services[service]
        healthy = item.get("State") == "running" and item.get("Health") == "healthy"
        status[service] = {"state": item.get("State"), "health": item.get("Health"), "passed": healthy}
        if not healthy:
            raise RuntimeError(f"compose service is not healthy: {service}")

    migrate = services["migrate"]
    migrate_ok = migrate.get("State") == "exited" and int(migrate.get("ExitCode", -1)) == 0
    status["migrate"] = {
        "state": migrate.get("State"),
        "exit_code": migrate.get("ExitCode"),
        "passed": migrate_ok,
    }
    if not migrate_ok:
        raise RuntimeError("migration container did not exit successfully")
    return status, services


def _authenticate(session: requests.Session, base_url: str, ready: dict[str, Any], args: argparse.Namespace) -> str:
    username = args.username or os.getenv("CONTAINER_AUDIT_USERNAME", "").strip()
    password = args.password or os.getenv("CONTAINER_AUDIT_PASSWORD", "").strip()
    if username and password:
        auth = _request(
            session,
            "POST",
            f"{base_url}/auth/login",
            json={"username": username, "password": password},
        ).json()
        return str(auth["session_token"])
    if not ready.get("registration_open"):
        raise RuntimeError("registration is closed; provide container audit credentials")

    auth = _request(
        session,
        "POST",
        f"{base_url}/auth/register",
        json={
            "username": f"container-audit-{secrets.token_hex(6)}",
            "password": f"C-{secrets.token_urlsafe(28)}",
        },
    ).json()
    return str(auth["session_token"])


def _run_research_contract(
    session: requests.Session,
    base_url: str,
    query: str,
    timeout: float,
) -> dict[str, Any]:
    project = _request(
        session,
        "POST",
        f"{base_url}/v2/projects",
        json={
            "title": "Container production verification",
            "research_question": query,
            "scope": {
                "source_names": ["openalex", "crossref", "arxiv"],
                "max_papers": 3,
                "citation_expansion_depth": 0,
                "budget": {
                    "max_wall_seconds": max(60, min(int(timeout), 600)),
                    "max_papers": 3,
                    "max_documents": 0,
                    "max_query_variants": 2,
                    "max_llm_calls": 0,
                    "max_citation_candidates": 0,
                },
            },
        },
    ).json()
    project_id = str(project["project_id"])
    run = _request(
        session,
        "POST",
        f"{base_url}/v2/projects/{project_id}/research-runs",
        json={"approve_plan": True},
    ).json()
    if run.get("execution") != "durable_worker":
        raise RuntimeError("API did not enqueue the run for the durable worker")

    run_id = str(run["run_id"])
    deadline = time.monotonic() + timeout
    completed: dict[str, Any] = run
    while time.monotonic() < deadline:
        completed = _request(session, "GET", f"{base_url}/v2/research-runs/{run_id}").json()
        if completed.get("status") in TERMINAL_STATUSES:
            break
        time.sleep(1)
    if completed.get("status") != "completed":
        raise RuntimeError(f"container research run ended as {completed.get('status')}")

    steps = _request(session, "GET", f"{base_url}/v2/research-runs/{run_id}/steps").json()
    papers = _request(session, "GET", f"{base_url}/v2/projects/{project_id}/papers").json()
    evidence = _request(session, "GET", f"{base_url}/v2/projects/{project_id}/evidence").json()
    claims = _request(session, "GET", f"{base_url}/v2/projects/{project_id}/claims").json()
    reports = _request(session, "GET", f"{base_url}/v2/projects/{project_id}/reports").json()
    events = _request(session, "GET", f"{base_url}/v2/research-runs/{run_id}/events").json()
    if not papers or not evidence or not claims or not reports:
        raise RuntimeError("completed container run is missing research artifacts")
    if not steps or any(step.get("status") != "completed" for step in steps):
        raise RuntimeError("completed container run contains an incomplete durable step")

    report_id = str(reports[0]["report_id"])
    export_checks: dict[str, bool] = {}
    for export_format, prefix in {
        "markdown": b"#",
        "json": b"{",
        "docx": b"PK",
        "pdf": b"%PDF",
    }.items():
        payload = _request(
            session,
            "GET",
            f"{base_url}/v2/projects/{project_id}/reports/{report_id}/export?format={export_format}",
        ).content
        export_checks[export_format] = payload.lstrip().startswith(prefix)
    if not all(export_checks.values()):
        raise RuntimeError("one or more container report exports failed")

    sse = _read_sse(session, f"{base_url}/v2/research-runs/{run_id}/events/stream")
    if not sse["stream_ended"] or not sse["events"]:
        raise RuntimeError("container SSE replay contract failed")
    return {
        "execution": run.get("execution"),
        "run_status": completed.get("status"),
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
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--proxy-url", default="https://127.0.0.1")
    parser.add_argument("--docker-bin", default=_default_docker_binary())
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument(
        "--query",
        default='Find the paper "Attention Is All You Need" and summarize its core architecture',
    )
    parser.add_argument("--username")
    parser.add_argument("--password")
    parser.add_argument("--output", default=str(ROOT / "tmp/v2-container-audit-latest.json"))
    args = parser.parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report: dict[str, Any] = {"passed": False, "mode": "compose_postgresql_durable_worker"}
    try:
        topology, services = _assert_topology(args.docker_bin)
        migration_process = _docker_command(
            args.docker_bin,
            "compose",
            "exec",
            "-T",
            "api",
            "python",
            "-m",
            "deepresearch.migrations",
            "--check",
        )
        migration = json.loads(migration_process.stdout.strip().splitlines()[-1])
        if not migration.get("passed") or migration.get("backend") != "postgresql":
            raise RuntimeError("PostgreSQL migration contract failed")
        _docker_command(
            args.docker_bin,
            "compose",
            "exec",
            "-T",
            "worker",
            "python",
            "-m",
            "deepresearch.worker",
            "--check",
        )

        security = {
            service: _container_security(args.docker_bin, str(services[service]["ID"]))
            for service in sorted(HARDENED_SERVICES)
        }
        if not all(item["passed"] for item in security.values()):
            raise RuntimeError("one or more application containers are not hardened")
        write_probe = _docker_command(
            args.docker_bin,
            "compose",
            "exec",
            "-T",
            "api",
            "sh",
            "-c",
            "touch /rootfs-write-probe",
            check=False,
        )
        if write_probe.returncode == 0:
            raise RuntimeError("API container root filesystem is writable")

        isolation_process = _docker_command(
            args.docker_bin,
            "compose",
            "exec",
            "-T",
            "api",
            "python",
            "-c",
            (
                "import json, pathlib; "
                "from deepresearch import tools; "
                "from deepresearch.application.discovery import heuristic_query_variants; "
                "from deepresearch.query_expansion import load_query_aliases; "
                "q='robust calibration methods distributed noisy sensor networks'; "
                "v=heuristic_query_variants(q); "
                "print(json.dumps({'config_aliases_disabled': not tools._config_aliases_enabled(), "
                "'runtime_alias_rules': len(load_query_aliases()), "
                "'evaluation_data_absent': not pathlib.Path('/app/eval_dataset').exists(), "
                "'heuristic_uses_only_input_terms': all(set(x.split()) <= set(q.split()) for x in v)}))"
            ),
        )
        evaluation_isolation = json.loads(isolation_process.stdout.strip().splitlines()[-1])
        if not (
            evaluation_isolation.get("config_aliases_disabled")
            and evaluation_isolation.get("runtime_alias_rules") == 0
            and evaluation_isolation.get("evaluation_data_absent")
            and evaluation_isolation.get("heuristic_uses_only_input_terms")
        ):
            raise RuntimeError("container evaluation-isolation contract failed")

        session = requests.Session()
        ready = _request(session, "GET", f"{args.base_url}/readyz").json()
        if (
            ready.get("status") != "ready"
            or ready.get("storage_backend") != "postgresql"
            or ready.get("capabilities", {}).get("quality_mode") != "full"
            or ready.get("capabilities", {}).get("warnings")
        ):
            raise RuntimeError("strict production readiness contract failed")

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        proxy_ready = requests.get(f"{args.proxy_url}/readyz", timeout=30, verify=False)
        proxy_ui = requests.get(f"{args.proxy_url}/research", timeout=30, verify=False)
        proxy = {
            "ready_status": proxy_ready.status_code,
            "research_status": proxy_ui.status_code,
            "self_signed_tls": True,
        }
        if proxy_ready.status_code != 200 or proxy_ui.status_code != 200:
            raise RuntimeError("HTTPS reverse proxy contract failed")

        token = _authenticate(session, args.base_url, ready, args)
        session.headers["Authorization"] = f"Bearer {token}"
        research = _run_research_contract(session, args.base_url, args.query, args.timeout)
        metrics = session.get(f"{args.base_url}/metrics", timeout=30)
        metrics_contract = {
            "status_code": metrics.status_code,
            "exposed_or_protected": metrics.status_code == 401
            or (metrics.status_code == 200 and "deepresearch_http_requests_total" in metrics.text),
        }
        if not metrics_contract["exposed_or_protected"]:
            raise RuntimeError("metrics endpoint contract failed")

        report = {
            **report,
            "passed": True,
            "topology": topology,
            "migration": migration,
            "security": security,
            "read_only_rootfs_probe": True,
            "evaluation_isolation": evaluation_isolation,
            "readiness": {
                "status": ready.get("status"),
                "storage_backend": ready.get("storage_backend"),
                "quality_mode": ready.get("capabilities", {}).get("quality_mode"),
                "warnings": ready.get("capabilities", {}).get("warnings"),
            },
            "proxy": proxy,
            "research": research,
            "metrics": metrics_contract,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
    except Exception as exc:
        report = {
            **report,
            "passed": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }

    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
