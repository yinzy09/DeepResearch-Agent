import json

from scripts.verify_v2_container import parse_compose_ps


def test_parse_compose_ps_indexes_json_lines_by_service() -> None:
    payload = "\n".join(
        [
            json.dumps({"Service": "api", "State": "running", "Health": "healthy"}),
            json.dumps({"Service": "migrate", "State": "exited", "ExitCode": 0}),
        ]
    )

    services = parse_compose_ps(payload)

    assert set(services) == {"api", "migrate"}
    assert services["api"]["Health"] == "healthy"
    assert services["migrate"]["ExitCode"] == 0


def test_parse_compose_ps_ignores_blank_lines() -> None:
    assert parse_compose_ps('\n{"Service":"worker"}\n\n') == {"worker": {"Service": "worker"}}
