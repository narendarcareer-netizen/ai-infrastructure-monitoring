import os

# Tests drive target checks manually; keep the background loop off and
# GPU telemetry on the deterministic mock regardless of the host.
os.environ.setdefault("MONITORING_DISABLE_LOOP", "1")
os.environ.setdefault("GPU_SOURCE", "mock")
os.environ.setdefault("TARGETS", "sentiment=http://ai-inference:8000")

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_root_reports_service(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "ai-infrastructure-monitoring"
    assert body["gpu_source"] == "mock"
    assert body["targets"] == ["sentiment"]


def test_version(client):
    r = client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "ai-infrastructure-monitoring"
    assert body["version"] == app.version


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"
    assert r.json()["targets_configured"] == 1


def test_api_targets_lists_configured_target(client):
    r = client.get("/api/targets")
    assert r.status_code == 200
    targets = r.json()["targets"]
    assert [t["name"] for t in targets] == ["sentiment"]
    assert targets[0]["url"] == "http://ai-inference:8000"


def test_api_gpu_returns_labelled_mock_readings(client):
    r = client.get("/api/gpu")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "mock"
    assert len(body["gpus"]) == 2
    gpu = body["gpus"][0]
    assert gpu["source"] == "mock"
    assert 0 <= gpu["utilization_percent"] <= 100
    assert gpu["memory_total_mib"] > 0


def test_api_summary_rollup(client):
    r = client.get("/api/summary")
    assert r.status_code == 200
    body = r.json()
    assert body["targets_total"] == 1
    assert body["gpu"]["count"] == 2
    assert body["gpu"]["source"] == "mock"
    assert body["gpu"]["max_utilization_percent"] is not None
    assert body["uptime_seconds"] >= 0


def test_metrics_exposes_prometheus_series(client):
    client.get("/api/gpu")  # ensure GPU gauges are populated
    r = client.get("/metrics")
    assert r.status_code == 200
    for series in (
        "http_requests_total",
        "http_request_duration_seconds",
        "inference_target_up",
        "gpu_utilization_percent",
        "gpu_memory_used_bytes",
        "gpu_temperature_celsius",
    ):
        assert series in r.text, series
    # Mock GPU data must be labelled as mock in the exposition too.
    assert 'source="mock"' in r.text


def test_request_id_header_present(client):
    r = client.get("/health")
    assert r.headers.get("X-Request-ID")


def test_metrics_label_by_route_template_not_raw_path(client):
    # Hitting the same template twice must land in ONE series; the raw
    # path would mint a new series per invented URL (cardinality blowup).
    probe = "/this-path-does-not-exist-12345"
    assert client.get(probe).status_code == 404
    assert client.get(probe).status_code == 404
    r = client.get("/metrics")
    assert r.status_code == 200
    # The 404s collapse into a single "unmatched" series — never the
    # raw invented path, and exactly one series for both requests.
    assert 'endpoint="unmatched"' in r.text
    assert "this-path-does-not-exist" not in r.text
    assert 'http_requests_total{endpoint="unmatched",method="GET",status="404"} 2.0' in r.text


def test_duration_histogram_uses_route_template(client):
    # /version is a real route: its duration series is labelled by the
    # template, and the histogram count grows with requests.
    client.get("/version")
    r = client.get("/metrics")
    assert 'http_request_duration_seconds_count{endpoint="/version"}' in r.text
    assert 'http_request_duration_seconds_count{endpoint="unmatched"}' in r.text
