import os

# Tests drive target checks manually; keep the background loop off and
# GPU telemetry on the deterministic mock regardless of the host.
os.environ.setdefault("MONITORING_DISABLE_LOOP", "1")
os.environ.setdefault("GPU_SOURCE", "mock")
os.environ.setdefault("TARGETS", "sentiment=http://ai-inference:8000")

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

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


def _failing_gpu_read(monkeypatch):
    from app import main

    def boom():
        raise RuntimeError("nvidia-smi exploded")

    monkeypatch.setattr(main.gpu_provider, "read", boom)


def test_api_gpu_returns_503_and_counts_read_failure(client, monkeypatch):
    # A dead GPU read is a 503 with the reason, and it increments
    # the same counter the scrape loop uses — otherwise the
    # "monitoring itself is failing" alert can't see API failures.
    _failing_gpu_read(monkeypatch)
    before = REGISTRY.get_sample_value("monitoring_gpu_read_errors_total") or 0.0
    r = client.get("/api/gpu")
    assert r.status_code == 503
    body = r.json()
    assert body["gpus"] == []
    assert "RuntimeError" in body["error"]
    after = REGISTRY.get_sample_value("monitoring_gpu_read_errors_total")
    assert after == before + 1


def test_api_summary_keeps_target_rollup_when_gpu_read_fails(client, monkeypatch):
    # The target rollup is still good data when GPU telemetry is
    # down; summary should degrade, not 500.
    _failing_gpu_read(monkeypatch)
    r = client.get("/api/summary")
    assert r.status_code == 200
    body = r.json()
    assert body["targets_total"] == 1
    assert body["gpu"]["count"] == 0
    assert "RuntimeError" in body["gpu"]["error"]
    assert body["gpu"]["max_utilization_percent"] is None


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


def test_request_id_echoed_when_well_formed(client):
    r = client.get("/health", headers={"X-Request-ID": "req_2026.12-19"})
    assert r.headers["X-Request-ID"] == "req_2026.12-19"


def test_junk_request_id_is_replaced_not_echoed(client):
    # The id lands in log lines and the response header; echoing
    # arbitrary client text there is asking for log pollution.
    junk = "bad id with spaces " + "x" * 200
    r = client.get("/health", headers={"X-Request-ID": junk})
    assert r.headers["X-Request-ID"] != junk
    assert len(r.headers["X-Request-ID"]) == 32  # fresh uuid hex


def test_unhandled_handler_error_is_counted_as_500(monkeypatch):
    # A crashing handler must show up in http_requests_total as a
    # 500. Before the middleware recorded it, the 500 existed only
    # in the response — the metrics showed nothing wrong.
    from app import main

    def boom():
        raise RuntimeError("summary exploded")

    monkeypatch.setattr(main.checker, "summary", boom)
    with TestClient(main.app, raise_server_exceptions=False) as c:

        def count(series_prefix: str) -> float:
            for line in c.get("/metrics").text.splitlines():
                if line.startswith(series_prefix):
                    return float(line.rsplit(" ", 1)[1])
            return 0.0

        counter = 'http_requests_total{endpoint="/api/summary",method="GET",status="500"}'
        histogram = 'http_request_duration_seconds_count{endpoint="/api/summary"}'
        before_counter = count(counter)
        before_histogram = count(histogram)
        r = c.get("/api/summary")
        assert r.status_code == 500
        assert count(counter) == before_counter + 1
        assert count(histogram) == before_histogram + 1


def test_metrics_label_by_route_template_not_raw_path(client):
    # Same route template twice must land in one series.
    probe = "/this-path-does-not-exist-12345"
    assert client.get(probe).status_code == 404
    assert client.get(probe).status_code == 404
    r = client.get("/metrics")
    assert r.status_code == 200
    # Both 404s share the single "unmatched" series.
    assert 'endpoint="unmatched"' in r.text
    assert "this-path-does-not-exist" not in r.text
    assert 'http_requests_total{endpoint="unmatched",method="GET",status="404"} 2.0' in r.text


def test_duration_histogram_uses_route_template(client):
    # A real route labels its series by template.
    client.get("/version")
    r = client.get("/metrics")
    assert 'http_request_duration_seconds_count{endpoint="/version"}' in r.text
    assert 'http_request_duration_seconds_count{endpoint="unmatched"}' in r.text
