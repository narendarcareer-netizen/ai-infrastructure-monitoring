import asyncio
import time

import httpx
import pytest
from prometheus_client import REGISTRY

from app.config import Settings, Target, parse_targets
from app.targets import TargetChecker


def make_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_parse_targets_empty():
    assert parse_targets("") == []
    assert parse_targets("  ") == []


def test_parse_targets_pairs():
    targets = parse_targets("sentiment=http://ai-inference:8000/, llm=https://llm:8000")
    assert targets == [
        Target(name="sentiment", url="http://ai-inference:8000"),
        Target(name="llm", url="https://llm:8000"),
    ]
    assert targets[0].health_url == "http://ai-inference:8000/health"


def test_parse_targets_accepts_dotted_name_and_path_prefix():
    targets = parse_targets("llm.gateway=http://llm:8000/api")
    assert targets[0].name == "llm.gateway"
    assert targets[0].health_url == "http://llm:8000/api/health"


@pytest.mark.parametrize(
    "raw",
    [
        "no-equals-sign",
        "=http://x:8000",
        "name=",
        "name=ftp://x:8000",
        "a=http://x:8000,a=http://y:8000",  # duplicate names
        # Names become Prometheus label values; spaces and quotes
        # break PromQL matchers and dashboard variables.
        "bad name=http://x:8000",
        'we"ird=http://x:8000',
        # These pass a startswith check, then fail every health
        # check forever instead of failing startup once.
        "name=http://:8000",  # no host
        "name=http://x:99999",  # port out of range
        "name=http://exa mple.com",  # whitespace in host
    ],
)
def test_parse_targets_rejects_bad_input(raw):
    with pytest.raises(ValueError):
        parse_targets(raw)


def test_check_all_runs_targets_concurrently():
    # Two 0.3s-slow targets must finish in ~one 0.3s window, not two:
    # check_all gathers instead of awaiting each target in turn.
    async def slow(req):
        await asyncio.sleep(0.3)
        return httpx.Response(200, json={"status": "ok"})

    checker = TargetChecker(
        [Target("a", "http://a:8000"), Target("b", "http://b:8000")]
    )
    client = make_client(slow)
    started = time.perf_counter()
    statuses = asyncio.run(checker.check_all(client))
    elapsed = time.perf_counter() - started
    assert [s.up for s in statuses] == [True, True]
    assert elapsed < 0.55, f"checks look sequential: {elapsed:.2f}s for two 0.3s targets"


def test_check_one_success():
    checker = TargetChecker([Target("svc", "http://svc:8000")])
    client = make_client(lambda req: httpx.Response(200, json={"status": "ok"}))
    status = asyncio.run(checker.check_one(checker.targets[0], client))
    assert status.up is True
    assert status.last_status_code == 200
    assert status.last_latency_seconds is not None
    assert status.checks_ok == 1
    assert status.error_rate == 0.0


def test_check_one_http_error():
    checker = TargetChecker([Target("svc", "http://svc:8000")])
    client = make_client(lambda req: httpx.Response(503))
    status = asyncio.run(checker.check_one(checker.targets[0], client))
    assert status.up is False
    assert status.last_status_code == 503
    assert status.checks_failed == 1
    assert status.error_rate == 1.0


def test_check_one_connection_error():
    def boom(req):
        raise httpx.ConnectError("refused", request=req)

    checker = TargetChecker([Target("svc", "http://svc:8000")])
    client = make_client(boom)
    status = asyncio.run(checker.check_one(checker.targets[0], client))
    assert status.up is False
    assert status.last_status_code is None
    assert "ConnectError" in (status.last_error or "")


def test_check_one_invalid_url_records_failure_not_crash():
    # Regression: httpx.InvalidURL is not an HTTPError subclass; it must
    # be recorded as a failed check, not crash the round.
    def boom(req):
        raise httpx.InvalidURL("Invalid port: ':1]'")

    checker = TargetChecker([Target("svc", "http://svc:8000")])
    client = make_client(boom)
    status = asyncio.run(checker.check_one(checker.targets[0], client))
    assert status.up is False
    assert status.checks_failed == 1
    assert "InvalidURL" in (status.last_error or "")


def test_summary_rollup():
    checker = TargetChecker(
        [Target("a", "http://a:8000"), Target("b", "http://b:8000")]
    )

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200 if req.url.host == "a" else 500)

    client = make_client(handler)
    asyncio.run(checker.check_all(client))
    summary = checker.summary()
    assert summary["targets_total"] == 2
    assert summary["targets_up"] == 1
    assert summary["targets_down"] == 1
    assert summary["all_up"] is False
    assert summary["max_target_latency_seconds"] is not None


def test_summary_reports_never_checked_targets():
    # Before any check: never-checked count is all, age is None.
    checker = TargetChecker(
        [Target("a", "http://a:8000"), Target("b", "http://b:8000")]
    )
    summary = checker.summary()
    assert summary["targets_never_checked"] == 2
    assert summary["oldest_check_age_seconds"] is None


def test_summary_reports_oldest_check_age_after_round():
    checker = TargetChecker(
        [Target("a", "http://a:8000"), Target("b", "http://b:8000")]
    )
    client = make_client(lambda req: httpx.Response(200, json={"status": "ok"}))
    asyncio.run(checker.check_all(client))
    summary = checker.summary()
    assert summary["targets_never_checked"] == 0
    assert summary["oldest_check_age_seconds"] is not None
    assert 0 <= summary["oldest_check_age_seconds"] < 5


def test_error_rate_gauge_tracks_check_outcomes():
    # One success + one failure -> error_rate 0.5, published to Prometheus.
    checker = TargetChecker([Target("svc", "http://svc:8000")])
    responses = iter([httpx.Response(200), httpx.Response(503)])
    client = make_client(lambda req: next(responses))
    asyncio.run(checker.check_one(checker.targets[0], client))
    asyncio.run(checker.check_one(checker.targets[0], client))
    value = REGISTRY.get_sample_value(
        "inference_target_error_rate", {"target": "svc"}
    )
    assert value == 0.5


def test_last_check_timestamp_gauge_tracks_checks():
    # Gauge is 0 before any check, then holds the check timestamp.
    checker = TargetChecker([Target("svc", "http://svc:8000")])
    assert (
        REGISTRY.get_sample_value(
            "inference_target_last_check_timestamp_seconds", {"target": "svc"}
        )
        == 0
    )
    client = make_client(lambda req: httpx.Response(200, json={"status": "ok"}))
    before = time.time()
    asyncio.run(checker.check_one(checker.targets[0], client))
    after = time.time()
    value = REGISTRY.get_sample_value(
        "inference_target_last_check_timestamp_seconds", {"target": "svc"}
    )
    assert value is not None and before <= value <= after


def test_consecutive_failures_streak_increments_and_resets():
    # Streak climbs on any failure kind and resets on first success.
    checker = TargetChecker([Target("streaksvc", "http://streaksvc:8000")])
    outcomes = iter(["http500", "conn", "http500", "ok", "conn"])

    def handler(req):
        kind = next(outcomes)
        if kind == "conn":
            raise httpx.ConnectError("refused", request=req)
        return httpx.Response(200 if kind == "ok" else 500)

    client = make_client(handler)
    streaks = []
    for _ in range(5):
        status = asyncio.run(checker.check_one(checker.targets[0], client))
        streaks.append(status.consecutive_failures)
    assert streaks == [1, 2, 3, 0, 1]
    assert status.as_dict()["consecutive_failures"] == 1
    gauge = REGISTRY.get_sample_value(
        "inference_target_consecutive_failures", {"target": "streaksvc"}
    )
    assert gauge == 1


def test_summary_reports_max_consecutive_failures():
    checker = TargetChecker(
        [Target("a", "http://a:8000"), Target("b", "http://b:8000")]
    )
    assert checker.summary()["max_consecutive_failures"] == 0

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200 if req.url.host == "a" else 500)

    client = make_client(handler)
    asyncio.run(checker.check_all(client))
    asyncio.run(checker.check_all(client))
    # b failed both rounds, a never did: the summary surfaces b's streak.
    assert checker.summary()["max_consecutive_failures"] == 2


def test_check_duration_histogram_observes_every_check():
    # Failures are timed too, not just successes.
    checker = TargetChecker([Target("dursvc", "http://dursvc:8000")])
    responses = iter([httpx.Response(200), httpx.Response(503)])
    client = make_client(lambda req: next(responses))
    asyncio.run(checker.check_one(checker.targets[0], client))
    asyncio.run(checker.check_one(checker.targets[0], client))
    count = REGISTRY.get_sample_value(
        "inference_target_check_duration_seconds_count", {"target": "dursvc"}
    )
    assert count == 2


def test_last_check_timestamp_gauge_updates_on_failed_check():
    # A failed check still stamps the gauge.
    def boom(req):
        raise httpx.ConnectError("refused", request=req)

    checker = TargetChecker([Target("svc", "http://svc:8000")])
    client = make_client(boom)
    before = time.time()
    asyncio.run(checker.check_one(checker.targets[0], client))
    value = REGISTRY.get_sample_value(
        "inference_target_last_check_timestamp_seconds", {"target": "svc"}
    )
    assert value is not None and value >= before


_ENV_VARS = (
    "TARGETS", "SCRAPE_INTERVAL_SECONDS", "CHECK_TIMEOUT_SECONDS",
    "GPU_SOURCE", "MOCK_GPU_COUNT", "MONITORING_DISABLE_LOOP",
)


def test_from_env_defaults(monkeypatch):
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env()
    assert s.targets == []
    assert s.scrape_interval_seconds == 15.0
    assert s.check_timeout_seconds == 3.0
    assert s.gpu_source == "auto"
    assert s.mock_gpu_count == 2
    assert s.disable_loop is False


def test_from_env_rejects_bad_gpu_source(monkeypatch):
    monkeypatch.setenv("GPU_SOURCE", "banana")
    with pytest.raises(ValueError, match="GPU_SOURCE"):
        Settings.from_env()


def test_from_env_parses_overrides(monkeypatch):
    monkeypatch.setenv("TARGETS", "llm=http://llm:8000")
    monkeypatch.setenv("SCRAPE_INTERVAL_SECONDS", "5")
    monkeypatch.setenv("CHECK_TIMEOUT_SECONDS", "1.5")
    monkeypatch.setenv("GPU_SOURCE", "Mock")  # case-insensitive
    monkeypatch.setenv("MOCK_GPU_COUNT", "4")
    monkeypatch.setenv("MONITORING_DISABLE_LOOP", "true")
    s = Settings.from_env()
    assert [t.name for t in s.targets] == ["llm"]
    assert s.scrape_interval_seconds == 5.0
    assert s.check_timeout_seconds == 1.5
    assert s.gpu_source == "mock"
    assert s.mock_gpu_count == 4
    assert s.disable_loop is True


@pytest.mark.parametrize(
    "raw,expected",
    [("1", True), ("yes", True), ("0", False), ("false", False), ("", False)],
)
def test_from_env_disable_loop_values(monkeypatch, raw, expected):
    monkeypatch.setenv("MONITORING_DISABLE_LOOP", raw)
    assert Settings.from_env().disable_loop is expected


@pytest.mark.parametrize(
    "var,raw",
    [
        ("SCRAPE_INTERVAL_SECONDS", "0"),
        ("SCRAPE_INTERVAL_SECONDS", "-5"),
        ("SCRAPE_INTERVAL_SECONDS", "soon"),
        ("CHECK_TIMEOUT_SECONDS", "0"),
        ("CHECK_TIMEOUT_SECONDS", "-1"),
        ("CHECK_TIMEOUT_SECONDS", "never"),
        ("MOCK_GPU_COUNT", "0"),
        ("MOCK_GPU_COUNT", "-2"),
        ("MOCK_GPU_COUNT", "two"),
    ],
)
def test_from_env_rejects_bad_numbers(monkeypatch, var, raw):
    # Bad intervals fail fast, naming the variable.
    monkeypatch.setenv(var, raw)
    with pytest.raises(ValueError, match=var):
        Settings.from_env()
