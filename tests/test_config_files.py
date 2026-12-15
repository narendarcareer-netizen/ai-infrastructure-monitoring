"""Validate the shipped Prometheus/Grafana/K8s config files.

These files are the product as much as the Python is: a typo'd alert
rule or a dashboard panel querying a metric that does not exist fails
silently in production. CI runs these checks so the configs stay
honest.
"""
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# Metrics this service (and Projects 1/3) actually expose. Dashboard
# panels and alert expressions must only reference these names.
KNOWN_METRICS = {
    # this service
    "http_requests_total",
    "http_request_duration_seconds",
    "inference_target_up",
    "inference_target_latency_seconds",
    "inference_target_check_duration_seconds",
    "inference_target_consecutive_failures",
    "inference_target_error_rate",
    "inference_target_checks_total",
    "inference_target_last_check_timestamp_seconds",
    "gpu_utilization_percent",
    "gpu_memory_used_bytes",
    "gpu_memory_total_bytes",
    "gpu_memory_used_fraction",
    "gpu_temperature_celsius",
    "monitoring_scrape_errors_total",
    "monitoring_gpu_read_errors_total",
    # Project 1 (ai-fastapi-docker-k8s)
    "predict_latency_seconds",
    # Project 3 (gpu-llm-inference-vllm)
    "llm_requests_total",
    "llm_ttft_seconds",
    "llm_request_latency_seconds",
    "llm_tokens_total",
    "llm_in_flight_requests",
    # Prometheus built-ins
    "up",
}


def load_yaml(rel: str):
    return yaml.safe_load((ROOT / rel).read_text())


def test_prometheus_config_scrapes_all_services():
    cfg = load_yaml("prometheus/prometheus.yml")
    jobs = {j["job_name"] for j in cfg["scrape_configs"]}
    assert {"prometheus", "ai-monitoring", "ai-inference", "llm-gateway"} <= jobs
    assert cfg["rule_files"], "prometheus.yml must load alert rules"
    assert cfg["alerting"]["alertmanagers"], "prometheus.yml must point at alertmanager"


def test_alert_rules_well_formed():
    doc = load_yaml("prometheus/alerts.yml")
    alerts = [
        rule
        for group in doc["groups"]
        for rule in group["rules"]
        if "alert" in rule
    ]
    assert len(alerts) >= 6
    names = {a["alert"] for a in alerts}
    assert {
        "InferenceTargetDown",
        "InferenceTargetFailureStreak",
        "HighInferenceLatency",
        "HighGPUUtilization",
    } <= names
    for alert in alerts:
        assert alert["expr"], alert["alert"]
        assert alert.get("labels", {}).get("severity") in {"warning", "critical"}
        assert alert.get("annotations", {}).get("summary"), alert["alert"]


def test_alert_expressions_use_known_metrics():
    # Same silent-failure class as the dashboard check: an alert on a
    # mistyped metric name never fires and never errors. Every
    # underscore identifier in every alert expression (both the plain
    # Prometheus file and the Operator PrometheusRule) must be a real
    # series, a histogram suffix of one, or a PromQL function.
    promql_functions = {"histogram_quantile", "clamp_min", "clamp_max", "rate", "sum"}
    exprs = []
    doc = load_yaml("prometheus/alerts.yml")
    exprs += [
        rule["expr"]
        for group in doc["groups"]
        for rule in group["rules"]
        if "alert" in rule
    ]
    rule_doc = load_yaml("k8s/prometheusrule.yaml")
    exprs += [
        rule["expr"]
        for group in rule_doc["spec"]["groups"]
        for rule in group["rules"]
        if "alert" in rule
    ]
    assert exprs
    for expr in exprs:
        for token in re.findall(r"[a-z_][a-z0-9_]*", expr):
            if "_" not in token or token in promql_functions:
                continue
            base = token.removesuffix("_bucket").removesuffix("_sum").removesuffix("_count")
            assert base in KNOWN_METRICS, (
                f"alert references unknown metric {token!r} in {expr!r}"
            )


def test_alertmanager_config_has_receiver():
    cfg = load_yaml("alertmanager/alertmanager.yml")
    receivers = {r["name"] for r in cfg["receivers"]}
    assert cfg["route"]["receiver"] in receivers


def test_grafana_dashboard_valid_and_uses_known_metrics():
    dash = json.loads((ROOT / "grafana/dashboards/ai-infrastructure.json").read_text())
    assert dash["title"]
    panels = dash["panels"]
    assert len(panels) >= 6
    exprs = [
        target["expr"]
        for panel in panels
        for target in panel.get("targets", [])
        if "expr" in target
    ]
    assert exprs
    promql_functions = {"histogram_quantile", "clamp_min", "clamp_max"}
    for expr in exprs:
        # Every metric token in the expression must be a known series.
        for token in expr.replace("(", " ").replace(")", " ").replace("{", " ").split():
            token = token.strip(",}[]\"'=<>+*/-")
            if token in promql_functions:
                continue
            if "_" in token and token.isidentifier() and not token.endswith(("_bucket", "_sum", "_count")):
                base = token
                assert base in KNOWN_METRICS or base.replace("_bucket", "") in KNOWN_METRICS, (
                    f"dashboard references unknown metric {token!r} in {expr!r}"
                )


def test_grafana_provisioning_files():
    ds = load_yaml("grafana/provisioning/datasources/prometheus.yml")
    assert ds["datasources"][0]["type"] == "prometheus"
    prov = load_yaml("grafana/provisioning/dashboards/dashboards.yml")
    assert prov["providers"][0]["options"]["path"]


def test_k8s_manifests_parse_and_cover_the_stack():
    kinds = set()
    for path in sorted((ROOT / "k8s").glob("*.yaml")):
        for doc in yaml.safe_load_all(path.read_text()):
            if doc:
                kinds.add(doc["kind"])
    assert {"Deployment", "Service", "ServiceMonitor", "PrometheusRule", "ConfigMap"} <= kinds


def test_docker_compose_defines_full_stack():
    cfg = load_yaml("docker-compose.yml")
    services = set(cfg["services"])
    assert {"monitoring", "prometheus", "grafana", "alertmanager"} <= services
