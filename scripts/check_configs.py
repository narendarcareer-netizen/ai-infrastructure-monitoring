#!/usr/bin/env python3
"""Validate Prometheus / Alertmanager / Grafana / K8s configs.

Standalone version of tests/test_config_files.py for use in CI and
pre-commit hooks without pytest: parses every YAML/JSON file, checks
alert rules carry severity + summary, and confirms the Grafana
dashboard is valid JSON with panels. Exits non-zero on any failure.
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    errors: list[str] = []

    def check_yaml(rel: str):
        try:
            return yaml.safe_load((ROOT / rel).read_text())
        except Exception as exc:  # noqa: BLE001 - report and continue
            errors.append(f"{rel}: {exc}")
            return None

    prom = check_yaml("prometheus/prometheus.yml")
    if prom is not None:
        jobs = {j["job_name"] for j in prom.get("scrape_configs", [])}
        for expected in ("ai-monitoring", "ai-inference", "llm-gateway"):
            if expected not in jobs:
                errors.append(f"prometheus.yml: missing scrape job {expected}")

    alerts = check_yaml("prometheus/alerts.yml")
    if alerts is not None:
        for group in alerts.get("groups", []):
            for rule in group.get("rules", []):
                if "alert" not in rule:
                    continue
                if rule.get("labels", {}).get("severity") not in {"warning", "critical"}:
                    errors.append(f"alerts.yml: {rule['alert']} missing severity")
                if not rule.get("annotations", {}).get("summary"):
                    errors.append(f"alerts.yml: {rule['alert']} missing summary")

    check_yaml("alertmanager/alertmanager.yml")
    check_yaml("grafana/provisioning/datasources/prometheus.yml")
    check_yaml("grafana/provisioning/dashboards/dashboards.yml")
    check_yaml("docker-compose.yml")

    try:
        dash = json.loads(
            (ROOT / "grafana/dashboards/ai-infrastructure.json").read_text()
        )
        if not dash.get("panels"):
            errors.append("grafana dashboard: no panels")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"grafana dashboard: {exc}")

    for path in sorted((ROOT / "k8s").glob("*.yaml")):
        try:
            list(yaml.safe_load_all(path.read_text()))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"k8s/{path.name}: {exc}")

    if errors:
        print("CONFIG CHECK FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("All configs valid: prometheus, alertmanager, grafana, compose, k8s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
