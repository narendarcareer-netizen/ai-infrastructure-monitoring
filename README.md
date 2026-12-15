# AI Infrastructure Monitoring — Prometheus / Grafana / Alerting

The observability layer for the AI Infrastructure portfolio: a
monitoring service that health-checks the inference services
(Project 1 sentiment API, Project 3 vLLM gateway), publishes GPU
telemetry, and ships with a complete Prometheus + Alertmanager +
Grafana stack — scrape config, alert rules, and a provisioned
dashboard — for latency, GPU saturation, and health.

Project 4 of a 5-project AI Infrastructure portfolio. Projects 1–3
built and deployed the workloads; this project watches them.

```
  ┌────────────────────┐  /health checks   ┌──────────────────────┐
  │ monitoring service │ ─────────────────► │ ai-inference (P1)    │
  │ FastAPI :8000      │ ─────────────────► │ llm-gateway  (P3)    │
  │ /metrics /api/*    │                    └──────────────────────┘
  │ GPU: nvidia-smi    │
  │   or mock (labelled)│
  └─────────┬──────────┘
            │ scrape 15s
  ┌─────────▼──────────┐   alerts    ┌──────────────────────┐
  │ Prometheus :9090   │ ──────────► │ Alertmanager :9093   │
  └─────────┬──────────┘             └──────────────────────┘
            │ query
  ┌─────────▼──────────┐
  │ Grafana :3000      │  provisioned dashboard:
  └────────────────────┘  inference & GPU health
```

## What it does

| Endpoint | Purpose |
|---|---|
| `GET /` | Service info, configured targets, GPU source |
| `GET /version` | Service name + version |
| `GET /health` | Liveness probe — process is up |
| `GET /ready` | Readiness probe — checker + GPU provider initialized |
| `GET /api/targets` | JSON health status per target (up, latency, error rate) |
| `GET /api/gpu` | JSON GPU readings, labelled `source: mock` or `nvidia-smi` |
| `GET /api/summary` | Rollup: targets up/down, worst latency, GPU peaks |
| `GET /metrics` | Prometheus exposition (see catalog below) |

A background loop (every `SCRAPE_INTERVAL_SECONDS`, default 15s)
health-checks each target's `/health` and refreshes GPU gauges.
Health checks use `trust_env=False` — internal targets are never
routed through an environment proxy.

## Metrics catalog

| Metric | Labels | Meaning |
|---|---|---|
| `http_requests_total` | method, endpoint, status | Requests to this service (RED: rate) |
| `http_request_duration_seconds` | endpoint | Request duration histogram (RED: duration) |
| `inference_target_up` | target | 1 if the last health check succeeded |
| `inference_target_latency_seconds` | target | Last health-check latency |
| `inference_target_check_duration_seconds` | target | Health-check duration histogram (p95 over time) |
| `inference_target_consecutive_failures` | target | Current run of failed checks (0 after any success) |
| `inference_target_error_rate` | target | Fraction of health checks that failed (0..1) |
| `inference_target_checks_total` | target, result | Health checks by outcome (ok/error) |
| `gpu_utilization_percent` | gpu, source | GPU utilization % |
| `gpu_memory_used_bytes` / `gpu_memory_total_bytes` | gpu, source | GPU memory |
| `gpu_memory_used_fraction` | gpu, source | GPU memory used / total (0..1) |
| `gpu_temperature_celsius` | gpu, source | GPU temperature |
| `monitoring_scrape_errors_total` | target | Failed check rounds |
| `monitoring_gpu_read_errors_total` | — | Failed GPU telemetry reads |

**GPU source honesty:** `GPU_SOURCE=auto` uses `nvidia-smi` when the
binary exists and falls back to a synthetic mock otherwise.
`GPU_SOURCE=nvidia-smi` fails fast without the binary — production
must never silently report mock data. Every GPU series carries a
`source` label so mock numbers are never mistaken for real telemetry.

## Alerts (prometheus/alerts.yml)

| Alert | Condition | Severity |
|---|---|---|
| `InferenceTargetDown` | `inference_target_up == 0` for 1m | critical |
| `InferenceTargetFailureStreak` | 3+ consecutive failed checks | warning |
| `PrometheusTargetDown` | `up == 0` for 1m | critical |
| `HighTargetCheckErrorRate` | >20% failed checks over 5m | warning |
| `HighInferenceLatency` | p95 `predict_latency_seconds` > 500ms | warning |
| `HighLLMTimeToFirstToken` | p95 `llm_ttft_seconds` > 2s | warning |
| `SlowTargetHealthChecks` | health-check latency > 1s | warning |
| `HighGPUUtilization` | GPU util > 90% for 10m | warning |
| `GPUMemoryNearFull` | GPU memory > 92% | critical |
| `HighGPUTemperature` | GPU temp > 85°C | warning |
| `MonitoringScrapeErrors` / `GPUReadErrors` | monitoring itself failing | warning |

Alertmanager routes by severity (critical repeats hourly). The
receiver webhook in `alertmanager/alertmanager.yml` is a placeholder —
point it at Slack/PagerDuty before relying on it.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `TARGETS` | _(empty)_ | `name=url` pairs, comma-separated: `sentiment=http://ai-inference:8000,llm=http://llm-gateway:8000` |
| `SCRAPE_INTERVAL_SECONDS` | `15` | Seconds between check rounds |
| `CHECK_TIMEOUT_SECONDS` | `3` | Per-target health-check timeout |
| `GPU_SOURCE` | `auto` | `auto` \| `mock` \| `nvidia-smi` |
| `MOCK_GPU_COUNT` | `2` | GPUs simulated by the mock provider |
| `MONITORING_DISABLE_LOOP` | `0` | Disable the background loop (tests) |

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
TARGETS="sentiment=http://127.0.0.1:8001" GPU_SOURCE=mock \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl -s localhost:8000/api/summary
curl -s localhost:8000/api/gpu
curl -s localhost:8000/metrics | grep gpu_utilization_percent
./scripts/smoke_test.sh
```

## Run the full stack (Docker Compose)

```bash
docker compose up --build
# Grafana:      http://localhost:3000  (admin/admin — local demo credential)
# Prometheus:   http://localhost:9090
# Alertmanager: http://localhost:9093
# Monitoring:   http://localhost:8000
```

Grafana auto-provisions the Prometheus datasource and the
**AI Infrastructure — Inference & GPU Health** dashboard (target
health, p95 predict/TTFT latency, token throughput, GPU
utilization/memory/temperature, scrape errors). On a GPU host,
uncomment the `runtime: nvidia` block in `docker-compose.yml` for
real `nvidia-smi` telemetry.

## Deploy to Kubernetes

```bash
docker build -t ai-infrastructure-monitoring:latest .
kind load docker-image ai-infrastructure-monitoring:latest --name ai-infra
kubectl apply -f k8s/
kubectl port-forward svc/ai-monitoring 8000:80
curl -s localhost:8000/api/summary
```

`k8s/` includes a ServiceMonitor and PrometheusRule for
Prometheus-Operator clusters (e.g. kube-prometheus-stack); without
the operator, scrape `/metrics` with a plain Prometheus using
`prometheus/prometheus.yml` as the reference.

## Tests

```bash
pytest -q                       # 67 passed
python scripts/check_configs.py # standalone config validation (CI)
```

Tests cover: GPU CSV parsing + mock determinism, target-check
success/HTTP-error/connection-error/invalid-URL branches, config
parsing strictness, API shape, Prometheus exposition, and validation
of every shipped YAML/JSON config (alerts carry severity+summary,
dashboard panels only reference metrics that exist).

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `inference_target_up == 0` but service is up | `TARGETS` URL wrong (missing port / wrong service name) — check `/api/targets` `last_error` |
| GPU panels show `source="mock"` on a GPU host | `nvidia-smi` not visible in the container — enable the NVIDIA runtime / device plugin |
| `GPU_SOURCE=nvidia-smi` crashes at startup | By design: the binary is missing and mock fallback is refused |
| Dashboard panels empty | Prometheus hasn't scraped yet (15s interval), or the inference services aren't running — panels for P1/P3 metrics need those services up |
| Alerts never fire | Alertmanager webhook is a placeholder; check Prometheus → Alerts for rule evaluation first |

## Verified on this build

- `pytest`: **67/67 pass** (API incl. `/version`, GPU parsing/mock incl. the memory-fraction gauge, target checker incl. the invalid-URL regression, error-rate gauge, concurrent check rounds, consecutive-failure streak incl. reset-on-success, check-duration histogram observing successes and failures, `Settings.from_env` parsing + numeric validation, config-file validation incl. alert expressions referencing only known metrics, HTTP metrics labelled by route template with unmatched paths collapsing to one series, last-check timestamp gauge incl. the failed-check stamp, and `/api/summary` staleness fields `targets_never_checked` / `oldest_check_age_seconds` plus `max_consecutive_failures`).
- Live smoke test: monitoring service ran against a real Project 1
  instance — `up=true`, 3/3 checks ok at ~5ms latency; `/api/gpu`,
  `/api/summary`, `/metrics` all verified via `scripts/smoke_test.sh`.
  The live run caught a real bug (httpx proxy-env parsing breaking
  check rounds), fixed with `trust_env=False` + an `InvalidURL`
  regression test.
- All YAML/JSON configs validated (`scripts/check_configs.py`).
- **Not run here:** `docker build` / `docker compose up` /
  `kubectl apply` / real `nvidia-smi` (no Docker, cluster, or GPU in
  this environment) — run them on your own machine with the commands
  above. Grafana/Prometheus were validated as config files, not
  booted.

## What's next (Project 5)

`production-ai-platform` — combine everything: CI/CD, autoscaling,
and the monitoring from this project wired into one end-to-end
platform.
