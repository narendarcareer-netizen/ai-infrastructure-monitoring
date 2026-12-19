# AI Infrastructure Monitoring

I built this to watch the inference services from my other projects — a sentiment API and a vLLM gateway. Both of them expose `/health` and `/metrics`, but on their own I had no single place that said "this one is down, that one is getting slow, and the GPU is about to run out of memory." This service is that place.

It's a small FastAPI app. Every 15 seconds (configurable) it hits each target's `/health`, records whether it answered, how long it took, and how many checks in a row have failed. It also reads GPU telemetry — utilization, memory, temperature — either from `nvidia-smi` on a real GPU host or from a mock provider on a laptop. Everything goes out in Prometheus format on `/metrics`, and the repo ships the rest of the stack to go with it: a Prometheus scrape config, alert rules, an Alertmanager config, and a Grafana dashboard that's provisioned automatically.

This is project 4 of 5 in a portfolio I'm building. Projects 1–3 are the workloads; this one watches them.

## How the pieces fit

The monitoring service does the checking itself instead of leaving it to Prometheus blackbox probes, because I wanted the failure streak and the check duration as first-class metrics, not something I'd have to reconstruct from `up` samples later.

The flow is simple:

1. A background loop calls `GET {target}/health` for every configured target, concurrently, with a 3-second timeout each.
2. Results land in Prometheus gauges and counters (details below) and in an in-memory status per target that the JSON endpoints serve.
3. Prometheus scrapes `/metrics` every 15s, evaluates `prometheus/alerts.yml`, and forwards firing alerts to Alertmanager.
4. Grafana reads from Prometheus. The dashboard in `grafana/dashboards/ai-infrastructure.json` covers target health, p95 predict latency and time-to-first-token from the inference services, GPU utilization/memory/temperature, and the monitoring service's own scrape errors.

One detail that matters: health checks run with `trust_env=False`. Early on, a proxy environment variable broke check rounds against local targets — httpx tried to parse it and the whole round failed. Internal health checks should never go through a proxy anyway, so the client ignores proxy env vars entirely. There's a regression test for the related `InvalidURL` case, which in httpx is not an `HTTPError` subclass and would otherwise crash a round instead of recording one failed target.

## Endpoints

- `GET /` — service info: configured target names, GPU source, uptime
- `GET /version` — name and version
- `GET /health` / `GET /ready` — liveness and readiness probes
- `GET /api/targets` — per-target JSON: up or down, last status code, last latency, error rate, consecutive failures, last error
- `GET /api/gpu` — current GPU readings as JSON. If the GPU read itself fails (nvidia-smi exits nonzero, say), this returns 503 with the error instead of a bare 500
- `GET /api/summary` — the rollup I actually look at: targets up/down, worst latency, worst failure streak, whether any target has never been checked, oldest check age, GPU peaks. A failed GPU read doesn't take this down — the `gpu` block reports `count: 0` and an `error` string, and the target rollup is still there
- `GET /metrics` — Prometheus exposition

If a target shows as down but you think it's fine, `/api/targets` has the `last_error` — usually it's a wrong URL in `TARGETS` (missing port, or a hostname that only resolves inside the compose network).

## Metrics worth knowing

The full list is in `app/metrics.py`; these are the ones the alerts and dashboard lean on:

- `inference_target_up{target}` — 1 if the last check got a 200.
- `inference_target_consecutive_failures{target}` — current run of failed checks, reset to 0 on any success. This is the metric I care about most. The lifetime error rate (`inference_target_error_rate`) moves slowly, so a target that died a minute ago still reads "mostly fine." The streak reacts on the first bad round, which is why `InferenceTargetFailureStreak` fires at 3 — about 45 seconds at the default interval.
- `inference_target_check_duration_seconds{target}` — histogram of health-check duration, including failed checks. A histogram that only timed successes would hide the slow-failure case, which is exactly the case where `/health` itself starts timing out.
- `inference_target_last_check_timestamp_seconds{target}` — Unix time of the last check, 0 if never checked. If the scrape loop dies, this goes stale instead of leaving a frozen `up=1` behind.
- `gpu_utilization_percent`, `gpu_memory_used_fraction`, `gpu_temperature_celsius` — each labelled with `gpu` and `source`.
- `http_requests_total` and `http_request_duration_seconds` for this service itself, labelled by route template rather than raw path. Unmatched paths collapse into one `unmatched` series, so a client inventing URLs can't mint a new time series per 404. Unhandled handler errors are recorded as 500s before they propagate — a monitoring service whose own crashes don't show in its metrics would be a special kind of useless. Responses also carry an `X-Request-ID`: yours is echoed back if it looks like an id (letters, digits, dot, dash, underscore, up to 128 chars), otherwise you get a fresh uuid, because the id ends up in log lines.
- `monitoring_scrape_errors_total` and `monitoring_gpu_read_errors_total` — so "the monitoring is broken" looks different from "the target is down." GPU read failures count here no matter which path hit them, scrape loop or API request.

### About the GPU source label

`GPU_SOURCE=auto` uses `nvidia-smi` when the binary is on PATH and falls back to a mock that generates smooth sine-wave readings for 2 fake 24 GiB GPUs. The mock exists so the dashboard and alerts can be exercised on a laptop or in CI. Every GPU series carries `source="mock"` or `source="nvidia-smi"`, and `/api/gpu` says the same, so mock numbers can't quietly pass as real telemetry.

If you set `GPU_SOURCE=nvidia-smi` explicitly and the binary is missing, the service refuses to start. That's deliberate — I'd rather have a crash loop I notice than a dashboard full of invented numbers.

## Alerts

`prometheus/alerts.yml` has 12 rules in four groups. The ones I'd expect to page on:

- `InferenceTargetDown` — `inference_target_up == 0` for 1m (critical)
- `GPUMemoryNearFull` — GPU memory above 92% for 5m (critical)
- `PrometheusTargetDown` — Prometheus itself can't scrape something (critical)

The rest are warnings: failure streak ≥ 3, check error rate above 20% over 5m, health checks taking over 1s, p95 predict latency over 500ms, p95 time-to-first-token over 2s, GPU utilization over 90% for 10m, GPU temperature over 85°C, and the two "monitoring itself is failing" alerts.

Alertmanager groups by alert name and severity; criticals repeat hourly, everything else every 4 hours. The receiver in `alertmanager/alertmanager.yml` is a placeholder webhook pointing at `http://localhost:5001/alerts` — point it at Slack or PagerDuty before you rely on any of this. If alerts seem to never fire, check Prometheus's Alerts page first to see whether rules are even evaluating; the placeholder receiver fails silently from the dashboard's point of view.

Thresholds are starting points for a small deployment. The `for:` durations and latency budgets should be tuned to whatever SLOs the services actually have.

## Configuration

Everything is environment variables, so the same image runs locally, under compose, and in Kubernetes via the ConfigMap in `k8s/configmap.yaml`.

| Variable | Default | What it does |
|---|---|---|
| `TARGETS` | _(empty)_ | `name=url` pairs, comma-separated. Empty is allowed — the service still serves its own metrics and GPU readings. Malformed entries fail startup rather than silently monitoring nothing: names are limited to letters, digits, dot, dash, and underscore (they become Prometheus label values), and URLs need a real host and a valid port, so `http://:8000` fails at boot instead of failing every check round forever. |
| `SCRAPE_INTERVAL_SECONDS` | `15` | Seconds between check rounds |
| `CHECK_TIMEOUT_SECONDS` | `3` | Per-target health-check timeout |
| `GPU_SOURCE` | `auto` | `auto`, `mock`, or `nvidia-smi` |
| `MOCK_GPU_COUNT` | `2` | How many GPUs the mock simulates |
| `MONITORING_DISABLE_LOOP` | `0` | Turns off the background loop; the tests use this and drive checks manually |

Numeric values are validated at startup — a zero or negative interval raises an error naming the variable instead of spinning the loop hot.

## Running it

Just the service, against a target you already have running:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
TARGETS="sentiment=http://127.0.0.1:8001" GPU_SOURCE=mock \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then poke at it:

```bash
curl -s localhost:8000/api/summary
curl -s localhost:8000/api/gpu
curl -s localhost:8000/metrics | grep gpu_utilization_percent
./scripts/smoke_test.sh
```

The smoke script hits `/health`, `/ready`, `/api/gpu`, `/api/summary`, and greps `/metrics` for the key series. Give it a base URL as an argument if the service isn't on `127.0.0.1:8000`.

The full stack — monitoring, Prometheus, Alertmanager, Grafana — is one compose file:

```bash
docker compose up --build
```

Grafana is on http://localhost:3000 (admin/admin, a local demo credential — change it before this runs anywhere shared), Prometheus on :9090, Alertmanager on :9093, the monitoring service on :8000. The dashboard and datasource provision themselves. Panels that show predict latency or token throughput need the Project 1 and Project 3 services actually running; without them those panels are empty and the `ai-inference` / `llm-gateway` scrape jobs show as down, which is correct, just noisy. On a GPU host, uncomment the `runtime: nvidia` block in `docker-compose.yml` so the container can see `nvidia-smi`; without it you'll get `source="mock"` on the GPU panels even on real hardware.

For Kubernetes there's a plain set of manifests in `k8s/` — deployment, service, ConfigMap, plus a ServiceMonitor and PrometheusRule for clusters running the Prometheus Operator. Without the operator, scrape `/metrics` with a regular Prometheus using `prometheus/prometheus.yml` as the reference. `k8s/prometheusrule.yaml` mirrors the same alert rules as `prometheus/alerts.yml`; if you change a threshold, change it in both places (a test checks that alert expressions only reference metrics that exist, but it won't catch the two files drifting apart on thresholds).

## Tests

```bash
pytest -q                        # 78 tests
python scripts/check_configs.py  # config validation without pytest
```

The tests cover the target checker (success, HTTP error, connection error, the invalid-URL regression, concurrent rounds finishing in one timeout window rather than N), the failure-streak and error-rate bookkeeping, `nvidia-smi` CSV parsing and the mock's determinism, config parsing strictness, and the API surface — including how HTTP metrics get labelled, that a crashing handler still counts as a 500, and that a failed GPU read degrades `/api/summary` instead of killing it.

`tests/test_config_files.py` is the one I'd point at first if you're wondering why config files have tests at all. A dashboard panel querying a misspelled metric name doesn't error — it just renders empty forever, and an alert on a metric that doesn't exist never fires and never complains. So the tests parse every shipped YAML/JSON file, check that alerts carry a severity and a summary, and verify that every metric referenced by a panel or an alert expression is one the services actually expose. `scripts/check_configs.py` is the standalone version of that for CI or a pre-commit hook.

## Where to look in the code

- `app/targets.py` — the checker. `check_one` records a result instead of raising, which is what makes the concurrent `check_all` safe. Most of the interesting decisions (streak vs. error rate, the last-check timestamp gauge) are in here.
- `app/gpu.py` — the two GPU providers and the `nvidia-smi` CSV parser. The parser raises on a malformed line rather than dropping a GPU silently.
- `app/config.py` — env parsing, including the `TARGETS` format and its validation.
- `app/metrics.py` — every metric definition in one place.
- `app/main.py` — the FastAPI app, the background loop, and the request middleware that labels metrics by route template.

## Limits

I developed and tested this locally against stubbed and locally running targets — the smoke test ran against a real local instance of the Project 1 service, and the test suite drives the checker through fake transports. It has not run against a production fleet, and I haven't run the Docker or Kubernetes paths end to end in the environment where I built it (no Docker daemon, no cluster, no GPU there), so `docker compose up` and `kubectl apply -f k8s/` are validated as config files, not as live deployments. The `nvidia-smi` provider is tested through its CSV parser, not against real hardware.

Other things to know before leaning on it:

- Target status is in memory. Restart the service and the error rates and streaks start over; Prometheus keeps the history, the JSON endpoints don't.
- There's no auth on any endpoint, including `/api/*`. Fine for a cluster-internal service behind a network policy; don't expose it publicly as-is.
- Health checks only ask "did `/health` return 200." A service can pass that and still fail every real request — the predict-latency and TTFT alerts cover some of that gap, but only for the two services I built this around.
- The Alertmanager receiver is a placeholder, as noted above. Nothing pages anyone until you replace it.
