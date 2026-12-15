"""Prometheus metrics for AI infrastructure monitoring.

Metric naming follows the Prometheus convention (snake_case, base
units in the name: ``_seconds``, ``_bytes``, ``_percent``,
``_celsius``). The catalog:

Self (RED — rate/errors/duration of this service):
  http_requests_total{method,endpoint,status}
  http_request_duration_seconds{endpoint}
  (endpoint is the route template, e.g. /api/targets — unmatched
  paths collapse into one "unmatched" series so a 404 scan cannot
  blow up metric cardinality)

Targets (the inference services being watched):
  inference_target_up{target}                  1 = last health check OK
  inference_target_latency_seconds{target}     last health-check latency
  inference_target_check_duration_seconds{target}
                                               health-check duration histogram
                                               (percentiles over time — the
                                               gauge above only holds the
                                               most recent sample)
  inference_target_consecutive_failures{target}
                                               current run of failed checks
                                               (0 after any success — a streak
                                               separates a blip from an outage
                                               faster than the error rate)
  inference_target_error_rate{target}          failed / total checks (0..1)
  inference_target_checks_total{target,result} ok | error
  inference_target_last_check_timestamp_seconds{target}
                                               Unix time of the last check
                                               (0 = never checked — a stale
                                               loop shows up here, not as a
                                               frozen "up" value)

GPU (from app.gpu providers; ``source`` label separates real/mock):
  gpu_utilization_percent{gpu,source}
  gpu_memory_used_bytes{gpu,source}
  gpu_memory_total_bytes{gpu,source}
  gpu_memory_used_fraction{gpu,source}         used / total (0..1)
  gpu_temperature_celsius{gpu,source}

Monitoring health:
  monitoring_scrape_errors_total{target}       failed check rounds
  monitoring_gpu_read_errors_total             failed GPU reads
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

MIB = 1024 * 1024

HTTP_REQUESTS = Counter(
    "http_requests_total", "Total HTTP requests to the monitoring service",
    ["method", "endpoint", "status"],
)
HTTP_DURATION = Histogram(
    "http_request_duration_seconds", "HTTP request duration in seconds",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

TARGET_UP = Gauge(
    "inference_target_up", "1 if the last health check of the target succeeded",
    ["target"],
)
TARGET_LATENCY = Gauge(
    "inference_target_latency_seconds",
    "Latency of the last health check of the target in seconds",
    ["target"],
)
TARGET_CHECK_DURATION = Histogram(
    "inference_target_check_duration_seconds",
    "Health-check duration per target in seconds",
    ["target"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
TARGET_CONSECUTIVE_FAILURES = Gauge(
    "inference_target_consecutive_failures",
    "Current run of consecutive failed health checks for the target",
    ["target"],
)
TARGET_ERROR_RATE = Gauge(
    "inference_target_error_rate",
    "Fraction of health checks that failed for the target (0..1)",
    ["target"],
)
TARGET_CHECKS = Counter(
    "inference_target_checks_total", "Health checks performed per target",
    ["target", "result"],
)
TARGET_LAST_CHECK = Gauge(
    "inference_target_last_check_timestamp_seconds",
    "Unix timestamp of the last health check of the target (0 = never checked)",
    ["target"],
)

GPU_UTILIZATION = Gauge(
    "gpu_utilization_percent", "GPU utilization percent", ["gpu", "source"]
)
GPU_MEMORY_USED = Gauge(
    "gpu_memory_used_bytes", "GPU memory used in bytes", ["gpu", "source"]
)
GPU_MEMORY_TOTAL = Gauge(
    "gpu_memory_total_bytes", "GPU memory total in bytes", ["gpu", "source"]
)
GPU_MEMORY_FRACTION = Gauge(
    "gpu_memory_used_fraction", "GPU memory used as a fraction of total (0..1)",
    ["gpu", "source"],
)
GPU_TEMPERATURE = Gauge(
    "gpu_temperature_celsius", "GPU temperature in Celsius", ["gpu", "source"]
)

SCRAPE_ERRORS = Counter(
    "monitoring_scrape_errors_total", "Failed target check rounds", ["target"]
)
GPU_READ_ERRORS = Counter(
    "monitoring_gpu_read_errors_total", "Failed GPU telemetry reads"
)


def publish_gpu_readings(readings) -> None:
    """Write one round of GPU readings into the gauges."""
    for r in readings:
        gpu = str(r.index)
        GPU_UTILIZATION.labels(gpu=gpu, source=r.source).set(r.utilization_percent)
        GPU_MEMORY_USED.labels(gpu=gpu, source=r.source).set(r.memory_used_mib * MIB)
        GPU_MEMORY_TOTAL.labels(gpu=gpu, source=r.source).set(r.memory_total_mib * MIB)
        GPU_MEMORY_FRACTION.labels(gpu=gpu, source=r.source).set(
            r.memory_used_fraction
        )
        GPU_TEMPERATURE.labels(gpu=gpu, source=r.source).set(r.temperature_celsius)
