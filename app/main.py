"""AI infrastructure monitoring service.

The observability layer for the portfolio's inference services
(Project 1 sentiment API, Project 3 vLLM gateway): it health-checks
configured targets, publishes GPU telemetry, and exposes everything
in Prometheus format for scraping, alerting (prometheus/alerts.yml),
and Grafana dashboards (grafana/dashboards/).

Endpoints:
  GET /            service info + configured targets + GPU source
  GET /version     service name + version
  GET /health      liveness — process is up
  GET /ready       readiness — checker + GPU provider initialized
  GET /metrics     Prometheus exposition
  GET /api/targets JSON health status per target
  GET /api/gpu     JSON GPU readings (source-labelled: mock vs real)
  GET /api/summary rollup: targets up/down, worst latency, GPU peak
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import metrics
from app.config import Settings
from app.gpu import build_provider
from app.targets import TargetChecker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("monitoring")

settings = Settings.from_env()
checker = TargetChecker(
    targets=settings.targets, timeout_seconds=settings.check_timeout_seconds
)
gpu_provider = build_provider(settings.gpu_source, settings.mock_gpu_count)
_started_at = time.time()


async def _scrape_loop() -> None:
    """Background loop: check targets + refresh GPU gauges."""
    while True:
        try:
            await checker.check_all()
        except Exception:  # keep the loop alive; errors are in metrics
            logger.exception("target check round failed")
        try:
            metrics.publish_gpu_readings(gpu_provider.read())
        except Exception:
            metrics.GPU_READ_ERRORS.inc()
            logger.exception("GPU read failed")
        await asyncio.sleep(settings.scrape_interval_seconds)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = None
    # Publish one GPU round immediately so /metrics is useful at once.
    try:
        metrics.publish_gpu_readings(gpu_provider.read())
    except Exception:
        metrics.GPU_READ_ERRORS.inc()
        logger.exception("initial GPU read failed")
    if not settings.disable_loop:
        task = asyncio.create_task(_scrape_loop())
    yield
    if task is not None:
        task.cancel()


app = FastAPI(
    title="ai-infrastructure-monitoring",
    description="Prometheus monitoring for AI inference services: target health, latency, GPU telemetry",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    started = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - started
    response.headers["X-Request-ID"] = request_id
    # Label by route template, not raw path: a 404 scan (or any client
    # inventing URLs) would otherwise mint a new Prometheus series per
    # path and blow up cardinality. Unmatched requests collapse into
    # one "unmatched" series — same fix as the P1/P3 services.
    route = request.scope.get("route")
    endpoint = route.path if route is not None else "unmatched"
    metrics.HTTP_REQUESTS.labels(
        method=request.method,
        endpoint=endpoint,
        status=str(response.status_code),
    ).inc()
    metrics.HTTP_DURATION.labels(endpoint=endpoint).observe(duration)
    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%s",
        request_id, request.method, request.url.path,
        response.status_code, round(duration * 1000, 2),
    )
    return response


@app.get("/")
def root():
    return {
        "service": "ai-infrastructure-monitoring",
        "gpu_source": gpu_provider.source,
        "targets": [t.name for t in settings.targets],
        "scrape_interval_seconds": settings.scrape_interval_seconds,
        "uptime_seconds": round(time.time() - _started_at, 1),
        "endpoints": [
            "/version", "/health", "/ready", "/metrics",
            "/api/targets", "/api/gpu", "/api/summary",
        ],
    }


@app.get("/version")
def version():
    """Service identity — same shape as the other portfolio services."""
    return {"service": "ai-infrastructure-monitoring", "version": app.version}


@app.get("/health")
def health():
    """Liveness probe: the process is up."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness probe: checker and GPU provider are initialized."""
    return {
        "status": "ready",
        "targets_configured": len(settings.targets),
        "gpu_source": gpu_provider.source,
    }


@app.get("/api/targets")
def api_targets():
    return {"targets": [s.as_dict() for s in checker.statuses.values()]}


@app.get("/api/gpu")
def api_gpu():
    readings = gpu_provider.read()
    metrics.publish_gpu_readings(readings)
    return {
        "source": gpu_provider.source,
        "gpus": [r.as_dict() for r in readings],
    }


@app.get("/api/summary")
def api_summary():
    summary = checker.summary()
    readings = gpu_provider.read()
    summary["gpu"] = {
        "source": gpu_provider.source,
        "count": len(readings),
        "max_utilization_percent": (
            round(max(r.utilization_percent for r in readings), 1)
            if readings else None
        ),
        "max_memory_used_fraction": (
            round(max(r.memory_used_fraction for r in readings), 4)
            if readings else None
        ),
        "max_temperature_celsius": (
            round(max(r.temperature_celsius for r in readings), 1)
            if readings else None
        ),
    }
    summary["uptime_seconds"] = round(time.time() - _started_at, 1)
    return summary


@app.get("/metrics")
def prom_metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
