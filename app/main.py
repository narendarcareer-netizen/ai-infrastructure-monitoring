"""Monitoring service for the inference projects.

Health-checks the configured targets, reads GPU telemetry, and
exposes both as Prometheus metrics plus a small JSON API. The
Prometheus/Grafana/Alertmanager configs that consume this live in
prometheus/, grafana/, and alertmanager/.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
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


def _read_gpu(publish: bool) -> tuple[list, str | None]:
    """Read GPU telemetry, counting failures instead of raising.

    nvidia-smi can exit nonzero or print a line the parser rejects.
    Wherever that happens — scrape loop or API request — it should
    land in monitoring_gpu_read_errors_total so the "monitoring
    itself is failing" alert sees it, not surface as a bare 500
    that takes the target rollup down with it.
    """
    try:
        readings = gpu_provider.read()
        if publish:
            metrics.publish_gpu_readings(readings)
    except Exception as exc:
        metrics.GPU_READ_ERRORS.inc()
        logger.exception("GPU read failed")
        return [], f"{type(exc).__name__}: {exc}"
    return readings, None


async def _scrape_loop() -> None:
    while True:
        try:
            await checker.check_all()
        except Exception:  # keep the loop alive; errors are in metrics
            logger.exception("target check round failed")
        _read_gpu(publish=True)
        await asyncio.sleep(settings.scrape_interval_seconds)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = None
    # One GPU round up front, so /metrics isn't empty until the first tick.
    _read_gpu(publish=True)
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


# The request id lands in log lines and the response header, so only
# echo ids that look like ids. Anything else gets a fresh uuid —
# echoing arbitrary client text into logs is asking for pollution.
_REQUEST_ID_OK = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _record_request(request: Request, status_code: int, started: float) -> None:
    # Label by route template, not raw path — otherwise every invented
    # URL mints a new series. Unmatched requests share one "unmatched".
    route = request.scope.get("route")
    endpoint = route.path if route is not None else "unmatched"
    metrics.HTTP_REQUESTS.labels(
        method=request.method,
        endpoint=endpoint,
        status=str(status_code),
    ).inc()
    metrics.HTTP_DURATION.labels(endpoint=endpoint).observe(
        time.perf_counter() - started
    )


@app.middleware("http")
async def request_context(request: Request, call_next):
    incoming_id = request.headers.get("X-Request-ID", "")
    request_id = (
        incoming_id if _REQUEST_ID_OK.match(incoming_id) else uuid.uuid4().hex
    )
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # Record the 500 before re-raising. Without this, a crashing
        # handler shows up in the response but not in the metrics —
        # and "the monitoring shows nothing wrong" is the worst
        # failure mode a monitoring service can have.
        _record_request(request, 500, started)
        logger.exception(
            "request_id=%s method=%s path=%s unhandled handler error",
            request_id, request.method, request.url.path,
        )
        raise
    duration = time.perf_counter() - started
    response.headers["X-Request-ID"] = request_id
    _record_request(request, response.status_code, started)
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
    return {"service": "ai-infrastructure-monitoring", "version": app.version}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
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
    readings, error = _read_gpu(publish=True)
    if error is not None:
        return JSONResponse(
            status_code=503,
            content={"source": gpu_provider.source, "error": error, "gpus": []},
        )
    return {
        "source": gpu_provider.source,
        "gpus": [r.as_dict() for r in readings],
    }


@app.get("/api/summary")
def api_summary():
    summary = checker.summary()
    readings, error = _read_gpu(publish=False)
    summary["gpu"] = {
        "source": gpu_provider.source,
        # None on a clean read. On failure the target rollup above is
        # still good data, so summary degrades instead of 500ing.
        "error": error,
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
