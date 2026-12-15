"""Health checks for inference targets.

Polls each target's /health and publishes the result to Prometheus.
The HTTP client is injectable so tests can fake the transport.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import httpx

from app import metrics
from app.config import Target


@dataclass
class TargetStatus:
    name: str
    url: str
    up: bool = False
    last_status_code: int | None = None
    last_latency_seconds: float | None = None
    last_checked_at: float | None = None
    last_error: str | None = None
    checks_ok: int = 0
    checks_failed: int = 0
    consecutive_failures: int = 0

    @property
    def error_rate(self) -> float:
        total = self.checks_ok + self.checks_failed
        return (self.checks_failed / total) if total else 0.0

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "url": self.url,
            "up": self.up,
            "last_status_code": self.last_status_code,
            "last_latency_seconds": (
                round(self.last_latency_seconds, 4)
                if self.last_latency_seconds is not None
                else None
            ),
            "last_checked_at": self.last_checked_at,
            "last_error": self.last_error,
            "checks_ok": self.checks_ok,
            "checks_failed": self.checks_failed,
            "consecutive_failures": self.consecutive_failures,
            "error_rate": round(self.error_rate, 4),
        }


@dataclass
class TargetChecker:
    targets: list[Target]
    timeout_seconds: float = 3.0
    statuses: dict[str, TargetStatus] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for t in self.targets:
            self.statuses[t.name] = TargetStatus(name=t.name, url=t.url)
            metrics.TARGET_UP.labels(target=t.name).set(0)
            metrics.TARGET_ERROR_RATE.labels(target=t.name).set(0)
            metrics.TARGET_LAST_CHECK.labels(target=t.name).set(0)
            metrics.TARGET_CONSECUTIVE_FAILURES.labels(target=t.name).set(0)

    async def check_one(
        self, target: Target, client: httpx.AsyncClient
    ) -> TargetStatus:
        status = self.statuses[target.name]
        started = time.perf_counter()
        try:
            resp = await client.get(
                target.health_url, timeout=self.timeout_seconds
            )
            latency = time.perf_counter() - started
            status.last_status_code = resp.status_code
            status.last_latency_seconds = latency
            status.last_checked_at = time.time()
            if resp.status_code == 200:
                status.up = True
                status.last_error = None
                status.checks_ok += 1
                status.consecutive_failures = 0
                metrics.TARGET_CHECKS.labels(target=target.name, result="ok").inc()
            else:
                status.up = False
                status.last_error = f"HTTP {resp.status_code}"
                status.checks_failed += 1
                status.consecutive_failures += 1
                metrics.TARGET_CHECKS.labels(
                    target=target.name, result="error"
                ).inc()
                metrics.SCRAPE_ERRORS.labels(target=target.name).inc()
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            # InvalidURL isn't an HTTPError subclass in httpx; catch it
            # too, or one bad URL crashes the whole round.
            status.up = False
            status.last_status_code = None
            status.last_latency_seconds = time.perf_counter() - started
            status.last_checked_at = time.time()
            status.last_error = f"{type(exc).__name__}: {exc}"
            status.checks_failed += 1
            status.consecutive_failures += 1
            metrics.TARGET_CHECKS.labels(target=target.name, result="error").inc()
            metrics.SCRAPE_ERRORS.labels(target=target.name).inc()
        metrics.TARGET_UP.labels(target=target.name).set(1 if status.up else 0)
        metrics.TARGET_ERROR_RATE.labels(target=target.name).set(status.error_rate)
        # The streak reacts on the first bad round; the lifetime error
        # rate still reads "mostly fine" for a while after a target dies.
        metrics.TARGET_CONSECUTIVE_FAILURES.labels(target=target.name).set(
            status.consecutive_failures
        )
        if status.last_latency_seconds is not None:
            metrics.TARGET_CHECK_DURATION.labels(target=target.name).observe(
                status.last_latency_seconds
            )
        # Publish the check time so a dead loop shows up as a stale
        # gauge instead of hiding behind up=1.
        if status.last_checked_at is not None:
            metrics.TARGET_LAST_CHECK.labels(target=target.name).set(
                status.last_checked_at
            )
        if status.last_latency_seconds is not None:
            metrics.TARGET_LATENCY.labels(target=target.name).set(
                status.last_latency_seconds
            )
        return status

    async def check_all(
        self, client: httpx.AsyncClient | None = None
    ) -> list[TargetStatus]:
        own_client = client is None
        if own_client:
            # trust_env=False: internal targets must not go through a
            # proxy from the environment (that broke check rounds once).
            client = httpx.AsyncClient(trust_env=False)
        try:
            # Concurrent, so one slow target doesn't hold up the round.
            # check_one records failures instead of raising, so gather
            # can't lose a result to a sibling's error.
            return list(
                await asyncio.gather(
                    *(self.check_one(t, client) for t in self.targets)
                )
            )
        finally:
            if own_client:
                await client.aclose()

    def summary(self) -> dict:
        statuses = list(self.statuses.values())
        up = sum(1 for s in statuses if s.up)
        latencies = [
            s.last_latency_seconds
            for s in statuses
            if s.last_latency_seconds is not None
        ]
        checked_at = [
            s.last_checked_at
            for s in statuses
            if s.last_checked_at is not None
        ]
        return {
            "targets_total": len(statuses),
            "targets_up": up,
            "targets_down": len(statuses) - up,
            "all_up": bool(statuses) and up == len(statuses),
            "max_target_latency_seconds": (
                round(max(latencies), 4) if latencies else None
            ),
            # Earliest outage signal in the summary: moves before the
            # lifetime error rate does.
            "max_consecutive_failures": max(
                (s.consecutive_failures for s in statuses), default=0
            ),
            # oldest_check_age_seconds stays None until every target has
            # been checked once, so "no data" never reads as "fresh".
            "targets_never_checked": len(statuses) - len(checked_at),
            "oldest_check_age_seconds": (
                round(time.time() - min(checked_at), 1)
                if checked_at and len(checked_at) == len(statuses)
                else None
            ),
            "targets": [s.as_dict() for s in statuses],
        }
