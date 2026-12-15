"""Health-checking of inference targets.

The checker polls each target's ``/health`` endpoint (the same probe
Kubernetes uses), records up/latency/status, and publishes the result
to Prometheus. The HTTP client is injectable so tests can drive every
branch — success, HTTP error, connection failure, timeout — without a
real server.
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
            # InvalidURL is not an HTTPError subclass in httpx — without
            # catching it here, one bad URL would crash the whole round
            # instead of recording a failed check for that target.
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
        # Streak + duration histogram: error_rate is a lifetime average
        # that moves slowly, so a target that just went down still reads
        # "mostly fine" for a while. The consecutive-failure streak
        # reacts on the first bad round, and the histogram gives p95
        # check latency over a window instead of one last sample.
        metrics.TARGET_CONSECUTIVE_FAILURES.labels(target=target.name).set(
            status.consecutive_failures
        )
        if status.last_latency_seconds is not None:
            metrics.TARGET_CHECK_DURATION.labels(target=target.name).observe(
                status.last_latency_seconds
            )
        # Both branches above stamp last_checked_at, so publish it here
        # once: a gauge stuck at 0 means "never checked" (dead loop),
        # while a frozen old value means "checks stopped" — either way
        # the staleness is visible in Prometheus instead of hiding
        # behind a stale up=1.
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
            # trust_env=False: targets are internal services — health
            # checks must never be routed through an HTTP(S) proxy from
            # the environment (and proxy env parsing must never break
            # a check round).
            client = httpx.AsyncClient(trust_env=False)
        try:
            # Concurrent: one slow target must not delay the round for
            # every other target (a 3s timeout x N targets sequential
            # would stretch a 15s scrape interval past usefulness).
            # check_one records failures instead of raising, so gather
            # cannot lose a target's result to a sibling's error.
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
            # Worst current failure streak: 0 means every target's last
            # check passed; a growing value is the earliest outage signal
            # in the summary (it moves before the lifetime error rate).
            "max_consecutive_failures": max(
                (s.consecutive_failures for s in statuses), default=0
            ),
            # Staleness at a glance: any target never checked means the
            # loop has not reached it yet (or died before the first
            # round); oldest_check_age_seconds is None until every
            # target has at least one check, so "no data" never reads
            # as "fresh".
            "targets_never_checked": len(statuses) - len(checked_at),
            "oldest_check_age_seconds": (
                round(time.time() - min(checked_at), 1)
                if checked_at and len(checked_at) == len(statuses)
                else None
            ),
            "targets": [s.as_dict() for s in statuses],
        }
