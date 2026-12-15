"""Environment-driven configuration for the monitoring service.

All settings come from environment variables so the same image runs
locally, in docker-compose, and in Kubernetes (ConfigMap) without
rebuilds. Parsing is strict: a malformed TARGETS entry fails fast at
startup instead of silently monitoring nothing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


def _env_float(name: str, default: str) -> float:
    raw = _env(name, default)
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def _env_int(name: str, default: str) -> int:
    raw = _env(name, default)
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


@dataclass(frozen=True)
class Target:
    """One inference service to health-check and report on."""

    name: str
    url: str  # base URL, no trailing slash, e.g. http://ai-inference:8000

    @property
    def health_url(self) -> str:
        return f"{self.url}/health"


def parse_targets(raw: str) -> list[Target]:
    """Parse TARGETS: comma-separated ``name=url`` pairs.

    Example: ``sentiment=http://ai-inference:8000,llm=http://llm-gateway:8000``
    An empty string means "no targets" (the service still serves its own
    metrics and GPU readings).
    """
    targets: list[Target] = []
    if not raw.strip():
        return targets
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"TARGETS entry must be name=url, got: {chunk!r}")
        name, url = chunk.split("=", 1)
        name, url = name.strip(), url.strip().rstrip("/")
        if not name or not url:
            raise ValueError(f"TARGETS entry must be name=url, got: {chunk!r}")
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"target URL must start with http(s)://, got: {url!r}")
        targets.append(Target(name=name, url=url))
    names = [t.name for t in targets]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate target names in TARGETS: {names}")
    return targets


@dataclass(frozen=True)
class Settings:
    targets: list[Target] = field(default_factory=list)
    # Seconds between target health-check rounds.
    scrape_interval_seconds: float = 15.0
    # Per-target HTTP timeout for health checks.
    check_timeout_seconds: float = 3.0
    # GPU telemetry source: auto | mock | nvidia-smi.
    # auto = nvidia-smi when the binary exists, mock otherwise.
    gpu_source: str = "auto"
    # Number of GPUs the mock provider simulates.
    mock_gpu_count: int = 2
    # Disable the background scrape loop (tests drive checks manually).
    disable_loop: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        gpu_source = _env("GPU_SOURCE", "auto").lower()
        if gpu_source not in {"auto", "mock", "nvidia-smi"}:
            raise ValueError(
                f"GPU_SOURCE must be auto|mock|nvidia-smi, got {gpu_source!r}"
            )
        scrape_interval = _env_float("SCRAPE_INTERVAL_SECONDS", "15")
        if scrape_interval <= 0:
            raise ValueError(
                f"SCRAPE_INTERVAL_SECONDS must be > 0, got {scrape_interval}"
            )
        check_timeout = _env_float("CHECK_TIMEOUT_SECONDS", "3")
        if check_timeout <= 0:
            raise ValueError(
                f"CHECK_TIMEOUT_SECONDS must be > 0, got {check_timeout}"
            )
        mock_gpu_count = _env_int("MOCK_GPU_COUNT", "2")
        if mock_gpu_count < 1:
            raise ValueError(f"MOCK_GPU_COUNT must be >= 1, got {mock_gpu_count}")
        return cls(
            targets=parse_targets(_env("TARGETS", "")),
            scrape_interval_seconds=scrape_interval,
            check_timeout_seconds=check_timeout,
            gpu_source=gpu_source,
            mock_gpu_count=mock_gpu_count,
            disable_loop=_env("MONITORING_DISABLE_LOOP", "0") in {"1", "true", "yes"},
        )
