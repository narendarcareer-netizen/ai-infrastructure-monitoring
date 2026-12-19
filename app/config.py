"""Settings from environment variables.

Parsing is strict on purpose: a malformed TARGETS entry should fail
startup, not quietly monitor nothing.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse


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


# Target names become Prometheus label values and Grafana variable
# values. A name with spaces or quotes is legal in a label but
# breaks hand-written PromQL matchers and dashboard templating, so
# keep names to the characters that are safe everywhere.
_TARGET_NAME_OK = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_target_url(url: str) -> None:
    # startswith("http://") isn't enough: "http://:8000" and
    # "http://host:99999" pass it, then fail every health check
    # forever instead of failing startup once.
    if any(c.isspace() for c in url):
        raise ValueError(f"target URL must not contain whitespace, got: {url!r}")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"target URL must start with http(s)://, got: {url!r}")
    if not parsed.hostname:
        raise ValueError(f"target URL must include a host, got: {url!r}")
    try:
        parsed.port  # raises ValueError on an out-of-range port
    except ValueError:
        raise ValueError(f"target URL has an invalid port, got: {url!r}") from None


def parse_targets(raw: str) -> list[Target]:
    """Parse TARGETS: comma-separated name=url pairs.

    E.g. "sentiment=http://ai-inference:8000,llm=http://llm-gateway:8000".
    Empty means no targets.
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
        if not _TARGET_NAME_OK.match(name):
            raise ValueError(
                f"target name must use letters, digits, dot, dash, or "
                f"underscore, got: {name!r}"
            )
        _validate_target_url(url)
        targets.append(Target(name=name, url=url))
    names = [t.name for t in targets]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate target names in TARGETS: {names}")
    return targets


@dataclass(frozen=True)
class Settings:
    targets: list[Target] = field(default_factory=list)
    scrape_interval_seconds: float = 15.0
    check_timeout_seconds: float = 3.0
    # auto | mock | nvidia-smi; auto uses nvidia-smi if present, else mock.
    gpu_source: str = "auto"
    mock_gpu_count: int = 2
    # Tests turn the loop off and drive checks manually.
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
