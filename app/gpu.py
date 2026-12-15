"""GPU telemetry: real ``nvidia-smi`` readings, or a labelled mock.

Two providers behind one interface, mirroring Project 3's engine split:

* ``nvidia-smi`` — shells out to
  ``nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits``
  and parses the CSV. Used on GPU hosts / GPU node pools.
* ``mock`` — deterministic synthetic readings (seeded per GPU, varying
  smoothly with time) for laptops, CI, and this repo's tests. Every
  reading carries ``source="mock"`` so mock numbers are never mistaken
  for real GPU telemetry in dashboards or alerts.

``GPU_SOURCE=auto`` picks nvidia-smi when the binary is on PATH and
falls back to mock. ``GPU_SOURCE=nvidia-smi`` fails fast when the
binary is missing — production must never silently report mock data.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import time
from dataclasses import dataclass

NVIDIA_SMI_QUERY = (
    "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu"
)


@dataclass(frozen=True)
class GPUReading:
    index: int
    name: str
    utilization_percent: float
    memory_used_mib: float
    memory_total_mib: float
    temperature_celsius: float
    source: str  # "nvidia-smi" | "mock"

    @property
    def memory_used_fraction(self) -> float:
        if self.memory_total_mib <= 0:
            return 0.0
        return self.memory_used_mib / self.memory_total_mib

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "utilization_percent": round(self.utilization_percent, 1),
            "memory_used_mib": round(self.memory_used_mib, 1),
            "memory_total_mib": round(self.memory_total_mib, 1),
            "memory_used_fraction": round(self.memory_used_fraction, 4),
            "temperature_celsius": round(self.temperature_celsius, 1),
            "source": self.source,
        }


def parse_nvidia_smi_csv(output: str) -> list[GPUReading]:
    """Parse ``--format=csv,noheader,nounits`` output into readings.

    Raises ValueError on a malformed line — a parser that silently
    drops GPUs would hide exactly the failures monitoring exists to
    catch.
    """
    readings: list[GPUReading] = []
    for line in output.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 6:
            raise ValueError(f"expected 6 fields from nvidia-smi, got: {line!r}")
        index_s, name, util_s, mem_used_s, mem_total_s, temp_s = parts
        readings.append(
            GPUReading(
                index=int(index_s),
                name=name,
                utilization_percent=float(util_s),
                memory_used_mib=float(mem_used_s),
                memory_total_mib=float(mem_total_s),
                temperature_celsius=float(temp_s),
                source="nvidia-smi",
            )
        )
    return readings


class NvidiaSmiProvider:
    source = "nvidia-smi"

    def __init__(self, binary: str = "nvidia-smi") -> None:
        self._binary = binary

    def read(self) -> list[GPUReading]:
        proc = subprocess.run(
            [
                self._binary,
                f"--query-gpu={NVIDIA_SMI_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return parse_nvidia_smi_csv(proc.stdout)


class MockGPUProvider:
    """Synthetic GPUs: smooth sine-wave load, stable across calls.

    Values depend only on (gpu index, time bucket), so repeated reads
    within the same second agree — tests can assert on shape and
    ranges without flakiness.
    """

    source = "mock"
    _TOTAL_MIB = 24576.0  # 24 GiB, e.g. L4 / RTX 4090 class

    def __init__(self, gpu_count: int = 2) -> None:
        if gpu_count < 1:
            raise ValueError("mock gpu_count must be >= 1")
        self._gpu_count = gpu_count

    def read(self, now: float | None = None) -> list[GPUReading]:
        t = time.time() if now is None else now
        readings = []
        for i in range(self._gpu_count):
            # Different phase per GPU so the two traces don't move in lockstep.
            util = 55 + 35 * math.sin(t / 60.0 + i * 1.7)
            util = max(0.0, min(100.0, util))
            mem_fraction = 0.45 + 0.25 * math.sin(t / 120.0 + i)
            mem_used = self._TOTAL_MIB * max(0.05, min(0.95, mem_fraction))
            temp = 45 + util * 0.35
            readings.append(
                GPUReading(
                    index=i,
                    name=f"Mock GPU {i} (synthetic)",
                    utilization_percent=util,
                    memory_used_mib=mem_used,
                    memory_total_mib=self._TOTAL_MIB,
                    temperature_celsius=temp,
                    source="mock",
                )
            )
        return readings


def build_provider(gpu_source: str, mock_gpu_count: int = 2):
    """Resolve GPU_SOURCE to a provider (see module docstring)."""
    if gpu_source == "mock":
        return MockGPUProvider(gpu_count=mock_gpu_count)
    if gpu_source == "nvidia-smi":
        if shutil.which("nvidia-smi") is None:
            raise RuntimeError(
                "GPU_SOURCE=nvidia-smi but nvidia-smi is not on PATH; "
                "refusing to fall back to mock data"
            )
        return NvidiaSmiProvider()
    # auto
    if shutil.which("nvidia-smi") is not None:
        return NvidiaSmiProvider()
    return MockGPUProvider(gpu_count=mock_gpu_count)
