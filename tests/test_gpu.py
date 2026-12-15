import pytest
from prometheus_client import REGISTRY

from app import metrics
from app.gpu import (
    MockGPUProvider,
    build_provider,
    parse_nvidia_smi_csv,
)

SAMPLE_CSV = """0, NVIDIA L4, 87, 18000, 23034, 71
1, NVIDIA L4, 12, 2048, 23034, 44
"""


def test_parse_nvidia_smi_csv():
    readings = parse_nvidia_smi_csv(SAMPLE_CSV)
    assert len(readings) == 2
    first = readings[0]
    assert first.index == 0
    assert first.name == "NVIDIA L4"
    assert first.utilization_percent == 87.0
    assert first.memory_used_mib == 18000.0
    assert first.memory_total_mib == 23034.0
    assert first.temperature_celsius == 71.0
    assert first.source == "nvidia-smi"
    assert 0.78 < first.memory_used_fraction < 0.79


def test_parse_nvidia_smi_csv_rejects_malformed_line():
    with pytest.raises(ValueError):
        parse_nvidia_smi_csv("0, NVIDIA L4, 87\n")


def test_parse_nvidia_smi_csv_empty():
    assert parse_nvidia_smi_csv("\n") == []


def test_mock_provider_shape_and_ranges():
    provider = MockGPUProvider(gpu_count=2)
    readings = provider.read(now=1_000_000.0)
    assert len(readings) == 2
    for r in readings:
        assert r.source == "mock"
        assert 0 <= r.utilization_percent <= 100
        assert 0 < r.memory_used_mib <= r.memory_total_mib
        assert 0 < r.memory_used_fraction <= 1
        assert r.temperature_celsius > 0


def test_mock_provider_deterministic_for_same_time():
    provider = MockGPUProvider(gpu_count=2)
    a = provider.read(now=12345.0)
    b = provider.read(now=12345.0)
    assert a == b


def test_mock_provider_rejects_zero_gpus():
    with pytest.raises(ValueError):
        MockGPUProvider(gpu_count=0)


def test_build_provider_mock():
    assert build_provider("mock", mock_gpu_count=3).source == "mock"


def test_build_provider_nvidia_smi_fails_fast_without_binary(monkeypatch):
    monkeypatch.setattr("app.gpu.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError):
        build_provider("nvidia-smi")


def test_build_provider_auto_falls_back_to_mock(monkeypatch):
    monkeypatch.setattr("app.gpu.shutil.which", lambda _: None)
    assert build_provider("auto").source == "mock"


def test_publish_gpu_readings_sets_memory_fraction_gauge():
    readings = parse_nvidia_smi_csv(SAMPLE_CSV)
    metrics.publish_gpu_readings(readings)
    value = REGISTRY.get_sample_value(
        "gpu_memory_used_fraction", {"gpu": "0", "source": "nvidia-smi"}
    )
    assert value == pytest.approx(18000 / 23034)
