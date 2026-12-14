import json
import time
from pathlib import Path

from inferbisect.telemetry import TelemetryCollector


def wait_samples(collector, count=1):
    deadline = time.monotonic() + 2
    while collector.samples < count and time.monotonic() < deadline:
        time.sleep(0.005)
    assert collector.samples >= count


def test_three_consecutive_query_failures_stop_sampler(tmp_path, monkeypatch):
    source = None

    class Failing:
        identity = {"uuid": "fixture"}

        def __init__(self, _index):
            nonlocal source
            source = self
            self.closed = False

        def sample(self):
            raise RuntimeError("query failed")

        def close(self):
            self.closed = True

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", Failing)
    collector = TelemetryCollector("nvml", tmp_path / "samples.jsonl", 1)
    collector.start()
    wait_samples(collector, 3)
    result = collector.stop()
    assert result["status"] == "ERROR" and result["error_count"] == 3
    assert result["samples"] == 3 and not collector.thread.is_alive() and source.closed
    assert len(result["errors"]) <= 20


def test_intermittent_and_unsupported_metric_remain_explicit(tmp_path, monkeypatch):
    class Partial:
        identity = {"uuid": "fixture"}

        def __init__(self, _index):
            self.calls = 0

        def sample(self):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("temporary")
            return {"power_mw": None, "errors": {"power_mw": 3}}

        def close(self):
            pass

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", Partial)
    path = tmp_path / "samples.jsonl"
    collector = TelemetryCollector("nvml", path, 1)
    collector.start()
    wait_samples(collector, 4)
    result = collector.stop()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert result["status"] == "ERROR" and result["error_count"] == 1
    assert result["metric_error_count"] >= 2
    assert any(row.get("power_mw") is None and row.get("errors", {}).get("power_mw") == 3 for row in rows)
    assert not collector.thread.is_alive()


def test_missing_gpu_and_partial_startup_cleanup(tmp_path, monkeypatch):
    class Missing:
        def __init__(self, _index):
            raise RuntimeError("GPU_MISSING")

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", Missing)
    collector = TelemetryCollector("nvml", tmp_path / "absent.jsonl", 100)
    collector.start()
    assert collector.stop()["status"] == "ERROR"

    class Source:
        def __init__(self, _index):
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", Source)
    monkeypatch.setattr("inferbisect.telemetry.threading.Thread.start", lambda _self: (_ for _ in ()).throw(RuntimeError("start failed")))
    collector = TelemetryCollector("nvml", tmp_path / "never.jsonl", 100)
    collector.start()
    assert collector.stop()["status"] == "ERROR"
    assert collector.source.closed


def test_writer_failure_and_sampler_cancellation(tmp_path, monkeypatch):
    class Source:
        def __init__(self, _index):
            self.closed = False

        def sample(self):
            return {"gpu_util_pct": 1, "errors": {}}

        def close(self):
            self.closed = True

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", Source)
    target = tmp_path / "fail.jsonl"
    original_open = Path.open

    def open_failure(path, *args, **kwargs):
        if path == target:
            raise PermissionError("controlled writer failure")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_failure)
    collector = TelemetryCollector("nvml", target, 100)
    collector.start()
    deadline = time.monotonic() + 2
    while collector.thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.005)
    result = collector.stop()
    assert result["status"] == "ERROR" and result["samples"] == 0
    assert collector.source.closed and not collector.thread.is_alive()


def test_streaming_does_not_accumulate_samples(tmp_path, monkeypatch):
    class Source:
        def __init__(self, _index):
            pass

        def sample(self):
            return {"gpu_util_pct": 2, "errors": {}}

        def close(self):
            pass

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", Source)
    collector = TelemetryCollector("nvml", tmp_path / "many.jsonl", 1)
    collector.start()
    wait_samples(collector, 50)
    result = collector.stop()
    assert result["status"] == "OK" and result["samples"] >= 50
    assert len(result["errors"]) == 0 and not hasattr(collector, "rows")
    assert len((tmp_path / "many.jsonl").read_text().splitlines()) == result["samples"]
