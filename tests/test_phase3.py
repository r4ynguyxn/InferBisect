import hashlib
import json
import socket
import time

import pytest

from inferbisect.adapters import _read
from inferbisect.coordinator import Bundle, run_experiment
from inferbisect.experiment import ExperimentError, load_experiment, schedule
from inferbisect.probe import _owns_port
from inferbisect.telemetry import TelemetryCollector


def test_schedule_balanced_and_unique():
    rows = schedule(4)
    assert len(rows) == len({r["run_id"] for r in rows}) == 16
    assert ["".join(r["label"] for r in rows[i : i + 4]) for i in range(0, 16, 4)] == [
        "ABBA", "BAAB", "ABBA", "BAAB"
    ]
    assert len({r["block_id"] for r in rows}) == 4


def test_bundle_hashes_and_no_overwrite(tmp_path):
    output = tmp_path / "bundle"
    bundle = Bundle(output, tmp_path)
    bundle.write("runs/a.json", {"schema_version": "1.0.0", "value": 3})
    with pytest.raises(FileExistsError):
        bundle.write("runs/a.json", {"value": 4})
    manifest = bundle.finalize()
    entry = next(r for r in manifest["files"] if r["path"] == "runs/a.json")
    assert entry["sha256"] == hashlib.sha256((output / "runs/a.json").read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        Bundle(output, tmp_path)


def test_large_output_is_detected_without_losing_raw(tmp_path):
    path = tmp_path / "large.log"
    path.write_bytes(b"x" * 2_000_001)
    content, truncated = _read(path)
    assert truncated and len(content) == 2_000_000
    assert path.stat().st_size == 2_000_001


def test_unrelated_listener_is_not_accepted():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        assert not _owns_port(0, listener.getsockname()[1])


def test_telemetry_disabled_and_source_failure(tmp_path, monkeypatch):
    path = tmp_path / "telemetry.jsonl"
    collector = TelemetryCollector("disabled", path)
    collector.start()
    assert collector.stop()["status"] == "DISABLED"
    assert not path.exists()

    def fail(_index):
        raise RuntimeError("no device")

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", fail)
    collector = TelemetryCollector("nvml", path)
    collector.start()
    result = collector.stop()
    assert result["status"] == "ERROR" and result["samples"] == 0
    assert not path.exists()


def test_telemetry_sampler_stops(tmp_path, monkeypatch):
    class Source:
        identity = {"uuid": "test"}

        def __init__(self, _index):
            self.closed = False

        def sample(self):
            return {"power_mw": None, "errors": {"power": 3}}

        def close(self):
            self.closed = True

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", Source)
    collector = TelemetryCollector("nvml", tmp_path / "samples.jsonl", 100)
    collector.start()
    deadline = time.monotonic() + 2
    while collector.samples == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    result = collector.stop()
    assert result["status"] == "OK"
    assert not collector.thread.is_alive()
    assert collector.source.closed
    row = json.loads((tmp_path / "samples.jsonl").read_text().splitlines()[0])
    assert row["power_mw"] is None and row["errors"]["power"] == 3


def test_experiment_budget_preserves_incomplete_blocks(tmp_path, monkeypatch):
    spec = {"blocks": 2, "timeouts": {"experiment": 1}, "adapter": "bench",
            "telemetry": {"mode": "disabled"}}
    manifest = {"source": {"tag": "test"}}
    monkeypatch.setattr(
        "inferbisect.coordinator.load_experiment", lambda _config, _root: (spec, manifest, manifest)
    )
    clock = [10.0]
    monkeypatch.setattr("inferbisect.coordinator.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("inferbisect.coordinator._preflight", lambda *_: {"status": "VALID"})
    called = 0

    def adapter(*_args):
        nonlocal called
        called += 1
        clock[0] = 12.0
        raise RuntimeError("controlled")

    monkeypatch.setattr("inferbisect.coordinator.run_bench", adapter)
    result = run_experiment(tmp_path / "config", tmp_path, tmp_path / "out")
    assert result["status"] == "PARTIAL"
    assert result["failed_runs"] == 8 and result["complete_blocks"] == 0
    assert called == 1
    assert len(list((tmp_path / "out" / "runs").glob("*.json"))) == 8
    assert json.loads((tmp_path / "out" / "runs" / "b000-r1.json").read_text())[
        "reason"
    ] == "EXPERIMENT_BUDGET_EXHAUSTED"


def test_keyboard_interrupt_preserves_structured_partial_bundle(tmp_path, monkeypatch):
    spec = {"blocks": 1, "timeouts": {"experiment": 10}, "adapter": "bench",
            "telemetry": {"mode": "disabled"}}
    manifest = {"source": {"tag": "fixture"}}
    monkeypatch.setattr(
        "inferbisect.coordinator.load_experiment", lambda *_: (spec, manifest, manifest)
    )
    monkeypatch.setattr(
        "inferbisect.coordinator._preflight",
        lambda *_: {"status": "VALID", "artifact_hashes": {}},
    )

    def interrupted(_manifest, _root, _spec, raw, *_args):
        (raw / "b000-r0.partial.txt").write_text("partial raw evidence")
        raise KeyboardInterrupt

    monkeypatch.setattr("inferbisect.coordinator.run_bench", interrupted)
    output = tmp_path / "cancelled"
    result = run_experiment(tmp_path / "plan.json", tmp_path, output)
    assert result["status"] == "CANCELLED" and result["complete_blocks"] == 0
    assert json.loads((output / "runs" / "b000-r0.json").read_text())["state"] == "CANCELLED"
    assert (output / "raw" / "b000-r0.partial.txt").read_text() == "partial raw evidence"
    assert not list((output / "normalized").glob("*.json"))
    assert (output / "bundle_manifest.json").exists()


def test_load_experiment_rejects_incompatible_manifest(tmp_path, monkeypatch):
    plan = {
        "schema_version": "1.0.0", "adapter": "bench", "backend": "cuda", "blocks": 1,
        "internal_repetitions": 1, "warmup": "internal",
        "telemetry": {"mode": "disabled", "interval_ms": 500},
        "timeouts": {"startup": 1, "request": 1, "run": 1, "experiment": 2},
        "workload": {"prompt_tokens": 1, "generation_tokens": 1, "threads": 1,
                     "batch": 1, "ubatch": 1, "gpu_layers": 1},
        "baseline_manifest": "experiments/a.json", "candidate_manifest": "experiments/b.json",
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    manifest = {"runtime": {"kind": "bench"}, "model": {"sha256": "a"},
                "expected": {"backend": "cpu", "gpu_layers": 1, "config": {}}}
    monkeypatch.setattr("inferbisect.experiment.load", lambda _path: manifest)
    with pytest.raises(ExperimentError, match="BACKEND_MANIFEST_MISMATCH"):
        load_experiment(path, tmp_path)
