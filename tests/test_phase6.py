import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from inferbisect.comparison import _matching_aa, compare_bundle
from inferbisect.evidence import EvidenceError, load_bundle
from inferbisect.experiment import ExperimentError, load_experiment
from inferbisect.statistics_engine import (
    paired_log_interval,
    regression_scale,
    verdict_from_interval,
)

pytestmark = pytest.mark.usefixtures("sandbox")
AA = Path("evidence/synthetic/fresh_cpu_aa")
AB = AA.parent / "fresh_cpu_ab"
POL = Path("experiments/synthetic/comparison_policy_bench.json")


def replace(root, name, mutate):
    path = root / name
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))
    index = root / "bundle_manifest.json"
    entries = json.loads(index.read_text())
    entry = next(e for e in entries["files"] if e["path"] == name)
    entry.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    index.write_text(json.dumps(entries))


@pytest.mark.parametrize(
    "name,mutation",
    [
        (
            "identity/b000-r0.pre.json",
            lambda d: d["artifact_hashes"]["model"].update(observed_sha256="0" * 64),
        ),
        ("identity/b000-r0.post.json", lambda d: d["probe"]["build"].update(number=1)),
        ("schedule.json", lambda d: d.update(schema_version="99")),
        ("normalized/b000-r0.json", lambda d: d.update(schema_version="99")),
        ("raw/b000-r0.stdout.json", lambda d: d[0].update(build_commit="")),
        ("runs/b000-r0.json", lambda d: d.update(telemetry=None)),
        ("experiment.json", lambda d: d["spec"].update(warmup="bad")),
    ],
)
def test_rehashed(tmp_path, name, mutation):
    copy = tmp_path / "bundle"
    shutil.copytree(AA, copy)
    replace(copy, name, mutation)
    with pytest.raises(EvidenceError):
        load_bundle(copy)


def test_invalid_reference_never_authorizes_good(tmp_path):
    copy = tmp_path / "false_aa"
    shutil.copytree(AB, copy)
    replace(copy, "experiment.json", lambda d: d["spec"].update(comparison_kind="aa"))
    result = compare_bundle(AB, POL, tmp_path / "out", aa_bundle=copy)
    assert result["verdict"] in ("INVALID", "INCONCLUSIVE")


def test_aa_match(tmp_path):
    a, b = load_bundle(AB), load_bundle(AA)
    b["environment"]["cpu_model"] = "different"
    assert _matching_aa(a, b, "bench.generation_tps")
    with pytest.raises(ValueError):
        compare_bundle(tmp_path / "missing", POL, tmp_path / "missing" / "out")


def test_threshold_roundoff():
    import math

    r = regression_scale(paired_log_interval([math.log(0.9)] * 6, 0.95), "bench.generation_tps")
    assert verdict_from_interval(r, 0.1) == "INCONCLUSIVE"


@pytest.mark.parametrize("duplicate", [True, False])
def test_config_input(tmp_path, duplicate):
    data = (Path("experiments/synthetic/fresh_cpu_aa.json")).read_text(encoding="utf-8-sig")
    data = (
        data.replace("{", '{"blocks": 1,', 1)
        if duplicate
        else data.replace('"run": 30', '"run": NaN')
    )
    p = tmp_path / "plan"
    p.write_text(data)
    with pytest.raises(ExperimentError):
        load_experiment(p, Path.cwd())


def test_unsupported(monkeypatch, tmp_path):
    from inferbisect.lifecycle import ManagedProcess

    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(OSError, match="WINDOWS_JOB_UNSUPPORTED"):
        ManagedProcess.start([], tmp_path, {}, None, None)


def test_close_on_wait_error(monkeypatch):
    from inferbisect.lifecycle import ManagedProcess

    job = ManagedProcess(1, 2, 3)
    closed = []

    def fail():
        raise OSError("controlled poll failure")

    monkeypatch.setattr(job, "poll", fail)
    monkeypatch.setattr(job, "close", lambda: closed.append(1))
    with pytest.raises(OSError):
        job.stop()
    assert closed == [1]


def test_probe_exception_cleanup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import psutil

    from inferbisect import probe

    closed = []
    proc = SimpleNamespace(pid=1, stop=lambda: closed.append(1))
    monkeypatch.setattr(probe.ManagedProcess, "start", lambda *args: proc)

    def failed(pid):
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(psutil, "Process", failed)
    with pytest.raises(psutil.NoSuchProcess):
        probe.probe_bench(
            tmp_path / "x.exe", tmp_path / "m", "cpu", dict(threads=1, batch=1, ubatch=1), 0
        )
    assert closed == [1]


def test_redirect_and_response_limit(monkeypatch):
    import io
    from types import SimpleNamespace

    from inferbisect import probe

    assert (
        probe._LocalOnly().redirect_request(None, None, 302, "", {}, "https://example.org") is None
    )
    monkeypatch.setattr(
        probe.urllib.request,
        "build_opener",
        lambda *a: SimpleNamespace(open=lambda *a, **k: io.BytesIO(b" " * 2000001)),
    )
    with pytest.raises(ValueError, match="RESPONSE_SIZE_LIMIT"):
        probe._http("http://127.0.0.1/health", "fixture", None, 1)


def test_nested_output(tmp_path):
    with pytest.raises(ValueError, match="OUTPUT_INSIDE_INPUT"):
        compare_bundle(tmp_path / "evidence", POL, tmp_path / "evidence" / "out")
    assert not (tmp_path / "evidence").exists()


def test_aa_reference_with_different_runtime():
    a, b = load_bundle(AB), load_bundle(AB)
    b["experiment"]["spec"]["comparison_kind"] = "aa"
    assert "AA_INVALID_OR_INCOMPLETE" in _matching_aa(a, b, "bench.generation_tps")


def test_platform_cli(monkeypatch):
    from inferbisect.cli import main

    monkeypatch.setattr(sys, "platform", "linux")
    assert main(["validate", "--config", "unused"]) == 21
