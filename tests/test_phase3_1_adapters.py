import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import psutil
import pytest

import inferbisect.adapters as adapters
from inferbisect.gate import evaluate
from inferbisect.lifecycle import ManagedProcess
from inferbisect.probe import _port

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows managed process fixture")
FIXTURES = Path(__file__).parent / "fixtures"


def wait_for(path: Path, seconds: float = 3) -> None:
    deadline = time.monotonic() + seconds
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert path.exists(), path


def wait_gone(pid: int) -> None:
    deadline = time.monotonic() + 3
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not psutil.pid_exists(pid)


def case(tmp_path: Path, kind: str):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"controlled-model")
    manifest = {
        "source": {"tag": "b10428", "commit": "885c5bbe8" + "0" * 31},
        "runtime": {"kind": kind, "executable": "runtime/fake.exe", "sha256": "0" * 64,
                    "dlls": {}, "build": {"number": 10428, "commit": "885c5bbe8"}},
        "model": {"path": "model.gguf", "sha256": hashlib.sha256(model.read_bytes()).hexdigest()},
        "expected": {"backend": "cpu", "gpu_layers": 0, "full_offload": False,
                     "config": {"threads": 8, "batch": 64, "ubatch": 64}},
    }
    workload = {"prompt_tokens": 8, "generation_tokens": 8, "threads": 8,
                "batch": 64, "ubatch": 64, "gpu_layers": 0}
    if kind == "server":
        workload["context"] = 256
        manifest["expected"]["config"]["context"] = 256
    spec = {"workload": workload, "internal_repetitions": 1, "warmup": "internal",
            "timeouts": {"startup": 1.5, "request": 0.2, "run": 2},
            "telemetry": {"interval_ms": 100}}
    raw = tmp_path / "evidence" / "raw"
    raw.mkdir(parents=True)
    return manifest, model, spec, raw


def replace_launcher(monkeypatch, model: Path, mode: str, state: Path, kind: str):
    original_start = ManagedProcess.start
    original_resolve = adapters.resolve_inside

    def resolve(root, relative):
        if relative == "runtime/fake.exe":
            return Path(psutil.Process().exe())
        return original_resolve(root, relative)

    def start(args, _cwd, env, stdout, stderr):
        fixture = FIXTURES / ("controlled_server.py" if kind == "server" else "controlled_bench.py")
        python_image = psutil.Process().exe()
        if kind == "server":
            port = args[args.index("--port") + 1]
            command = [python_image, str(fixture), mode, port, str(model), str(state),
                       "b10428-885c5bbe8"]
        else:
            command = [python_image, str(fixture), mode, str(model)]
        return original_start(command, Path(python_image).parent, env, stdout, stderr)

    monkeypatch.setattr(adapters, "resolve_inside", resolve)
    monkeypatch.setattr(adapters.ManagedProcess, "start", staticmethod(start))


@pytest.mark.parametrize(
    ("mode", "reason"),
    [("never_ready", "READINESS_TIMEOUT"), ("exit_early", "STARTUP_FAILURE"),
     ("health_hang", "READINESS_TIMEOUT"), ("completion_hang", "REQUEST_TIMEOUT"),
     ("writer", "READINESS_TIMEOUT")],
)
def test_server_failure_paths(tmp_path, monkeypatch, mode, reason):
    manifest, model, spec, raw = case(tmp_path, "server")
    state = tmp_path / "state"
    replace_launcher(monkeypatch, model, mode, state, "server")
    started = time.monotonic()
    result = adapters.run_server(manifest, tmp_path, spec, raw, "run", "disabled")
    elapsed = time.monotonic() - started
    assert result["reason"] == reason and result["status"] != "VALID", (mode, result)
    assert elapsed < 3
    assert result["cleanup"] == "EXITED"
    assert (raw / "run.stderr.txt").exists()
    assert not (raw.parent / "normalized").exists()
    if mode != "exit_early":
        wait_for(state / "child.pid")
        wait_for(state / "grandchild.pid")
        wait_gone(int((state / "child.pid").read_text()))
        wait_gone(int((state / "grandchild.pid").read_text()))
    if mode == "writer":
        assert "controlled output" in (raw / "run.stderr.txt").read_text()


def test_interrupt_during_request_cleans_tree(tmp_path, monkeypatch):
    manifest, model, spec, raw = case(tmp_path, "server")
    state = tmp_path / "state"
    replace_launcher(monkeypatch, model, "completion_hang", state, "server")
    original_http = adapters._http

    def interrupted(url, key, payload, timeout):
        if payload is not None:
            try:
                original_http(url, key, payload, timeout)
            except TimeoutError:
                raise KeyboardInterrupt from None
        return original_http(url, key, payload, timeout)

    monkeypatch.setattr(adapters, "_http", interrupted)
    with pytest.raises(KeyboardInterrupt):
        adapters.run_server(manifest, tmp_path, spec, raw, "run", "disabled")
    wait_for(state / "grandchild.pid")
    wait_gone(int((state / "grandchild.pid").read_text()))
    assert (raw / "run.stderr.txt").exists()


@pytest.mark.parametrize("race", [False, True])
def test_unrelated_listener_never_receives_benchmark(tmp_path, monkeypatch, race):
    manifest, model, spec, raw = case(tmp_path, "server")
    owned_state = tmp_path / "owned"
    unrelated_state = tmp_path / "unrelated"
    replace_launcher(monkeypatch, model, "normal", owned_state, "server")
    port = _port()
    unrelated = None
    requests_before = 0

    def launch_unrelated():
        nonlocal unrelated, requests_before
        unrelated = subprocess.Popen(
            [psutil.Process().exe(), str(FIXTURES / "controlled_server.py"), "unrelated",
             str(port), str(model), str(unrelated_state), "b10428-885c5bbe8"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        wait_for(unrelated_state / "listening.txt")
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
            assert json.load(response)["status"] == "ok"
        with urlopen(f"http://127.0.0.1:{port}/props", timeout=1) as response:
            assert json.load(response)["build_info"] == "b10428-885c5bbe8"
        requests_before = len((unrelated_state / "requests.txt").read_text().splitlines())

    if not race:
        launch_unrelated()

    def selected_port():
        if race:
            launch_unrelated()
        return port

    monkeypatch.setattr(adapters, "_port", selected_port)
    try:
        result = adapters.run_server(manifest, tmp_path, spec, raw, "run", "disabled")
        assert result["status"] != "VALID"
        assert result["reason"] in ("PORT_CONFLICT", "STARTUP_FAILURE")
        assert result["cleanup"] == "EXITED"
        assert unrelated.poll() is None
        requests = unrelated_state / "requests.txt"
        assert len(requests.read_text().splitlines()) == requests_before
    finally:
        if unrelated is not None:
            unrelated.terminate()
            unrelated.wait(timeout=3)


@pytest.mark.parametrize(
    "mode", ["invalid_json", "truncated_json", "schema", "missing", "duplicate",
             "nan", "infinity", "negative", "tokens", "conflicting_build", "config"],
)
def test_bench_malformed_output_rejected_and_preserved(tmp_path, monkeypatch, mode):
    manifest, model, spec, raw = case(tmp_path, "bench")
    replace_launcher(monkeypatch, model, mode, tmp_path / "state", "bench")
    result = adapters.run_bench(manifest, tmp_path, spec, raw, "run", "disabled")
    assert result["status"] == "INVALID", (mode, result)
    assert result["reason"].startswith("BENCH_OUTPUT_INVALID")
    assert result["metrics"] == {}
    assert (raw / "run.stdout.json").stat().st_size > 0
    assert result["cleanup"] == "EXITED"


def test_bench_wrong_build_rejected_by_actual_run_gate(tmp_path, monkeypatch):
    manifest, model, spec, raw = case(tmp_path, "bench")
    replace_launcher(monkeypatch, model, "build", tmp_path / "state", "bench")
    result = adapters.run_bench(manifest, tmp_path, spec, raw, "run", "disabled")
    assert result["status"] == "VALID"
    monkeypatch.setattr("inferbisect.gate.resolve_inside", adapters.resolve_inside)
    monkeypatch.setattr(
        "inferbisect.gate.inspect_file",
        lambda path, digest: {"status": "VALID", "reason": "HASH_MATCH", "observed_sha256": digest},
    )
    verdict = evaluate(manifest, tmp_path, probe_result=result["probe"])
    assert verdict["status"] == "INVALID"
    assert any(c["reason"] == "BUILD_IDENTITY_MISMATCH" for c in verdict["checks"])


def test_port_ownership_rejects_creation_and_image_mismatch():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        from inferbisect.probe import _owns_port

        pid = psutil.Process().pid
        created = psutil.Process(pid).create_time()
        port = listener.getsockname()[1]
        image = Path(psutil.Process(pid).exe())
        assert _owns_port(pid, port, created, image)
        assert not _owns_port(pid, port, created - 10, image)
        assert not _owns_port(pid, port, created, image.with_name("other.exe"))


def test_bench_timeout_stops_sampler_and_process(tmp_path, monkeypatch):
    manifest, model, spec, raw = case(tmp_path, "bench")
    spec["timeouts"]["run"] = 0.35
    replace_launcher(monkeypatch, model, "hang", tmp_path / "state", "bench")

    class Source:
        identity = {"uuid": "fixture"}

        def __init__(self, _index):
            self.closed = False

        def sample(self):
            return {"gpu_util_pct": 1, "errors": {}}

        def close(self):
            self.closed = True

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", Source)
    result = adapters.run_bench(manifest, tmp_path, spec, raw, "run", "nvml")
    assert result["reason"] == "EXECUTION_TIMEOUT"
    assert result["status"] != "VALID" and result["metrics"] == {}
    assert result["cleanup"] == "EXITED"
    assert result["telemetry"]["samples"] >= 1
    wait_gone(result["pid"])


def test_pid_reuse_observation_is_not_replaced_by_old_valid_result(monkeypatch):
    previous = {"status": "VALID", "modules": ["previous"]}
    monkeypatch.setattr(
        adapters, "observe", lambda *_: {"status": "UNTESTABLE", "reason": "PID_REUSED"}
    )
    result = adapters._observe_union(1, 1.0, Path("fake.exe"), previous)
    assert result["reason"] == "PID_REUSED"


def test_requested_telemetry_failure_cannot_complete_benchmark(tmp_path, monkeypatch):
    manifest, model, spec, raw = case(tmp_path, "bench")
    replace_launcher(monkeypatch, model, "valid", tmp_path / "state", "bench")

    class Failing:
        def __init__(self, _index):
            pass

        def sample(self):
            raise RuntimeError("controlled NVML failure")

        def close(self):
            pass

    monkeypatch.setattr("inferbisect.telemetry.NvmlSource", Failing)
    result = adapters.run_bench(manifest, tmp_path, spec, raw, "run", "nvml")
    assert result["reason"] == "TELEMETRY_ERROR"
    assert result["status"] == result["probe"]["status"] == "UNTESTABLE"
    assert result["telemetry"]["status"] == "ERROR"
    assert (raw / "run.stdout.json").exists()


@pytest.mark.parametrize(
    ("mode", "reason"),
    [("no_offload", "OFFLOAD_UNAVAILABLE"), ("partial_offload", "INCOMPLETE_OFFLOAD")],
)
def test_cuda_offload_evidence_from_adapter_is_required(tmp_path, monkeypatch, mode, reason):
    manifest, model, spec, raw = case(tmp_path, "bench")
    manifest["expected"].update(backend="cuda", gpu_layers=99, full_offload=True)
    spec["workload"]["gpu_layers"] = 99
    replace_launcher(monkeypatch, model, mode, tmp_path / "state", "bench")
    result = adapters.run_bench(manifest, tmp_path, spec, raw, "run", "disabled")
    assert result["status"] == "VALID"
    monkeypatch.setattr("inferbisect.gate.resolve_inside", adapters.resolve_inside)
    monkeypatch.setattr(
        "inferbisect.gate.inspect_file",
        lambda path, digest: {"status": "VALID", "reason": "HASH_MATCH", "observed_sha256": digest},
    )
    verdict = evaluate(manifest, tmp_path, probe_result=result["probe"])
    assert verdict["status"] != "VALID"
    assert any(c["reason"] == reason for c in verdict["checks"])
