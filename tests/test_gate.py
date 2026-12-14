import hashlib

import pytest
from test_manifest import make_manifest

from inferbisect.gate import evaluate, verdict
from inferbisect.manifest import load


def fixture_case(tmp_path):
    manifest = load(make_manifest(tmp_path))
    for name, content in (
        ("runtime/server.exe", b"exe"),
        ("runtime/ggml.dll", b"dll"),
        ("models/test.gguf", b"model"),
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        if name.endswith(".exe"):
            manifest["runtime"]["sha256"] = digest
        elif name.endswith(".dll"):
            manifest["runtime"]["dlls"]["ggml.dll"] = digest
        else:
            manifest["model"]["sha256"] = digest
    return manifest


def fake_probe(
    tmp_path,
    *,
    backend="cpu",
    build=1,
    commit="a" * 9,
    offload=None,
    modules_ok=True,
    config_threads=2,
):
    dll = str((tmp_path / "runtime/ggml.dll").resolve())
    exe = str((tmp_path / "runtime/server.exe").resolve())
    module_list = [dll, exe]
    if backend == "cuda":
        module_list.append(str((tmp_path / "runtime/ggml-cuda.dll").resolve()))
    return {
        "status": "VALID",
        "reason": None,
        "response": {"tokens_predicted": 2, "timings_present": True},
        "build": {"number": build, "commit": commit, "source": "props.build_info"},
        "offload": offload or {"observed_layers": 0, "total_layers": 25},
        "props": {"model_path": str((tmp_path / "models/test.gguf").resolve())},
        "modules": {"status": "VALID", "modules": module_list}
        if modules_ok
        else {"status": "UNTESTABLE", "reason": "MODULE_ENUMERATION_UNAVAILABLE"},
        "device_log": {"cpu": backend == "cpu", "cuda": backend == "cuda"},
        "observed_config": {"threads": config_threads, "context": 128, "batch": 64, "ubatch": 32},
        "raw": {"stdout": "", "stderr": ""},
    }


def test_valid_fixture(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    monkeypatch.setattr("inferbisect.gate.probe_server", lambda *a, **k: fake_probe(tmp_path))
    assert evaluate(manifest, tmp_path)["status"] == "VALID"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"build": 2}, "BUILD_IDENTITY_MISMATCH"),
        ({"commit": "b" * 9}, "BUILD_IDENTITY_MISMATCH"),
        ({"config_threads": 3}, "CONFIG_MISMATCH"),
    ],
)
def test_invalid_fixture(tmp_path, monkeypatch, change, reason):
    manifest = fixture_case(tmp_path)
    monkeypatch.setattr(
        "inferbisect.gate.probe_server", lambda *a, **k: fake_probe(tmp_path, **change)
    )
    result = evaluate(manifest, tmp_path)
    assert result["status"] == "INVALID"
    assert reason in [c["reason"] for c in result["checks"]]


def test_unavailable_evidence_is_not_valid(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    monkeypatch.setattr(
        "inferbisect.gate.probe_server", lambda *a, **k: fake_probe(tmp_path, modules_ok=False)
    )
    assert evaluate(manifest, tmp_path)["status"] == "UNTESTABLE"


def test_invalid_precedes_untestable(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    monkeypatch.setattr(
        "inferbisect.gate.probe_server",
        lambda *a, **k: fake_probe(tmp_path, modules_ok=False, build=2),
    )
    result = evaluate(manifest, tmp_path)
    assert result["status"] == "INVALID"
    assert {c["status"] for c in result["checks"]} >= {"INVALID", "UNTESTABLE"}


def test_no_probe_is_untestable(tmp_path):
    assert evaluate(fixture_case(tmp_path), tmp_path, do_probe=False)["status"] == "UNTESTABLE"


def test_cuda_fallback_fixture(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    manifest["expected"]["backend"] = "cuda"
    manifest["expected"]["gpu_layers"] = 1
    monkeypatch.setattr("inferbisect.gate.probe_server", lambda *a, **k: fake_probe(tmp_path))
    result = evaluate(manifest, tmp_path)
    assert result["status"] == "INVALID"
    assert "BACKEND_FALLBACK" in [c["reason"] for c in result["checks"]]


def test_verdict_precedence():
    checks = [{"status": "UNTESTABLE"}, {"status": "INVALID"}]
    assert verdict(checks) == "INVALID"


def test_cuda_observed_fixture(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    manifest["expected"].update(backend="cuda", gpu_layers=99, full_offload=True)
    monkeypatch.setattr(
        "inferbisect.gate.probe_server",
        lambda *a, **k: fake_probe(
            tmp_path,
            backend="cuda",
            offload={"observed_layers": 25, "total_layers": 25},
        ),
    )
    assert evaluate(manifest, tmp_path)["status"] == "VALID"


def test_incomplete_offload_fixture(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    manifest["expected"].update(backend="cuda", gpu_layers=99, full_offload=True)
    monkeypatch.setattr(
        "inferbisect.gate.probe_server",
        lambda *a, **k: fake_probe(
            tmp_path,
            backend="cuda",
            offload={"observed_layers": 1, "total_layers": 25},
        ),
    )
    result = evaluate(manifest, tmp_path)
    assert result["status"] == "INVALID"
    assert "INCOMPLETE_OFFLOAD" in [c["reason"] for c in result["checks"]]


def test_ambiguous_commit_fixture(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    monkeypatch.setattr(
        "inferbisect.gate.probe_server",
        lambda *a, **k: fake_probe(tmp_path, commit="a" * 8),
    )
    result = evaluate(manifest, tmp_path)
    assert result["status"] == "UNTESTABLE"
    assert "AMBIGUOUS_COMMIT_PREFIX" in [c["reason"] for c in result["checks"]]


def test_missing_token_evidence_fixture(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    probe = fake_probe(tmp_path)
    probe["response"] = {"tokens_predicted": 0, "timings_present": False}
    monkeypatch.setattr("inferbisect.gate.probe_server", lambda *a, **k: probe)
    result = evaluate(manifest, tmp_path)
    assert result["status"] == "UNTESTABLE"
    assert "INFERENCE_EVIDENCE_UNAVAILABLE" in [c["reason"] for c in result["checks"]]


def test_unexpected_runtime_module_path_fixture(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    probe = fake_probe(tmp_path)
    probe["modules"]["modules"].append(str(tmp_path.parent / "other/ggml-rpc.dll"))
    monkeypatch.setattr("inferbisect.gate.probe_server", lambda *a, **k: probe)
    result = evaluate(manifest, tmp_path)
    assert result["status"] == "INVALID"
    assert "UNEXPECTED_RUNTIME_MODULE_PATH" in [c["reason"] for c in result["checks"]]


def test_optional_dll_hashed_without_required_load(tmp_path, monkeypatch):
    manifest = fixture_case(tmp_path)
    optional = tmp_path / "runtime/ggml-cpu-haswell.dll"
    optional.write_bytes(b"optional")
    manifest["runtime"]["optional_dlls"] = {
        optional.name: hashlib.sha256(optional.read_bytes()).hexdigest()
    }
    monkeypatch.setattr("inferbisect.gate.probe_server", lambda *a, **k: fake_probe(tmp_path))
    result = evaluate(manifest, tmp_path)
    assert result["status"] == "VALID"
    assert any(c["id"] == "artifact.optional_dlls.ggml-cpu-haswell.dll" for c in result["checks"])
