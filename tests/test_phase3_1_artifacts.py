import os
from pathlib import Path

import pytest
from test_gate import fake_probe, fixture_case

from inferbisect.coordinator import run_experiment
from inferbisect.integrity import inspect_file


@pytest.mark.parametrize(
    ("target", "mutation"),
    [
        ("models/test.gguf", "different_same_size"),
        ("runtime/server.exe", "different_same_size"),
        ("runtime/ggml.dll", "different_same_size"),
        ("models/test.gguf", "same_content_new_file"),
        ("models/test.gguf", "missing"),
        ("models/test.gguf", "inaccessible"),
    ],
)
def test_post_check_rejects_artifact_change(tmp_path, monkeypatch, target, mutation):
    manifest = fixture_case(tmp_path)
    spec = {"blocks": 1, "adapter": "bench", "timeouts": {"experiment": 30},
            "telemetry": {"mode": "disabled"}}
    monkeypatch.setattr(
        "inferbisect.coordinator.load_experiment", lambda _config, _root: (spec, manifest, manifest)
    )
    path = tmp_path / target
    changed = [False]
    original_inspect = inspect_file

    def inspect(p, digest):
        if mutation == "inaccessible" and changed[0] and p == path:
            return {"status": "UNTESTABLE", "reason": "ACCESS_DENIED"}
        return original_inspect(p, digest)

    monkeypatch.setattr("inferbisect.gate.inspect_file", inspect)

    def adapter(*_args):
        if not changed[0]:
            if mutation == "different_same_size":
                old = path.read_bytes()
                path.write_bytes(b"X" * len(old))
            elif mutation == "same_content_new_file":
                replacement = path.with_name("replacement.tmp")
                replacement.write_bytes(path.read_bytes())
                os.replace(replacement, path)
            elif mutation == "missing":
                path.unlink()
            changed[0] = True
        return {"probe": fake_probe(tmp_path), "reason": None, "status": "VALID",
                "metrics": {"generation_tps": {"value": 1}}}

    monkeypatch.setattr("inferbisect.coordinator.run_bench", adapter)
    output = tmp_path / "evidence"
    result = run_experiment(Path("unused"), tmp_path, output)
    assert result["status"] == "PARTIAL" and result["complete_blocks"] == 0
    assert not (output / "normalized" / "b000-r0.json").exists()
    post = (output / "identity" / "b000-r0.post.json").read_text()
    assert "ARTIFACT_CHANGED_DURING_RUN" in post
    if mutation == "same_content_new_file":
        assert original_inspect(path, manifest["model"]["sha256"])["status"] == "VALID"
