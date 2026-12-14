import json
from pathlib import Path

import pytest

from inferbisect.manifest import ManifestError, load


def make_manifest(tmp_path: Path) -> Path:
    commit = "a" * 40
    data = {
        "schema_version": "1.0.0",
        "source": {"url": "https://example.org/release", "tag": "b1", "commit": commit},
        "runtime": {
            "kind": "server",
            "executable": "runtime/server.exe",
            "sha256": "0" * 64,
            "dlls": {"ggml.dll": "1" * 64},
            "build": {"number": 1, "commit": "a" * 9},
        },
        "model": {
            "repository": "test/model",
            "revision": "rev",
            "path": "models/test.gguf",
            "sha256": "2" * 64,
            "license": "MIT",
        },
        "expected": {
            "backend": "cpu",
            "gpu_layers": 0,
            "full_offload": False,
            "config": {"threads": 2, "context": 128, "batch": 64, "ubatch": 32},
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_valid_manifest(tmp_path):
    assert load(make_manifest(tmp_path))["source"]["tag"] == "b1"


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("schema_version", "2.0.0", "UNSUPPORTED_SCHEMA"),
        ("source", None, "FIELD_TYPE"),
        ("runtime.sha256", "bad", "INVALID_DIGEST"),
        ("runtime.executable", "../escape.exe", "UNSAFE_PATH"),
        ("expected.backend", "metal", "INVALID_BACKEND"),
        ("expected.config.ubatch", 128, "INCONSISTENT_CONFIG"),
    ],
)
def test_rejected_manifest(tmp_path, field, value, code):
    path = make_manifest(tmp_path)
    data = json.loads(path.read_text())
    target = data
    keys = field.split(".")
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ManifestError, match=code):
        load(path)


def test_duplicate_key(tmp_path):
    path = tmp_path / "dup.json"
    path.write_text('{"schema_version":"1.0.0","schema_version":"1.0.0"}')
    with pytest.raises(ManifestError, match="DUPLICATE_KEY"):
        load(path)
