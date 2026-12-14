"""Manifest validation: declarations never imply publisher verification."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

HEX = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
VERSION = "1.0.0"


class ManifestError(ValueError):
    pass


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ManifestError(f"DUPLICATE_KEY: {key}")
        out[key] = value
    return out


def _obj(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ManifestError(f"FIELD_TYPE: {name} must be object")
    return value


def _str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ManifestError(f"FIELD_TYPE: {name} must be nonempty string")
    return value


def _hash(value: Any, name: str) -> str:
    value = _str(value, name)
    if not HEX.fullmatch(value):
        raise ManifestError(f"INVALID_DIGEST: {name}")
    return value


def _rel(value: Any, name: str) -> str:
    value = _str(value, name)
    p = Path(value)
    if (
        p.is_absolute()
        or re.match(r"^[a-zA-Z]:", value)
        or ":" in value
        or "\\" in value
        or any(part in ("..", ".") for part in value.split("/"))
        or value.startswith("/")
        or "//" in value
    ):
        raise ManifestError(f"UNSAFE_PATH: {name}")
    return value


def load(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            from .evidence import _finite
            data = json.load(handle, object_pairs_hook=_pairs)
            _finite(data)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"MANIFEST_READ: {exc}") from exc
    data = _obj(data, "root")
    if data.get("schema_version") != VERSION:
        raise ManifestError(
            f"UNSUPPORTED_SCHEMA: expected {VERSION}, got {data.get('schema_version')!r}"
        )
    source = _obj(data.get("source"), "source")
    url = _str(source.get("url"), "source.url")
    if not url.startswith("https://"):
        raise ManifestError("INVALID_URL: source.url must use https")
    _str(source.get("tag"), "source.tag")
    commit = _str(source.get("commit"), "source.commit")
    if not COMMIT.fullmatch(commit):
        raise ManifestError("INVALID_COMMIT: source.commit must be full 40 hex")
    runtime = _obj(data.get("runtime"), "runtime")
    _rel(runtime.get("executable"), "runtime.executable")
    if runtime.get("kind") not in ("server", "bench"):
        raise ManifestError("INVALID_RUNTIME_KIND: server or bench required")
    _hash(runtime.get("sha256"), "runtime.sha256")
    if "archive" in runtime:
        _rel(runtime["archive"], "runtime.archive")
        _hash(runtime.get("archive_sha256"), "runtime.archive_sha256")
    dlls = _obj(runtime.get("dlls"), "runtime.dlls")
    optional = _obj(runtime.get("optional_dlls", {}), "runtime.optional_dlls")
    if set(dlls) & set(optional):
        raise ManifestError("DUPLICATE_DLL: required and optional lists overlap")
    for group_name, group in (("dlls", dlls), ("optional_dlls", optional)):
        for name, digest in group.items():
            _rel(name, f"runtime.{group_name} key")
            if "/" in name:
                raise ManifestError("UNSAFE_PATH: DLL key must be filename")
            _hash(digest, f"runtime.{group_name}.{name}")
    build = _obj(runtime.get("build"), "runtime.build")
    if type(build.get("number")) is not int or build["number"] < 0:
        raise ManifestError("FIELD_TYPE: runtime.build.number")
    prefix = _str(build.get("commit"), "runtime.build.commit")
    if len(prefix) < 9 or not commit.startswith(prefix):
        raise ManifestError("INCONSISTENT_COMMIT: runtime build prefix")
    model = _obj(data.get("model"), "model")
    for name in ("repository", "revision", "license"):
        _str(model.get(name), f"model.{name}")
    _rel(model.get("path"), "model.path")
    _hash(model.get("sha256"), "model.sha256")
    expected = _obj(data.get("expected"), "expected")
    if expected.get("backend") not in ("cpu", "cuda"):
        raise ManifestError("INVALID_BACKEND: expected.backend")
    layers = expected.get("gpu_layers")
    if type(layers) is not int or layers < 0:
        raise ManifestError("FIELD_TYPE: expected.gpu_layers")
    if expected["backend"] == "cpu" and layers != 0:
        raise ManifestError("INCONSISTENT_CONFIG: CPU requires gpu_layers=0")
    if type(expected.get("full_offload")) is not bool:
        raise ManifestError("FIELD_TYPE: expected.full_offload")
    if "device_name" in expected:
        _str(expected["device_name"], "expected.device_name")
    if expected["backend"] == "cpu" and expected["full_offload"]:
        raise ManifestError("INCONSISTENT_CONFIG: CPU cannot require full offload")
    config = _obj(expected.get("config"), "expected.config")
    required_config = (
        ("threads", "context", "batch", "ubatch")
        if runtime["kind"] == "server"
        else ("threads", "batch", "ubatch")
    )
    for key in required_config:
        if type(config.get(key)) is not int or config[key] < 1:
            raise ManifestError(f"FIELD_TYPE: expected.config.{key}")
    if config["ubatch"] > config["batch"]:
        raise ManifestError("INCONSISTENT_CONFIG: ubatch > batch")
    return data
