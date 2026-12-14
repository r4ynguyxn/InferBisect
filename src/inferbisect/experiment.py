"""Versioned execution plans and deterministic sequential schedules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .evidence import _json
from .manifest import load


class ExperimentError(ValueError):
    pass


def load_experiment(
    path: Path, root: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    try:
        spec = _json(path)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ExperimentError(f"EXPERIMENT_READ: {exc}") from exc
    if not isinstance(spec, dict) or spec.get("schema_version") != "1.0.0":
        raise ExperimentError("UNSUPPORTED_EXPERIMENT_SCHEMA")
    if spec.get("adapter") not in ("server", "bench"):
        raise ExperimentError("INVALID_ADAPTER")
    if type(spec.get("blocks")) is not int or not 1 <= spec["blocks"] <= 6:
        raise ExperimentError("INVALID_BLOCK_BUDGET: 1..6")
    if spec.get("comparison_kind", "version") not in ("version", "aa", "intervention"):
        raise ExperimentError("INVALID_COMPARISON_KIND")
    if (
        type(spec.get("internal_repetitions")) is not int
        or not 1 <= spec["internal_repetitions"] <= 5
    ):
        raise ExperimentError("INVALID_REPETITIONS: 1..5")
    if spec.get("warmup") not in ("internal", "none"):
        raise ExperimentError("INVALID_WARMUP")
    telemetry = spec.get("telemetry")
    if not isinstance(telemetry, dict) or telemetry.get("mode") not in ("disabled", "nvml"):
        raise ExperimentError("INVALID_TELEMETRY_MODE")
    if type(telemetry.get("interval_ms")) is not int or not 100 <= telemetry["interval_ms"] <= 1000:
        raise ExperimentError("INVALID_TELEMETRY_INTERVAL")
    timeouts = spec.get("timeouts")
    if not isinstance(timeouts, dict):
        raise ExperimentError("INVALID_TIMEOUTS")
    for key in ("startup", "request", "run", "experiment"):
        value = timeouts.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0 or value > 900:
            raise ExperimentError(f"INVALID_TIMEOUT: {key}")
    if float(timeouts["experiment"]) < float(timeouts["run"]):
        raise ExperimentError("INCONSISTENT_TIMEOUT_BUDGET")
    workload = spec.get("workload")
    if not isinstance(workload, dict):
        raise ExperimentError("INVALID_WORKLOAD")
    for key in ("prompt_tokens", "generation_tokens", "threads", "batch", "ubatch"):
        value = workload.get(key)
        if type(value) is not int or not 1 <= value <= 1024:
            raise ExperimentError(f"INVALID_WORKLOAD_FIELD: {key}")
    if workload["ubatch"] > workload["batch"]:
        raise ExperimentError("INCONSISTENT_WORKLOAD_BATCH")
    candidate_workload = spec.get("candidate_workload", workload)
    if spec.get("comparison_kind") == "intervention":
        if not isinstance(candidate_workload, dict) or not isinstance(spec.get("intentional_difference"), dict):
            raise ExperimentError("UNDECLARED_INTERVENTION")
        if set(candidate_workload)!=set(workload):
            raise ExperimentError("INTERVENTION_KEYS_MISMATCH")
        changed = {key for key in workload if workload.get(key) != candidate_workload.get(key)}
        if changed != set(spec["intentional_difference"]) or changed != {"threads"}:
            raise ExperimentError("UNSUPPORTED_INTERVENTION_FIELDS")
        if any(spec["intentional_difference"][key] != [workload[key], candidate_workload[key]]
               for key in changed):
            raise ExperimentError("INTERVENTION_VALUES_MISMATCH")
        if type(candidate_workload.get("threads")) is not int or not 1 <= candidate_workload["threads"] <= 1024:
            raise ExperimentError("INVALID_INTERVENTION_THREADS")
    elif candidate_workload != workload:
        raise ExperimentError("UNDECLARED_WORKLOAD_DIFFERENCE")
    if spec["adapter"] == "server":
        value = workload.get("context")
        if type(value) is not int or not 128 <= value <= 4096:
            raise ExperimentError("INVALID_CONTEXT")
        if spec["internal_repetitions"] != 1:
            raise ExperimentError("SERVER_REPETITIONS_MUST_BE_ONE")
    for label in ("baseline_manifest", "candidate_manifest"):
        value = spec.get(label)
        if (
            not isinstance(value, str)
            or not value.startswith("experiments/")
            or "\\" in value
            or ".." in Path(value).parts
        ):
            raise ExperimentError(f"UNSAFE_MANIFEST_PATH: {label}")
    from .integrity import resolve_inside
    a = load(resolve_inside(root, spec["baseline_manifest"]))
    b = load(resolve_inside(root, spec["candidate_manifest"]))
    for manifest, arm_workload in ((a, workload), (b, candidate_workload)):
        if manifest["runtime"]["kind"] != spec["adapter"]:
            raise ExperimentError("ADAPTER_RUNTIME_MISMATCH")
        expected = manifest["expected"]
        if expected["backend"] != spec.get("backend"):
            raise ExperimentError("BACKEND_MANIFEST_MISMATCH")
        if any(expected["config"].get(key) != arm_workload.get(key) for key in expected["config"]):
            raise ExperimentError("WORKLOAD_MANIFEST_MISMATCH")
        if expected["gpu_layers"] != arm_workload.get("gpu_layers"):
            raise ExperimentError("OFFLOAD_MANIFEST_MISMATCH")
    if a["model"]["sha256"] != b["model"]["sha256"]:
        raise ExperimentError("MODEL_MISMATCH")
    if a["expected"]["backend"] != b["expected"]["backend"]:
        raise ExperimentError("BACKEND_MISMATCH")
    kind = spec.get("comparison_kind")
    if kind in ("aa", "intervention") and a["runtime"]["sha256"] != b["runtime"]["sha256"]:
        raise ExperimentError("SAME_RUNTIME_REQUIRED")
    if kind == "version" and a["source"]["commit"] == b["source"]["commit"]:
        raise ExperimentError("DISTINCT_VERSION_REQUIRED")
    return spec, a, b


def schedule(blocks: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in range(blocks):
        order = "ABBA" if block % 2 == 0 else "BAAB"
        for index, label in enumerate(order):
            rows.append(
                {
                    "block_id": f"block-{block:03d}",
                    "run_id": f"b{block:03d}-r{index}",
                    "label": label,
                    "order_index": len(rows),
                    "state": "PLANNED",
                }
            )
    return rows
