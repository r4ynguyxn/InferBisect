"""Identity gate: invalid evidence wins over unavailable evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .integrity import inspect_file, resolve_inside
from .probe import probe_bench, probe_server


def check(
    identifier: str, expected: Any, observed: Any, status: str, reason: str, source: str
) -> dict[str, Any]:
    return {
        "id": identifier,
        "expected": expected,
        "observed": observed,
        "status": status,
        "reason": reason,
        "source": source,
    }


def verdict(checks: list[dict[str, Any]]) -> str:
    if any(c["status"] == "INVALID" for c in checks):
        return "INVALID"
    if any(c["status"] == "UNTESTABLE" for c in checks):
        return "UNTESTABLE"
    return "VALID"


def evaluate(
    manifest: dict[str, Any],
    root: Path,
    do_probe: bool = True,
    override_layers: int | None = None,
    probe_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    paths: dict[str, Path] = {}
    runtime = manifest["runtime"]
    model = manifest["model"]
    artifacts: list[tuple[str, str, str]] = [
        ("executable", runtime["executable"], runtime["sha256"]),
        ("model", model["path"], model["sha256"]),
    ]
    if "archive" in runtime:
        artifacts.append(("archive", runtime["archive"], runtime["archive_sha256"]))
    exe_dir = Path(runtime["executable"]).parent
    for group_name in ("dlls", "optional_dlls"):
        for name, digest in runtime.get(group_name, {}).items():
            artifacts.append(
                (f"{group_name}.{name}", str(exe_dir / name).replace("\\", "/"), digest)
            )
    hashes: dict[str, Any] = {}
    for label, relative, digest in artifacts:
        try:
            path = resolve_inside(root, relative)
            paths[label] = path
            info = inspect_file(path, digest)
            hashes[label] = info
            checks.append(
                check(
                    f"artifact.{label}",
                    digest,
                    info.get("observed_sha256"),
                    info["status"],
                    info["reason"],
                    "local_sha256",
                )
            )
        except (ValueError, OSError) as exc:
            checks.append(
                check(
                    f"artifact.{label}", digest, None, "INVALID", "PATH_ESCAPE", type(exc).__name__
                )
            )
    result: dict[str, Any] = {
        "checks": checks,
        "artifact_hashes": hashes,
        "probe": None,
        "identity_level": "DECLARED",
    }
    if verdict(checks) != "VALID" or (not do_probe and probe_result is None):
        if not do_probe and probe_result is None:
            checks.append(
                check(
                    "runtime.probe",
                    "observed execution",
                    None,
                    "UNTESTABLE",
                    "PROBE_NOT_RUN",
                    "cli",
                )
            )
        result["status"] = verdict(checks)
        return result
    expected = manifest["expected"]
    layers = override_layers if override_layers is not None else expected["gpu_layers"]
    probe = (
        probe_result
        if probe_result is not None
        else (
            probe_server(
                paths["executable"], paths["model"], expected["backend"], expected["config"], layers
            )
            if runtime["kind"] == "server"
            else probe_bench(
                paths["executable"], paths["model"], expected["backend"], expected["config"], layers
            )
        )
    )
    result["probe"] = {k: v for k, v in probe.items() if k not in ("raw", "props")}
    result["raw"] = probe.get("raw")
    result["props"] = probe.get("props")
    raw_info = probe.get("raw") or {}
    if raw_info.get("stdout_truncated") or raw_info.get("stderr_truncated"):
        checks.append(
            check(
                "runtime.raw",
                "complete probe output",
                {
                    "stdout_truncated": raw_info.get("stdout_truncated"),
                    "stderr_truncated": raw_info.get("stderr_truncated"),
                },
                "UNTESTABLE",
                "OUTPUT_TRUNCATED",
                "probe_output",
            )
        )
    checks.append(
        check(
            "runtime.execution",
            "bounded inference response",
            probe.get("response"),
            probe["status"],
            probe.get("reason") or "PROBE_SUCCEEDED",
            "local_" + runtime["kind"] + "_probe",
        )
    )
    build = probe.get("build", {})
    expected_commit = manifest["source"]["commit"]
    actual_commit = build.get("commit")
    number = build.get("number")
    if number is None or actual_commit is None:
        status, reason = "UNTESTABLE", "BUILD_METADATA_UNAVAILABLE"
    elif number != runtime["build"]["number"] or not expected_commit.startswith(actual_commit):
        status, reason = "INVALID", "BUILD_IDENTITY_MISMATCH"
    elif len(actual_commit) < 9:
        status, reason = "UNTESTABLE", "AMBIGUOUS_COMMIT_PREFIX"
    else:
        status, reason = "VALID", "BUILD_SELF_REPORT_MATCH"
        result["identity_level"] = (
            "MATCHED_FULL_SELF_REPORT" if len(actual_commit) == 40 else "MATCHED_PREFIX"
        )
    checks.append(
        check(
            "runtime.build",
            {"number": runtime["build"]["number"], "commit": expected_commit},
            build,
            status,
            reason,
            build.get("source") or "unavailable",
        )
    )
    props = probe.get("props") or {}
    model_path = props.get("model_path")
    if model_path is None:
        status, reason = "UNTESTABLE", "MODEL_PATH_UNAVAILABLE"
    elif Path(str(model_path)).resolve() != paths["model"].resolve():
        status, reason = "INVALID", "MODEL_PATH_MISMATCH"
    else:
        status, reason = "VALID", "MODEL_PATH_MATCH"
    checks.append(
        check("runtime.model", model["path"], model_path, status, reason, "props.model_path")
    )
    modules = probe.get("modules") or {}
    if modules.get("status") != "VALID":
        checks.append(
            check(
                "runtime.modules",
                "complete module inventory",
                None,
                modules.get("status", "UNTESTABLE"),
                modules.get("reason", "MODULE_ENUMERATION_UNAVAILABLE"),
                "psutil.memory_maps",
            )
        )
    else:
        loaded = {Path(p).name.lower(): Path(p) for p in modules["modules"]}
        exe_dir_abs = paths["executable"].parent.resolve()
        relevant_prefixes = ("ggml", "llama", "cudart", "cublas", "libomp", "mtmd")
        for module_name in modules["modules"]:
            module_file = Path(module_name)
            if (
                module_file.suffix.lower() == ".dll"
                and module_file.name.lower().startswith(relevant_prefixes)
                and module_file.parent.resolve() != exe_dir_abs
            ):
                checks.append(
                    check(
                        f"module.unexpected_path.{module_file.name.lower()}",
                        str(exe_dir_abs),
                        str(module_file),
                        "INVALID",
                        "UNEXPECTED_RUNTIME_MODULE_PATH",
                        "loaded_modules",
                    )
                )
        for name in runtime["dlls"]:
            module_path = loaded.get(name.lower())
            if module_path is None:
                status, reason = "UNTESTABLE", "MODULE_NOT_OBSERVED"
            elif module_path.parent.resolve() != exe_dir_abs:
                status, reason = "INVALID", "UNEXPECTED_DLL_PATH"
            else:
                status, reason = "VALID", "MODULE_PATH_MATCH"
            checks.append(
                check(
                    f"module.{name}",
                    str(exe_dir_abs / name),
                    str(module_path) if module_path else None,
                    status,
                    reason,
                    "loaded_modules",
                )
            )
        cuda_loaded = "ggml-cuda.dll" in loaded
        offload = probe.get("offload") or {}
        observed_layers = offload.get("observed_layers")
        total = offload.get("total_layers")
        device_log = probe.get("device_log") or {}
        if expected["backend"] == "cuda":
            if (
                not cuda_loaded
                and not device_log.get("cuda")
                and device_log.get("cpu")
                and probe.get("status") == "VALID"
            ):
                status, reason = "INVALID", "BACKEND_FALLBACK"
            elif observed_layers is None:
                status, reason = "UNTESTABLE", "OFFLOAD_UNAVAILABLE"
            elif observed_layers == 0:
                status, reason = "INVALID", "BACKEND_FALLBACK"
            elif not cuda_loaded or not device_log.get("cuda"):
                status, reason = "UNTESTABLE", "CUDA_EVIDENCE_CONFLICT"
            else:
                status, reason = "VALID", "CUDA_EXECUTION_OBSERVED"
        else:
            if cuda_loaded or device_log.get("cuda"):
                status, reason = "INVALID", "UNEXPECTED_CUDA_EXECUTION"
            elif probe.get("status") == "VALID":
                status, reason = "VALID", "CPU_EXECUTION_OBSERVED"
            else:
                status, reason = "UNTESTABLE", "CPU_EXECUTION_UNAVAILABLE"
        checks.append(
            check(
                "runtime.backend",
                expected["backend"],
                {"cuda_module": cuda_loaded, "offloaded": observed_layers, "devices": device_log},
                status,
                reason,
                "loaded_modules+stderr+response",
            )
        )
        if expected["full_offload"]:
            if observed_layers is None or total is None:
                status, reason = "UNTESTABLE", "OFFLOAD_UNAVAILABLE"
            elif observed_layers != total:
                status, reason = "INVALID", "INCOMPLETE_OFFLOAD"
            else:
                status, reason = "VALID", "FULL_OFFLOAD_OBSERVED"
            checks.append(check("runtime.offload", "full", offload, status, reason, "stderr"))
    response = probe.get("response") or {}
    if runtime["kind"] == "bench":
        reported = response.get("backend_reported")
        if not isinstance(reported, str):
            status, reason = "UNTESTABLE", "BACKEND_REPORT_UNAVAILABLE"
        elif expected["backend"].upper() not in reported.upper():
            status, reason = "INVALID", "BACKEND_REPORT_MISMATCH"
        else:
            status, reason = "VALID", "BACKEND_REPORT_MATCH"
        checks.append(
            check(
                "runtime.backend_report",
                expected["backend"],
                reported,
                status,
                reason,
                "bench_json.backends",
            )
        )
    if runtime["kind"] == "server":
        token_count = response.get("tokens_predicted")
        if type(token_count) is not int or token_count < 1 or not response.get("timings_present"):
            checks.append(
                check(
                    "runtime.response",
                    "positive tokens and timings",
                    response,
                    "UNTESTABLE",
                    "INFERENCE_EVIDENCE_UNAVAILABLE",
                    "completion_response",
                )
            )
    expected_device = expected.get("device_name")
    if expected_device is not None:
        actual_device = probe.get("device_name")
        if actual_device is None:
            status, reason = "UNTESTABLE", "DEVICE_IDENTITY_UNAVAILABLE"
        elif actual_device != expected_device:
            status, reason = "INVALID", "DEVICE_IDENTITY_MISMATCH"
        else:
            status, reason = "VALID", "DEVICE_IDENTITY_MATCH"
        checks.append(
            check("runtime.device", expected_device, actual_device, status, reason, "runtime_log")
        )
    observed_config = probe.get("observed_config") or {}
    for field, expected_value in expected["config"].items():
        observed_value = observed_config.get(field)
        if observed_value is None:
            status, reason = "UNTESTABLE", "CONFIG_OBSERVATION_UNAVAILABLE"
        elif observed_value != expected_value:
            status, reason = "INVALID", "CONFIG_MISMATCH"
        else:
            status, reason = "VALID", "CONFIG_MATCH"
        checks.append(
            check(
                f"runtime.config.{field}",
                expected_value,
                observed_value,
                status,
                reason,
                "runtime_log_or_props",
            )
        )
    if override_layers is not None and override_layers != expected["gpu_layers"]:
        checks.append(
            check(
                "runtime.config.gpu_layers",
                expected["gpu_layers"],
                override_layers,
                "INVALID",
                "CONFIG_MISMATCH",
                "argv",
            )
        )
    result["status"] = verdict(checks)
    return result
