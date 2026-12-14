"""Read and validate immutable InferBisect execution bundles."""

from __future__ import annotations

import hashlib
import json
import math
import stat
from pathlib import Path, PurePosixPath
from typing import Any

SCHEMA = "1.0.0"
TERMINAL = {"COMPLETED", "INVALID", "FAILED", "TIMED_OUT", "CANCELLED"}


class EvidenceError(ValueError):
    def __init__(self, code: str, status: str = "INVALID") -> None:
        super().__init__(code)
        self.code = code
        self.status = status


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise EvidenceError("DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _constant(_value: str) -> None:
    raise EvidenceError("NONFINITE_JSON_NUMBER")


def _finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise EvidenceError("NONFINITE_JSON_NUMBER")
    if isinstance(value, list):
        for item in value:
            _finite(item)
    elif isinstance(value, dict):
        for item in value.values():
            _finite(item)


def _json(path: Path) -> Any:
    try:
        if path.stat().st_size > 16_000_000:
            raise EvidenceError("JSON_SIZE_LIMIT")
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_pairs,
                          parse_constant=_constant)
        _finite(data)
        return data
    except EvidenceError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise EvidenceError(f"MALFORMED_JSON:{path.name}:{type(exc).__name__}") from exc


def _path(bundle: Path, relative: str) -> Path:
    if not isinstance(relative, str) or "\\" in relative or ":" in relative:
        raise EvidenceError("UNSAFE_BUNDLE_PATH")
    path = PurePosixPath(relative)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise EvidenceError("UNSAFE_BUNDLE_PATH")
    target = bundle.joinpath(*path.parts)
    if not target.resolve().is_relative_to(bundle.resolve()):
        raise EvidenceError("BUNDLE_PATH_ESCAPE")
    return target


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise EvidenceError(code)


def _positive(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _raw_crosscheck(bundle: Path, run: dict[str, Any], spec: dict[str, Any]) -> list[str]:
    unverified: list[str] = []
    run_id = run["run_id"]
    if spec["adapter"] == "bench":
        raw = _json(bundle / "raw" / f"{run_id}.stdout.json")
        _require(isinstance(raw, list) and len(raw) == 2, "RAW_BENCH_SCHEMA")
        workload = spec["workload"] if run["label"] == "A" else spec.get("candidate_workload", spec["workload"])
        mapped = {(r.get("n_prompt"), r.get("n_gen")): r for r in raw if isinstance(r, dict)}
        _require(len(mapped) == 2 and set(mapped) == {
            (workload["prompt_tokens"], 0), (0, workload["generation_tokens"])
        }, "RAW_BENCH_ROWS")
        for metric, row in (
            ("prompt_processing_tps", mapped[(workload["prompt_tokens"], 0)]),
            ("generation_tps", mapped[(0, workload["generation_tokens"])]),
        ):
            recorded = run["metrics"].get(metric)
            _require(isinstance(recorded, dict) and recorded.get("unit") == "tokens/s",
                     "METRIC_UNIT_MISMATCH")
            _require(recorded.get("value") == row.get("avg_ts") and
                     recorded.get("samples") == row.get("samples_ts") and
                     recorded.get("internal_repetitions") == spec["internal_repetitions"],
                     "RAW_METRIC_MISMATCH")
            _require(_positive(recorded["value"]) and
                     len(recorded["samples"])==spec["internal_repetitions"] and all(_positive(v) for v in recorded["samples"]), "INVALID_METRIC_VALUE")
        manifest = run["_manifest"]
        _require(all(r.get("build_number") == manifest["runtime"]["build"]["number"] and
                     len(r["build_commit"])>=9 and manifest["source"]["commit"].startswith(r["build_commit"]) and
                     r.get("backends", "").lower() == spec["backend"] and
                     Path(str(r.get("model_filename", ""))).name.lower() ==
                     Path(manifest["model"]["path"]).name.lower() and
                     r.get("n_gpu_layers") == manifest["expected"]["gpu_layers"] for r in raw),
                 "RAW_RUNTIME_IDENTITY_MISMATCH")
        _require(all(r.get("n_threads") == workload["threads"] and
                     r.get("n_batch") == workload["batch"] and
                     r.get("n_ubatch") == workload["ubatch"] for r in raw),
                 "RAW_CONFIG_MISMATCH")
    else:
        metrics = run["metrics"]
        _require(_positive(metrics.get("startup_ms")), "INVALID_STARTUP_METRIC")
        requests = metrics.get("requests")
        _require(isinstance(requests, list) and [r.get("stage") for r in requests] ==
                 ["first", "repeated"], "INVALID_REQUEST_PHASES")
        for request in requests:
            relative = request.get("raw_response")
            _require(relative == f"{run_id}.{request['stage']}.json", "RAW_RESPONSE_PATH")
            raw = _json(bundle / "raw" / relative)
            _require(isinstance(raw, dict) and raw.get("timings") == request.get("timings") and
                     raw.get("tokens_predicted") == request.get("tokens_predicted") and
                     raw.get("tokens_evaluated") == request.get("tokens_evaluated") and
                     raw.get("tokens_cached") == request.get("tokens_cached"),
                     "RAW_RESPONSE_MISMATCH")
            _require(request["tokens_predicted"]==spec["workload"]["generation_tokens"] and
                     request["timings"]["predicted_n"]==request["tokens_predicted"] and
                     request["timings"]["prompt_n"]==request["tokens_evaluated"], "SERVER_TOKEN_MISMATCH")
            _require(_positive(request.get("client_latency_ms")) and
                     _positive(request["timings"].get("predicted_per_second")),
                     "INVALID_SERVER_METRIC")
        unverified.extend(["server_startup_ms_not_independently_in_raw",
                           "client_latency_ms_not_independently_in_raw",
                           "request_payload_not_persisted_in_historical_bundle"])
    return unverified


def guard_path(path: Path) -> None:
    for part in (path.absolute(), *path.absolute().parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise EvidenceError("LINK_OR_REPARSE_POINT")


def load_bundle(path: Path) -> dict[str, Any]:
    try:
        guard_path(path)
        return _read_bundle(path)
    except EvidenceError:
        raise
    except OSError as exc:
        raise EvidenceError("BUNDLE_UNREADABLE","UNTESTABLE") from exc
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError, RecursionError) as exc:
        raise EvidenceError("MALFORMED_EVIDENCE") from exc


def _verify_identity(manifest: dict, pre: dict, post: dict) -> None:
    runtime = manifest["runtime"]
    expected = {"model": manifest["model"]["sha256"], "executable":runtime["sha256"]}
    if "archive" in runtime:
        expected["archive"]=runtime["archive_sha256"]
    for group in ("dlls","optional_dlls"):
        expected.update({group+"."+name:digest for name,digest in runtime.get(group,{}).items()})
    legacy="artifact_hashes" not in pre
    for record in (pre,post):
        checks={x["id"][9:]:x["observed"] for x in record["checks"] if x["id"].startswith("artifact.")}
        _require(checks==expected and all(x["status"]=="VALID" for x in record["checks"]),"ARTIFACT_CHECK_MISMATCH")
        if legacy and record is pre:
            continue
        _require(set(record["artifact_hashes"])==set(expected) and bool(record["checks"]) and
                 all(x["status"]=="VALID" for x in record["checks"]), "IDENTITY_CHECK_MISMATCH")
        for name,digest in expected.items():
            info=record["artifact_hashes"][name]
            _require(info["status"]=="VALID" and info["observed_sha256"]==digest and
                     (legacy or info["file_identity"]==pre["artifact_hashes"][name]["file_identity"]),
                     "ARTIFACT_IDENTITY_MISMATCH")
    probe=post["probe"]
    build=probe["build"]
    _require(build["number"]==runtime["build"]["number"] and len(build["commit"])>=9 and
             manifest["source"]["commit"].startswith(build["commit"]) and
             probe["observed_config"]==manifest["expected"]["config"], "POST_PROBE_MISMATCH")
    if manifest["expected"]["backend"]=="cuda":
        off=probe["offload"]
        _require(off["observed_layers"]>0 and (not manifest["expected"]["full_offload"] or
                 off["observed_layers"]==off["total_layers"]), "OFFLOAD_MISMATCH")


def _read_bundle(path: Path) -> dict[str, Any]:
    try:
        bundle = path.resolve(strict=True)
    except OSError as exc:
        raise EvidenceError("BUNDLE_NOT_FOUND", "UNTESTABLE") from exc
    _require(bundle.is_dir(), "BUNDLE_NOT_DIRECTORY")
    guard_path(bundle / "bundle_manifest.json")
    index = _json(bundle / "bundle_manifest.json")
    _require(isinstance(index, dict) and index.get("schema_version") == SCHEMA and
             isinstance(index.get("files"), list), "UNSUPPORTED_BUNDLE_SCHEMA")
    entries: dict[str, dict[str, Any]] = {}
    _require(len(index["files"]) <= 5000, "BUNDLE_FILE_LIMIT")
    for entry in index["files"]:
        _require(isinstance(entry, dict), "INVALID_BUNDLE_ENTRY")
        relative = entry.get("path")
        target = _path(bundle, relative)
        guard_path(target)
        _require(relative not in entries and target.is_file(), "DUPLICATE_OR_MISSING_FILE")
        _require(type(entry.get("bytes")) is int and entry["bytes"] == target.stat().st_size and
                 isinstance(entry.get("sha256"), str) and _sha(target) == entry["sha256"],
                 "BUNDLE_HASH_MISMATCH")
        entries[relative] = entry
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    _require(actual == set(entries) | {"bundle_manifest.json"}, "BUNDLE_FILE_SET_MISMATCH")
    required = {"experiment.json", "manifest.json", "environment.json", "schedule.json",
                "result.json", "events.jsonl"}
    _require(required <= set(entries), "MISSING_BUNDLE_METADATA")
    experiment = _json(bundle / "experiment.json")
    manifests = _json(bundle / "manifest.json")
    environment = _json(bundle / "environment.json")
    schedule = _json(bundle / "schedule.json")
    result = _json(bundle / "result.json")
    _require(all(isinstance(x, dict) for x in
                 (experiment, manifests, environment, schedule, result)), "BUNDLE_METADATA_SCHEMA")
    spec = experiment.get("spec")
    _require(experiment.get("schema_version") == SCHEMA and isinstance(spec, dict) and
             result.get("schema_version") == SCHEMA and
             environment.get("schema_version") == SCHEMA and
             isinstance(schedule.get("runs"), list), "UNSUPPORTED_BUNDLE_SCHEMA")
    _require(isinstance(experiment.get("experiment_id"), str) and
             result.get("experiment_id") == experiment["experiment_id"], "EXPERIMENT_ID_MISMATCH")
    _require(spec.get("adapter") in ("bench", "server") and spec.get("backend") in ("cpu", "cuda") and
             type(spec.get("blocks")) is int and 1 <= spec["blocks"] <= 1000,
             "INVALID_EXPERIMENT_SPEC")
    _require(all(obj.get("schema_version")==SCHEMA for obj in (spec,manifests,schedule))
             and spec.get("warmup") in ("internal","none") and
             type(spec.get("internal_repetitions")) is int and 1<=spec["internal_repetitions"]<=5,
             "INVALID_METADATA_SCHEMA")
    rows = schedule["runs"]
    _require(len(rows) == spec["blocks"] * 4 and all(isinstance(r, dict) for r in rows) and
             len({r.get("run_id") for r in rows}) == len(rows),
             "INVALID_SCHEDULE_SIZE_OR_DUPLICATE")
    runs: list[dict[str, Any]] = []
    unverified: set[str] = set()
    devices: set[str] = set()
    offloads: set[tuple[int | None, int | None]] = set()
    completed = 0
    failed = 0
    complete_blocks = 0
    for block in range(spec["blocks"]):
        group = rows[block * 4:block * 4 + 4]
        expected_order = "ABBA" if block % 2 == 0 else "BAAB"
        _require("".join(r.get("label", "") for r in group) == expected_order and
                 all(r.get("block_id") == f"block-{block:03d}" and
                     r.get("run_id") == f"b{block:03d}-r{i}" and
                     r.get("order_index") == block * 4 + i for i, r in enumerate(group)),
                 "INVALID_ABBA_SCHEDULE")
        group_completed = True
        for row in group:
            run_id = row["run_id"]
            relative = f"runs/{run_id}.json"
            if relative not in entries and result.get("status") == "CANCELLED":
                group_completed = False
                continue
            _require(relative in entries, "MISSING_RUN_RECORD")
            run = _json(bundle / relative)
            _require(isinstance(run, dict) and run.get("run_id") == run_id and
                     run.get("block_id") == row["block_id"] and
                     run.get("state") in TERMINAL, "INVALID_RUN_RECORD")
            if run["state"] == "COMPLETED":
                manifest = manifests["baseline" if row["label"] == "A" else "candidate"]
                _require(run.get("experiment_id") == experiment["experiment_id"] and
                         run.get("label") == row["label"] and run.get("adapter") == spec["adapter"] and
                         run.get("runtime_sha256") == manifest["runtime"]["sha256"] and
                         run.get("model_sha256") == manifest["model"]["sha256"] and
                         run.get("runtime_tag") == manifest["source"]["tag"] and
                         run.get("identity_status") == "VALID", "RUN_IDENTITY_MISMATCH")
                _require(run.get("effective_config") == manifest["expected"]["config"],
                         "RUN_CONFIG_MISMATCH")
                _require(run.get("telemetry", {}).get("mode") == spec["telemetry"]["mode"],
                         "TELEMETRY_MODE_MISMATCH")
                post_relative = f"identity/{run_id}.post.json"
                norm_relative = f"normalized/{run_id}.json"
                _require(post_relative in entries and norm_relative in entries and
                         f"identity/{run_id}.pre.json" in entries, "MISSING_VALIDATION_EVIDENCE")
                pre = _json(bundle / f"identity/{run_id}.pre.json")
                post = _json(bundle / post_relative)
                normalized = _json(bundle / norm_relative)
                _require(pre.get("status") == "VALID" and post.get("status") == "VALID" and
                         bool(post.get("checks")) and
                         all(c.get("status") == "VALID" for c in post["checks"]) and
                         normalized.get("run_id") == run_id and
                         normalized.get("block_id") == row["block_id"] and
                         normalized.get("metrics") == run.get("metrics"),
                         "VALIDATION_OR_NORMALIZATION_MISMATCH")
                _require(run.get("schema_version")==SCHEMA and normalized.get("schema_version")==SCHEMA
                         and normalized.get("independent_observation")==("process" if spec["adapter"]=="bench" else "session"),
                         "INVALID_RUN_SCHEMA")
                if "artifact_hashes" not in pre:
                    _require(not environment.get("host_fingerprint"),"MISSING_PREFLIGHT_HASHES")
                    unverified.add("legacy_no_file_identity")
                _verify_identity(manifest,pre,post)
                probe = post.get("probe") or {}
                if isinstance(probe.get("device_name"), str):
                    devices.add(probe["device_name"])
                offload = probe.get("offload") or {}
                offloads.add((offload.get("observed_layers"), offload.get("total_layers")))
                raw_paths = run.get("raw_paths")
                _require(isinstance(raw_paths, dict), "MISSING_RAW_PATHS")
                for key in ("stdout", "stderr"):
                    _require(raw_paths.get(key) == f"{run_id}.{key}.json" if
                             spec["adapter"] == "bench" and key == "stdout" else
                             raw_paths.get(key) == f"{run_id}.{key}.txt",
                             "RAW_PATH_MISMATCH")
                    _require(f"raw/{raw_paths[key]}" in entries, "MISSING_RAW_FILE")
                run["_manifest"] = manifest
                unverified.update(_raw_crosscheck(bundle, run, spec))
                run.pop("_manifest")
                completed += 1
            else:
                group_completed = False
                failed += 1
                _require(f"normalized/{run_id}.json" not in entries,
                         "INVALID_RUN_HAS_NORMALIZED_DATA")
            runs.append(run)
        complete_blocks += int(group_completed)
    _require(result.get("planned_runs") == len(rows) and
             result.get("completed_runs") == completed and
             result.get("failed_runs") == failed and
             result.get("complete_blocks") == complete_blocks,
             "RESULT_COUNT_MISMATCH")
    _require(result.get("status") in ("COMPLETE", "PARTIAL", "CANCELLED") and
             (result["status"] != "COMPLETE" or completed == len(rows)) and
             (result["status"] != "PARTIAL" or completed < len(rows)),
             "RESULT_STATUS_MISMATCH")
    if "host_fingerprint" not in environment:
        unverified.add("host_fingerprint_unavailable")
    if spec["adapter"] == "server" and "request_config" not in spec:
        unverified.add("request_configuration_inferred_from_adapter_version")
    return {"bundle": bundle, "bundle_index_sha256": _sha(bundle / "bundle_manifest.json"),
            "experiment": experiment, "manifests": manifests, "environment": environment,
            "schedule": rows, "result": result, "runs": runs,
            "unverified_fields": sorted(unverified), "file_count": len(entries),
            "observed_devices": sorted(devices), "observed_offloads": sorted(offloads, key=str)}
