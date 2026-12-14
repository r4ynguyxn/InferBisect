"""Bundle compatibility, block-aware analysis, and separate derived artifacts."""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

from .evidence import EvidenceError, _json, guard_path, load_bundle
from .metrics import METRICS, contract
from .statistics_engine import (
    ALGORITHM_VERSION,
    aa_quality,
    block_effects,
    paired_log_interval,
    regression_scale,
    verdict_from_interval,
)

ANALYSIS_SCHEMA = "1.0.0"


def load_policy(path: Path) -> dict[str, Any]:
    policy = _json(path)
    if not isinstance(policy, dict) or policy.get("schema_version") != ANALYSIS_SCHEMA or\
       policy.get("algorithm_version") != ALGORITHM_VERSION:
        raise ValueError("UNSUPPORTED_POLICY_SCHEMA")
    if not isinstance(policy.get("primary_metric"),str) or policy.get("primary_metric") not in METRICS:
        raise ValueError("UNKNOWN_PRIMARY_METRIC")
    for key in ("confidence_level", "practical_regression_threshold", "aa_tolerance",
                "aa_max_within_arm_cv", "aa_max_temporal_drift", "aa_max_order_effect",
                "aa_multimodal_gap_fraction", "aa_outlier_modified_z"):
        value = policy.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"INVALID_POLICY_FIELD:{key}")
    if not 0.5 <= policy["confidence_level"] < 1 or not 0 < policy["practical_regression_threshold"] < 1:
        raise ValueError("INVALID_POLICY_RANGE")
    for key in ("confirmatory_min_complete_blocks", "exploratory_min_complete_blocks"):
        if type(policy.get(key)) is not int or policy[key] < 2:
            raise ValueError(f"INVALID_POLICY_FIELD:{key}")
    if policy["confirmatory_min_complete_blocks"] < policy["exploratory_min_complete_blocks"]:
        raise ValueError("INCONSISTENT_BLOCK_MINIMUM")
    return policy


def _kind(bundle: dict[str, Any]) -> str:
    spec = bundle["experiment"]["spec"]
    if spec.get("comparison_kind"):
        return spec["comparison_kind"]
    m = bundle["manifests"]
    return "aa" if m["baseline"]["runtime"]["sha256"] == m["candidate"]["runtime"]["sha256"] else "version"


def compatibility(bundle: dict[str, Any], metric: str) -> dict[str, Any]:
    spec = bundle["experiment"]["spec"]
    a, b = bundle["manifests"]["baseline"], bundle["manifests"]["candidate"]
    issues: list[str] = []
    unverified = list(bundle["unverified_fields"])
    kind = _kind(bundle)
    if kind not in ("aa", "version", "intervention"):
        issues.append("UNSUPPORTED_COMPARISON_KIND")
    if METRICS[metric].adapter != spec["adapter"]:
        issues.append("METRIC_ADAPTER_MISMATCH")
    if a["model"]["sha256"] != b["model"]["sha256"]:
        issues.append("MODEL_MISMATCH")
    if a["runtime"]["kind"] != b["runtime"]["kind"] or a["runtime"]["kind"] != spec["adapter"]:
        issues.append("ADAPTER_MISMATCH")
    if a["expected"]["backend"] != b["expected"]["backend"] or\
       a["expected"]["backend"] != spec["backend"]:
        issues.append("BACKEND_MISMATCH")
    if a["expected"]["gpu_layers"] != b["expected"]["gpu_layers"] or\
       a["expected"]["full_offload"] != b["expected"]["full_offload"]:
        issues.append("OFFLOAD_POLICY_MISMATCH")
    if len(bundle["observed_offloads"]) > 1:
        issues.append("OBSERVED_OFFLOAD_MISMATCH")
    if spec["backend"] == "cuda":
        if len(bundle["observed_devices"]) != 1:
            issues.append("GPU_IDENTITY_UNAVAILABLE_OR_MISMATCH")
        unverified.append("gpu_uuid_not_recorded_when_telemetry_disabled")
    for field in ("prompt_tokens", "generation_tokens", "batch", "ubatch", "gpu_layers"):
        candidate_workload = spec.get("candidate_workload", spec["workload"])
        if spec["workload"].get(field) != candidate_workload.get(field):
            issues.append(f"WORKLOAD_MISMATCH:{field}")
    if kind == "intervention":
        allowed = spec.get("intentional_difference")
        if not isinstance(allowed, dict) or not allowed:
            issues.append("UNDECLARED_INTERVENTION")
        else:
            changed = {k for k in spec["workload"] if spec["workload"].get(k) !=
                       spec.get("candidate_workload", {}).get(k)}
            if changed != set(allowed):
                issues.append("INTERVENTION_FIELDS_MISMATCH")
            for field, values in allowed.items():
                if values != [spec["workload"].get(field), spec["candidate_workload"].get(field)]:
                    issues.append("INTERVENTION_VALUES_MISMATCH")
        if a["runtime"]["sha256"] != b["runtime"]["sha256"]:
            issues.append("INTERVENTION_RUNTIME_MISMATCH")
    else:
        if a["expected"]["config"] != b["expected"]["config"] or\
           spec.get("candidate_workload", spec["workload"]) != spec["workload"]:
            issues.append("EFFECTIVE_CONFIG_MISMATCH")
        if kind == "aa" and a["runtime"]["sha256"] != b["runtime"]["sha256"]:
            issues.append("AA_RUNTIME_MISMATCH")
        if kind == "version" and a["source"]["commit"] == b["source"]["commit"]:
            issues.append("VERSION_NOT_DIFFERENT")
    if kind=="aa" and (a["runtime"]!=b["runtime"] or a["source"]!=b["source"]):
        issues.append("AA_RUNTIME_COMPONENT_MISMATCH")
    if kind=="intervention" and (set(spec.get("intentional_difference") or {})!={"threads"} or a["runtime"]!=b["runtime"]):
        issues.append("UNSUPPORTED_INTERVENTION")
    if spec["adapter"] == "server":
        request = spec.get("request_config")
        if request is not None and request.get("cache_prompt") is not False:
            issues.append("CACHE_POLICY_MISMATCH")
        for run in bundle["runs"]:
            if run["state"] == "COMPLETED" and any(
                r["timings"].get("cache_n") != 0 for r in run["metrics"]["requests"]
            ):
                issues.append("PROMPT_CACHE_OBSERVED")
                break
    env = bundle["environment"]
    if not env.get("host_fingerprint") or not env.get("cpu_model"):
        unverified.append("hardware_identity_incomplete")
    if not env.get("power_plan"):
        unverified.append("power_plan_unrecorded")
    return {"status": "INVALID" if issues else "VALID", "kind": kind,
            "issues": sorted(set(issues)), "unverified": sorted(set(unverified)),
            "confirmatory_hardware": bool(env.get("host_fingerprint") and env.get("cpu_model") and
                                           (spec["backend"] != "cuda" or env.get("gpu_uuid"))),
            "intentional_variable": spec.get("intentional_difference") if kind == "intervention" else
            {"runtime_version": [a["source"]["tag"], b["source"]["tag"]]} if kind == "version" else None}


def _matching_aa(main: dict[str, Any], aa: dict[str, Any], metric: str) -> list[str]:
    spec = main["experiment"]["spec"]
    aa_spec = aa["experiment"]["spec"]
    issues = []
    if compatibility(aa,metric)["status"]!="VALID" or aa["result"]["status"]!="COMPLETE":
        issues.append("AA_INVALID_OR_INCOMPLETE")
    if main["experiment"]["experiment_id"]==aa["experiment"]["experiment_id"]:
        issues.append("AA_NOT_INDEPENDENT")
    for field in ("cpu_model","cpu_count","machine","os","power_plan","gpu_uuid"):
        if main["environment"].get(field)!=aa["environment"].get(field):
            issues.append(f"AA_MISMATCH:{field}")
    if main["manifests"]["baseline"]["runtime"]!=aa["manifests"]["baseline"]["runtime"]:
        issues.append("AA_RUNTIME_COMPONENT_MISMATCH")
    if compatibility(aa,metric)["unverified"]:
        issues.append("AA_UNVERIFIED_FIELDS")
    if _kind(aa) != "aa":
        issues.append("AA_BUNDLE_NOT_AA")
    for key in ("adapter", "backend", "workload", "internal_repetitions", "warmup", "telemetry"):
        if spec.get(key) != aa_spec.get(key):
            issues.append(f"AA_MISMATCH:{key}")
    if main["manifests"]["baseline"]["runtime"]["sha256"] !=\
       aa["manifests"]["baseline"]["runtime"]["sha256"]:
        issues.append("AA_BASELINE_RUNTIME_MISMATCH")
    if main["manifests"]["baseline"]["model"]["sha256"] !=\
       aa["manifests"]["baseline"]["model"]["sha256"]:
        issues.append("AA_MODEL_MISMATCH")
    if main["environment"].get("host_fingerprint") != aa["environment"].get("host_fingerprint"):
        issues.append("AA_HOST_MISMATCH")
    if METRICS[metric].adapter != aa_spec.get("adapter"):
        issues.append("AA_METRIC_MISMATCH")
    return issues


def _write(output: Path, name: str, data: Any) -> None:
    with (output / name).open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)


def compare_bundle(bundle_path: Path, policy_path: Path, output: Path, *,
                   metric: str | None = None, aa_bundle: Path | None = None,
                   retrospective: bool = False, aa_only: bool = False) -> dict[str, Any]:
    policy = load_policy(policy_path)
    selected = metric or policy["primary_metric"]
    if selected != policy["primary_metric"]:
        raise ValueError("PRIMARY_METRIC_POLICY_MISMATCH")
    if selected not in METRICS:
        raise ValueError("UNKNOWN_METRIC")
    guard_path(output)
    for source in (bundle_path,aa_bundle):
        if source is not None and output.resolve().is_relative_to(source.resolve()):
            raise ValueError("OUTPUT_INSIDE_INPUT")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    tracemalloc.start()
    decision: dict[str, Any] = {"verdict": "UNTESTABLE", "reason": "NOT_ANALYZED"}
    validity: dict[str, Any] = {"status": "UNTESTABLE", "issues": []}
    statistics_result: dict[str, Any] = {}
    effects: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    noise: dict[str, Any] | None = None
    inputs: dict[str, Any] = {"policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest()}
    try:
        bundle = load_bundle(bundle_path)
        inputs.update(bundle_name=bundle["bundle"].name,
                      bundle_manifest_sha256=bundle["bundle_index_sha256"],
                      bundle_file_count=bundle["file_count"])
        validity = compatibility(bundle, selected)
        if aa_only and validity["kind"] != "aa":
            validity["status"] = "INVALID"
            validity["issues"].append("NOT_AA_EXPERIMENT")
        if validity["status"] == "VALID":
            effects, excluded = block_effects(bundle, selected)
            contrasts = [e["log_contrast"] for e in effects]
            interval = paired_log_interval(contrasts, policy["confidence_level"])
            regression = regression_scale(interval, selected)
            statistics_result = {"interval": interval, "regression": regression}
            if aa_only or validity["kind"] == "aa":
                noise = aa_quality(bundle, selected, effects, interval, policy)
                eligible = not retrospective and not excluded and bundle["result"]["status"]=="COMPLETE" and validity["confirmatory_hardware"] and not validity["unverified"]
                decision = {"verdict": "STABLE" if eligible and noise["status"] == "STABLE" else "INCONCLUSIVE",
                            "reason": "AA_STABLE" if eligible and noise["status"] == "STABLE" else "AA_QUALITY_INSUFFICIENT" if eligible else "AA_EXPLORATORY_OR_INCOMPLETE"}
            else:
                aa_status = "NOT_PROVIDED"
                aa_issues: list[str] = []
                if aa_bundle:
                    reference = load_bundle(aa_bundle)
                    inputs["aa_bundle_name"] = reference["bundle"].name
                    inputs["aa_bundle_manifest_sha256"] = reference["bundle_index_sha256"]
                    aa_issues = _matching_aa(bundle, reference, selected)
                    if not aa_issues:
                        aa_effects, _ = block_effects(reference, selected)
                        aa_interval = paired_log_interval(
                            [e["log_contrast"] for e in aa_effects], policy["confidence_level"]
                        )
                        noise = aa_quality(reference, selected, aa_effects, aa_interval, policy)
                        aa_status = noise["status"]
                    else:
                        aa_status = "MISMATCH"
                reasons = []
                if validity["kind"]=="intervention":
                    reasons.append("CANDIDATE_CONDITION_AA_UNVERIFIED")
                if validity["unverified"]:
                    reasons.append("INCOMPLETE_ENVIRONMENT_EVIDENCE")
                if len(effects) < policy["confirmatory_min_complete_blocks"]:
                    reasons.append("INSUFFICIENT_COMPLETE_BLOCKS")
                if excluded or bundle["result"]["status"] != "COMPLETE":
                    reasons.append("INCOMPLETE_OR_FAILED_BLOCKS")
                if not validity["confirmatory_hardware"]:
                    reasons.append("HARDWARE_IDENTITY_UNVERIFIED")
                if retrospective:
                    reasons.append("RETROSPECTIVE_EXPLORATORY")
                if aa_status != "STABLE":
                    reasons.append("AA_QUALITY_NOT_ESTABLISHED")
                if aa_issues:
                    reasons.extend(aa_issues)
                verdict = "INCONCLUSIVE" if reasons else verdict_from_interval(
                    regression, policy["practical_regression_threshold"]
                )
                decision = {"verdict": verdict, "reason": ",".join(reasons) if reasons else
                            "CONFIDENCE_INTERVAL_POLICY", "aa_status": aa_status,
                            "aa_issues": aa_issues,
                            "claim_scope": "thread-count intervention, not version regression"
                            if validity["kind"] == "intervention" else "version comparison"}
            decision.update(planned_blocks=bundle["experiment"]["spec"]["blocks"],
                            attempted_runs=len(bundle["runs"]),
                            completed_runs=bundle["result"]["completed_runs"],
                            valid_blocks=bundle["result"]["complete_blocks"],
                            analyzed_blocks=len(effects), excluded_blocks=len(excluded),
                            exploratory=retrospective or len(effects) <
                            policy["confirmatory_min_complete_blocks"])
        else:
            decision = {"verdict": validity["status"], "reason": ",".join(validity["issues"])}
    except EvidenceError as exc:
        validity = {"status": exc.status, "issues": [exc.code]}
        decision = {"verdict": exc.status, "reason": exc.code}
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        validity = {"status": "INVALID", "issues": [str(exc)]}
        decision = {"verdict": "INVALID", "reason": str(exc)}
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    duration = time.perf_counter() - started
    summary = {"analysis_schema_version": ANALYSIS_SCHEMA,
               "algorithm_version": ALGORITHM_VERSION, "metric": selected,
               "verdict": decision["verdict"], "reason": decision["reason"],
               "analysis_duration_ms": round(duration * 1000, 3),
               "peak_python_allocation_bytes": peak,
               "limitations": ["Bundle hashes detect local changes, not publisher authenticity.",
                               "Paired t interval assumes approximately suitable independent block effects.",
                               "A run is a process or server session; nested samples are not independent."]}
    for name, data in (
        ("input_manifest.json", inputs), ("validity.json", validity),
        ("metric_contract.json", contract(selected)),
        ("block_effects.json", {"included": effects, "excluded": excluded}),
        ("noise_analysis.json", noise), ("statistics.json", statistics_result),
        ("decision.json", decision), ("comparison.json", summary),
    ):
        _write(output, name, data)
    return summary
