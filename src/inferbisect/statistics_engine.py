"""Paired log-contrast analysis over independent ABBA blocks."""

from __future__ import annotations

import math
import statistics
from typing import Any

from scipy.stats import t

from .metrics import METRICS, extract

ALGORITHM_VERSION = "paired-log-t-1"


def block_effects(bundle: dict[str, Any], metric: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_id = {run["run_id"]: run for run in bundle["runs"]}
    effects: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for index in range(bundle["experiment"]["spec"]["blocks"]):
        rows = bundle["schedule"][index * 4:index * 4 + 4]
        available = [by_id.get(row["run_id"]) for row in rows]
        if any(run is None or run["state"] != "COMPLETED" for run in available):
            excluded.append({"block_id": f"block-{index:03d}", "reason": "INCOMPLETE_BLOCK",
                             "run_states": [run["state"] if run else "NOT_ATTEMPTED" for run in available]})
            continue
        values = [(row["label"], extract(run, metric), row["run_id"])
                  for row, run in zip(rows, available) if run is not None]
        a = [math.log(value) for label, value, _ in values if label == "A"]
        b = [math.log(value) for label, value, _ in values if label == "B"]
        if len(a) != 2 or len(b) != 2:
            raise ValueError("UNBALANCED_BLOCK")
        effects.append({
            "block_id": f"block-{index:03d}",
            "run_ids": [run_id for _, _, run_id in values],
            "run_values": [value for _, value, _ in values],
            "mean_log_a": statistics.fmean(a),
            "mean_log_b": statistics.fmean(b),
            "log_contrast": statistics.fmean(b) - statistics.fmean(a),
        })
    return effects, excluded


def paired_log_interval(contrasts: list[float], confidence: float) -> dict[str, Any]:
    if not 0 < confidence < 1 or not all(math.isfinite(v) for v in contrasts):
        raise ValueError("INVALID_STATISTICAL_INPUT")
    n = len(contrasts)
    if n < 2:
        return {"n_blocks": n, "estimate_ratio": math.exp(contrasts[0]) if n else None,
                "ratio_ci": None, "df": None, "log_sd": None}
    mean = statistics.fmean(contrasts)
    sd = statistics.stdev(contrasts)
    critical = float(t.ppf((1 + confidence) / 2, n - 1))
    if not math.isfinite(critical):
        raise ValueError("INVALID_T_QUANTILE")
    margin = critical * sd / math.sqrt(n)
    try:
        estimate = math.exp(mean)
        lower = math.exp(mean - margin)
        upper = math.exp(mean + margin)
    except OverflowError as exc:
        raise ValueError("RATIO_NUMERIC_RANGE") from exc
    if not all(math.isfinite(v) and v > 0 for v in (estimate, lower, upper)):
        raise ValueError("RATIO_NUMERIC_RANGE")
    return {"n_blocks": n, "df": n - 1, "log_mean": mean, "log_sd": sd,
            "t_critical": critical, "confidence_level": confidence,
            "estimate_ratio": estimate, "ratio_ci": [lower, upper],
            "estimand": "geometric mean of block B/A ratios"}


def regression_scale(interval: dict[str, Any], metric: str) -> dict[str, Any]:
    if metric not in METRICS:
        raise ValueError("UNKNOWN_METRIC")
    ratio = interval["estimate_ratio"]
    bounds = interval["ratio_ci"]
    direction = METRICS[metric].direction
    if ratio is None or bounds is None:
        return {"estimate_pct": None, "ci_pct": None, "direction": direction}
    if direction == "higher":
        estimate = 100 * (1 - ratio)
        ci = [100 * (1 - bounds[1]), 100 * (1 - bounds[0])]
    else:
        estimate = 100 * (ratio - 1)
        ci = [100 * (bounds[0] - 1), 100 * (bounds[1] - 1)]
    return {"estimate_pct": estimate, "ci_pct": ci, "direction": direction,
            "positive_means": "candidate worse"}


def verdict_from_interval(regression: dict[str, Any], threshold: float) -> str:
    bounds = regression["ci_pct"]
    if bounds is None:
        return "INCONCLUSIVE"
    practical_pct = threshold * 100
    if any(math.isclose(x,practical_pct,rel_tol=1e-12,abs_tol=1e-12) for x in bounds):
        return "INCONCLUSIVE"
    if bounds[1] < practical_pct:
        return "GOOD"
    if bounds[0] > practical_pct:
        return "BAD"
    return "INCONCLUSIVE"


def aa_quality(bundle: dict[str, Any], metric: str, effects: list[dict[str, Any]],
               interval: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    by_id = {run["run_id"]: run for run in bundle["runs"]}
    ordered = [by_id[row["run_id"]] for row in bundle["schedule"]
               if row["run_id"] in by_id and by_id[row["run_id"]]["state"] == "COMPLETED"]
    values = [extract(run, metric) for run in ordered]
    arm_values = {
        label: [extract(run, metric) for run in ordered if run["label"] == label]
        for label in ("A", "B")
    }
    cv = {label: statistics.stdev(v) / statistics.fmean(v) if len(v) >= 2 else None
          for label, v in arm_values.items()}
    half = len(values) // 2
    drift = math.exp(statistics.fmean(map(math.log, values[half:])) -
                     statistics.fmean(map(math.log, values[:half]))) - 1 if half else None
    order_effects = []
    for index in range(bundle["experiment"]["spec"]["blocks"]):
        rows = bundle["schedule"][index * 4:index * 4 + 4]
        if all(row["run_id"] in by_id and by_id[row["run_id"]]["state"] == "COMPLETED"
               for row in rows):
            v = [extract(by_id[row["run_id"]], metric) for row in rows]
            order_effects.append((math.log(v[2]) + math.log(v[3]) -
                                  math.log(v[0]) - math.log(v[1])) / 2)
    order_effect = math.exp(statistics.fmean(order_effects)) - 1 if order_effects else None
    median = statistics.median(values) if values else 0.0
    mad = statistics.median(abs(v - median) for v in values) if values else None
    outliers = [] if not mad else [i for i, v in enumerate(values)
                                   if abs(0.6745 * (v - median) / mad) >
                                   policy["aa_outlier_modified_z"]]
    sorted_values = sorted(values)
    multimodal = False
    if len(sorted_values) >= 6 and median:
        gaps = [sorted_values[i + 1] - sorted_values[i] for i in range(len(sorted_values) - 1)]
        multimodal = any(gap > policy["aa_multimodal_gap_fraction"] * median and
                         i >= 1 and len(sorted_values) - i - 1 >= 2
                         for i, gap in enumerate(gaps))
    bounds = interval["ratio_ci"]
    tolerance = policy["aa_tolerance"]
    checks = {
        "sufficient_blocks": len(effects) >= policy["confirmatory_min_complete_blocks"],
        "two_sided_ci_inside_tolerance": bool(bounds and bounds[0] > 1 - tolerance and
                                             bounds[1] < 1 + tolerance),
        "within_arm_cv": all(v is not None and v <= policy["aa_max_within_arm_cv"]
                             for v in cv.values()),
        "temporal_drift": drift is not None and abs(drift) <= policy["aa_max_temporal_drift"],
        "order_effect": order_effect is not None and
                        abs(order_effect) <= policy["aa_max_order_effect"],
        "outliers": not outliers,
        "multimodal": not multimodal,
    }
    return {"status": "STABLE" if all(checks.values()) else "INCONCLUSIVE",
            "checks": checks, "within_arm_cv": cv, "temporal_drift_fraction": drift,
            "order_effect_fraction": order_effect, "outlier_run_positions": outliers,
            "multimodal": multimodal, "ratio_ci": bounds,
            "completed_blocks": len(effects), "independent_runs": len(values)}
