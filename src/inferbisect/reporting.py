"""Offline rendering and allowlisted portable experiment exports."""

import csv
import html
import json
import math
import re
import stat
from pathlib import Path
from typing import Any

from .comparison import compatibility, load_policy
from .evidence import _json, _sha, load_bundle
from .metrics import contract, extract
from .statistics_engine import (
    ALGORITHM_VERSION,
    aa_quality,
    block_effects,
    paired_log_interval,
    regression_scale,
)

SCHEMA = "1.0.0"
MESSAGES = {
    "INVALID": "Evidence inconsistent. Check hashes, schedule, configuration and raw records.",
    "UNTESTABLE": "Evidence unavailable. Restore readable inputs and compare again.",
    "GOOD": "Interval excludes degradation at the threshold. Monitor with the same workload.",
    "BAD": "Degradation exceeds the threshold. Check the changed variable and replicate.",
    "INCONCLUSIVE": "No performance claim. Check failed gates before interpreting even a narrow interval.",
    "STABLE": "A/A satisfied the declared quality checks. Use this configuration for matching A/B.",
}


def require(ok: Any, message: str = "INCONSISTENT_ANALYSIS") -> None:
    if not ok:
        raise ValueError(message)


def guard(path: Path) -> None:
    require(
        ".." not in path.parts
        and not any(":" in part for part in path.parts if part != path.anchor),
        "PATH_TRAVERSAL",
    )
    for p in (path.absolute(), *path.absolute().parents):
        try:
            info = p.lstat()
        except FileNotFoundError:
            continue
        require(
            not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 1024,
            "LINK_OR_REPARSE_POINT",
        )


def write(p: Path, value: Any) -> None:
    with p.open("x", encoding="utf8", newline="\n") as f:
        f.write(value if isinstance(value, str) else json.dumps(value, indent=2, allow_nan=False))


def checked(value: str, pattern: str) -> str:
    require(isinstance(value, str) and re.fullmatch(pattern, value), "UNSUPPORTED_PUBLIC_FIELD")
    return value


def numeric(obj: dict, keys: str) -> dict:
    return {k: obj[k] for k in keys.split() if type(obj.get(k)) in (int, float)}


def portable(m: dict) -> dict:
    """Rebuild paths and sources for supported public llama.cpp release assets."""
    s, r, model, e = (m[k] for k in ("source", "runtime", "model", "expected"))
    tag = checked(s["tag"], r"b\d+")
    backend = checked(e["backend"], "cpu|cuda")
    kind = checked(r["kind"], "bench|server")
    base = f"runtimes/llama.cpp/{tag}"
    sha = r"[a-f0-9]{64}"
    commit = checked(s["commit"], r"[a-f0-9]{40}")
    runtime = dict(
        kind=kind,
        executable=f"{base}/{backend}/llama-{kind}.exe",
        sha256=checked(r["sha256"], sha),
        build=dict(
            number=int(r["build"]["number"]),
            commit=checked(r["build"]["commit"], r"[a-f0-9]{9,40}"),
        ),
    )
    for key in ("dlls", "optional_dlls"):
        runtime[key] = {
            checked(k, r"(?:ggml|llama|libomp|cu|nv|mtmd)[\w.-]*\.dll"): checked(v, sha)
            for k, v in r.get(key, {}).items()
        }
    if "archive" in r:
        archive = checked(
            Path(r["archive"]).name, r"llama-b\d+-bin-win-(?:cpu|cuda-[\d.]+)-x64\.zip"
        )
        runtime.update(
            archive=f"{base}/{archive}", archive_sha256=checked(r["archive_sha256"], sha)
        )
    require(
        model["repository"] == "bartowski/Qwen2.5-0.5B-Instruct-GGUF"
        and model["sha256"] == "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653",
        "UNSUPPORTED_PUBLIC_MODEL",
    )
    return dict(
        schema_version=SCHEMA,
        source=dict(
            tag=tag, commit=commit, url=f"https://github.com/ggml-org/llama.cpp/releases/tag/{tag}"
        ),
        runtime=runtime,
        model=dict(
            repository=model["repository"],
            sha256=model["sha256"],
            revision=checked(model["revision"], r"[a-f0-9]{40}"),
            license="Apache-2.0",
            path="models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        ),
        expected=dict(
            backend=backend,
            gpu_layers=int(e["gpu_layers"]),
            full_offload=bool(e["full_offload"]),
            config=numeric(e["config"], "threads context batch ubatch"),
        ),
    )


def plan(spec: dict, kind: str) -> dict:
    fields = "threads context batch ubatch prompt_tokens generation_tokens gpu_layers"
    result: dict = dict(
        schema_version=SCHEMA,
        adapter=checked(spec["adapter"], "bench|server"),
        backend=checked(spec["backend"], "cpu|cuda"),
        comparison_kind=kind,
        blocks=int(spec["blocks"]),
        internal_repetitions=int(spec["internal_repetitions"]),
        warmup=checked(spec["warmup"], "none|internal"),
        workload=numeric(spec["workload"], fields),
        telemetry=dict(
            mode=checked(spec["telemetry"]["mode"], "disabled|nvml"),
            interval_ms=int(spec["telemetry"]["interval_ms"]),
        ),
        timeouts=numeric(spec["timeouts"], "startup request run experiment"),
        baseline_manifest="experiments/baseline.json",
        candidate_manifest="experiments/candidate.json",
    )
    if kind == "intervention":
        result["candidate_workload"] = numeric(spec["candidate_workload"], fields)
        result["intentional_difference"] = {
            "threads": [result[k]["threads"] for k in ("workload", "candidate_workload")]
        }
    return result


def chart(title: str, points: list[float]) -> str:
    if not points:
        return ""
    low, high = min(points), max(points)
    dots = "".join(
        f'<circle cx="{20 + i * 560 / max(1, len(points) - 1):.2f}" cy="{95 - 80 * (v - low) / (high - low or 1):.2f}" r="3"><title>{i + 1}: {v:.5g}</title></circle>'
        for i, v in enumerate(points)
    )
    return f'<p>{html.escape(title)} (left to right, range {low:.4g} to {high:.4g})</p><svg viewBox="0 0 600 110" width="600" fill="#176882">{dots}</svg>'


def locate(path: Path | None, digest: str, policy: bool = False) -> Path:
    checked(digest, r"[a-f0-9]{64}")
    options = (
        [path]
        if path
        else list(
            Path("experiments" if policy else "evidence").glob(
                "*/comparison_policy*.json" if policy else "*/*/bundle_manifest.json"
            )
        )
    )
    for p in options:
        if path and not policy:
            p = p / "bundle_manifest.json"
        guard(p)
        if p.is_file() and _sha(p) == digest:
            return p if policy else p.parent
    raise ValueError("Provide matching --policy" if policy else "Provide matching --bundle")


def generate(
    comparison: Path, out: Path, fmt: str, bundle: Path | None = None, policy: Path | None = None
) -> dict:
    guard(out)
    guard(comparison)
    require(fmt in ("markdown", "html", "reproduction"))

    def get(name: str) -> Any:
        p = comparison / (name + ".json")
        guard(p)
        return _json(p)

    c, d, v, inputs, stats, blocks, noise, mc = map(
        get,
        (
            "comparison",
            "decision",
            "validity",
            "input_manifest",
            "statistics",
            "block_effects",
            "noise_analysis",
            "metric_contract",
        ),
    )
    verdict = c["verdict"]
    metric = c["metric"]
    require(
        c["analysis_schema_version"] == SCHEMA
        and c["algorithm_version"] == ALGORITHM_VERSION
        and mc == contract(metric)
        and verdict in MESSAGES
        and verdict == d["verdict"]
        and c["reason"] == d["reason"]
    )
    valid = verdict not in ("INVALID", "UNTESTABLE")
    require(v["status"] == ("VALID" if valid else verdict))
    reason = (
        checked(c["reason"], r"[A-Z0-9_ :,a-z.-]+")
        if valid
        else "See local validity.json for diagnostics"
    )
    if fmt == "reproduction":
        reason = ", ".join(
            x
            for x in reason.split(",")
            if x
            in {
                "CONFIDENCE_INTERVAL_POLICY",
                "AA_STABLE",
                "AA_QUALITY_INSUFFICIENT",
                "AA_QUALITY_NOT_ESTABLISHED",
                "INSUFFICIENT_COMPLETE_BLOCKS",
                "HARDWARE_IDENTITY_UNVERIFIED",
                "RETROSPECTIVE_EXPLORATORY",
                "INCOMPLETE_OR_FAILED_BLOCKS",
                "AA_EXPLORATORY_OR_INCOMPLETE",
                "CANDIDATE_CONDITION_AA_UNVERIFIED",
                "INCOMPLETE_ENVIRONMENT_EVIDENCE",
            }
        )
    lines = [
        f"InferBisect | {verdict}",
        MESSAGES[verdict],
        f"Validity {v['status']} | {reason}",
        f"Primary {metric} ({mc['unit']}, {mc['direction']} is better)",
    ]
    graphs = ""
    export = fmt == "reproduction"
    if not valid:
        require(not export, "INVALID_OR_UNTESTABLE_EVIDENCE")
        lines.append("Local reason " + re.sub(r"[^A-Za-z0-9_ :,.-]", "?", str(c["reason"]))[:160])
    else:
        bp = locate(bundle, inputs["bundle_manifest_sha256"])
        pp = locate(policy, inputs["policy_sha256"], True)
        guard(bp)
        for file in bp.rglob("*"):
            guard(file)
        b = load_bundle(bp)
        pol = load_policy(pp)
        require(
            pol["primary_metric"] == metric
            and b["bundle_index_sha256"] == inputs["bundle_manifest_sha256"]
        )
        spec = b["experiment"]["spec"]
        kind = v["kind"]
        check = compatibility(b, metric)
        require(check["status"] == "VALID" and check["kind"] == kind)
        included, excluded = block_effects(b, metric)
        require(
            blocks == dict(included=included, excluded=excluded)
            and len(included) == d["analyzed_blocks"]
            and len(excluded) == d["excluded_blocks"]
            and len(b["runs"]) == d["attempted_runs"]
            and b["result"]["completed_runs"] == d["completed_runs"]
        )
        interval = stats["interval"]
        reg = stats["regression"]
        require(interval["n_blocks"] == len(included) and reg["direction"] == mc["direction"])
        expected = paired_log_interval(
            [x["log_contrast"] for x in included], pol["confidence_level"]
        )
        require(
            interval == expected and reg == regression_scale(expected, metric),
            "STATISTICS_MISMATCH",
        )
        if kind == "aa":
            require(noise == aa_quality(b, metric, included, expected, pol), "AA_DATA_MISMATCH")
        if noise:
            require(
                type(noise["within_arm_cv"]) is dict
                and type(noise["checks"]) is dict
                and (noise["ratio_ci"] is None or type(noise["ratio_ci"]) is list)
            )
            require(
                noise["status"] in ("STABLE", "INCONCLUSIVE")
                and set(noise["checks"])
                <= set(
                    "sufficient_blocks two_sided_ci_inside_tolerance within_arm_cv temporal_drift order_effect outliers multimodal".split()
                )
                and all(type(x) is bool for x in noise["checks"].values())
                and set(noise["within_arm_cv"]) == {"A", "B"}
            )
            for x in [
                *noise["within_arm_cv"].values(),
                *(noise["ratio_ci"] or []),
                noise["temporal_drift_fraction"],
                noise["order_effect_fraction"],
            ]:
                require(x is None or type(x) in (float, int))
        if verdict in ("GOOD", "BAD"):
            require(
                check["confirmatory_hardware"]
                and not d["exploratory"]
                and d["aa_status"] == "STABLE"
                and inputs.get("aa_bundle_manifest_sha256")
                and len(noise["checks"]) == 7
            )
            require(kind=="version" and not check["unverified"] and b["result"]["status"]=="COMPLETE")
            bounds = reg["ci_pct"]
            threshold = pol["practical_regression_threshold"] * 100
            require(bounds[1] < threshold if verdict == "GOOD" else bounds[0] > threshold)
        if verdict in ("GOOD", "BAD", "STABLE"):
            require(
                not excluded
                and noise["status"] == "STABLE"
                and all(noise["checks"].values())
                and len(included) >= pol["confirmatory_min_complete_blocks"]
                and ((kind == "aa") == (verdict == "STABLE"))
            )
        require(type(d["completed_runs"]) is int and type(d["exploratory"]) is bool)
        config = plan(spec, kind)
        env = b["environment"]
        hardware = dict(
            cpu_count=int(env["cpu_count"]) if env.get("cpu_count") else None,
            architecture=env.get("machine")
            if env.get("machine") in ("AMD64", "x86_64", "arm64")
            else None,
            os="Windows" if str(env.get("os")).startswith("Windows") else None,
        )
        public = {k: portable(b["manifests"][k]) for k in ("baseline", "candidate")}
        lines.extend(
            [
                f"Experiment {kind} | {config['adapter']} {config['backend']} | {hardware}",
                f"Configuration {config['workload']} | warmup {config['warmup']} | repetitions {config['internal_repetitions']} | telemetry {config['telemetry']}",
            ]
        )
        if kind == "intervention":
            lines.append(f"Configuration effect only {config['intentional_difference']}")
        for arm, m in public.items():
            lines.append(
                f"{arm} {m['source']['tag']} commit {m['source']['commit']} executable SHA256 {m['runtime']['sha256']}"
            )
        lines.extend(
            [
                f"Model {public['baseline']['model']['repository']} SHA256 {public['baseline']['model']['sha256']}",
                f"Runs {d['completed_runs']}/{len(b['schedule'])} complete | blocks {len(included)}/{spec['blocks']} | excluded {excluded}",
                f"Descriptive results | B/A {interval['estimate_ratio']} | positive degradation means worse",
                f"Degradation {reg['estimate_pct']} % | {100 * pol['confidence_level']:g}% CI {reg['ci_pct']} % | threshold {100 * pol['practical_regression_threshold']:g}%",
                f"Decision scope {'exploratory' if d['exploratory'] else 'quality assessment' if kind == 'aa' else 'confirmatory verdict' if verdict in ('GOOD', 'BAD') else 'no confirmatory claim'}",
            ]
        )
        if reg["ci_pct"]:
            lines.insert(
                3,
                f"Degradation {reg['estimate_pct']:+.2f}% | CI [{reg['ci_pct'][0]:+.2f}%, {reg['ci_pct'][1]:+.2f}%]",
            )
        if noise:
            lines.append(
                f"A/A {noise['status']} | CV fractions {noise['within_arm_cv']} limit {pol['aa_max_within_arm_cv']} | ratio CI {noise['ratio_ci']} tolerance {pol['aa_tolerance']}"
            )
            lines.append(
                f"Checks {noise['checks']} | drift {noise['temporal_drift_fraction']} | order {noise['order_effect_fraction']}"
            )
            if noise["status"] != "STABLE":
                lines.append(
                    "Check background load and drift. Repeat a predeclared independent A/A before A/B."
                )
        else:
            lines.append("A/A unavailable. Supply a matching independent A/A bundle.")
        lines.extend(
            [
                f"Unverified {check['unverified']}",
                "Assumes independent block effects suitable for a paired t interval. Local hashes do not establish authenticity.",
                f"Bundle SHA256 {inputs['bundle_manifest_sha256']} | policy SHA256 {inputs['policy_sha256']}",
                "Review manifests and assets, run inferbisect run with the original plan, then compare using the same policy and matching A/A. See reproduction README.md.",
                "Execution order | arm | primary | prompt tokens/s | generation tokens/s",
            ]
        )
        rows = []
        prefix = (
            "bench"
            if spec["adapter"] == "bench"
            else "server." + ("repeated" if ".repeated." in metric else "first")
        )
        for run in b["runs"]:
            if run["state"] != "COMPLETED":
                lines.append(f"{run['run_id']} {run['state']}")
                continue
            row = dict(
                block_id=run["block_id"],
                run_id=run["run_id"],
                arm=run["label"],
                metric=metric,
                unit=mc["unit"],
                value=extract(run, metric),
                prompt_tps=extract(run, prefix + ".prompt_tps"),
                generation_tps=extract(run, prefix + ".generation_tps"),
            )
            rows.append(row)
            lines.append(
                " | ".join(
                    str(row[k]) for k in ("run_id", "arm", "value", "prompt_tps", "generation_tps")
                )
            )
        for k in ("prompt_tps", "generation_tps"):
            graphs += chart(prefix + "." + k + " by completed run (tokens/s)", [r[k] for r in rows])
        ratios = [math.exp(item["log_contrast"]) for item in included]
        lines.append(f"Block B/A in included order {ratios}")
        graphs += chart("Block B/A", ratios)
        if reg["ci_pct"]:
            graphs += chart(
                "Degradation % (lower, estimate, upper, threshold)",
                [
                    reg["ci_pct"][0],
                    reg["estimate_pct"],
                    reg["ci_pct"][1],
                    100 * pol["practical_regression_threshold"],
                ],
            )
        if noise:
            graphs += chart(
                "A/A CV (A, B, limit)",
                [
                    x
                    for x in [*noise["within_arm_cv"].values(), pol["aa_max_within_arm_cv"]]
                    if x is not None
                ],
            )
        for src in (bp, pp):
            require(not out.resolve().is_relative_to(src.resolve()), "OUTPUT_INSIDE_INPUT")
    require(not out.resolve().is_relative_to(comparison.resolve()), "OUTPUT_INSIDE_INPUT")
    if not valid and bundle:
        require(not out.resolve().is_relative_to(bundle.resolve()), "OUTPUT_INSIDE_INPUT")
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "explanation.json",
        dict(
            schema_version=SCHEMA,
            verdict=verdict,
            meaning=MESSAGES[verdict],
            validity=v["status"],
            reason=reason,
            quality_checks=noise["checks"] if valid and noise else None,
            evidence=["decision.json", "validity.json", "statistics.json", "noise_analysis.json"],
            actions=[
                line
                for line in lines
                if line.startswith(("Check background", "A/A unavailable", "Review manifests"))
            ],
        ),
    )
    body = "\n".join(lines)
    if fmt == "html":
        write(
            out / "report.html",
            '<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'"><title>InferBisect</title><style>body{max-width:960px;margin:auto;font:16px system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.65}</style><h1>InferBisect</h1><pre>'
            + html.escape(body)
            + "</pre>"
            + graphs,
        )
    else:
        write(
            out / "report.md",
            "# InferBisect\n\n" + "\n".join("    " + line for line in body.splitlines()) + "\n",
        )
    if export:
        package(out, public, config, hardware, pol, rows, verdict, reg, inputs, kind)
    return dict(status="CREATED", out=str(out), verdict=verdict, format=fmt)


def package(
    out: Path,
    public: dict,
    config: dict,
    hardware: dict,
    pol: dict,
    rows: list,
    verdict: str,
    reg: dict,
    inputs: dict,
    kind: str,
) -> None:
    (out / "experiments").mkdir()
    (out / "evidence").mkdir()
    for arm, m in public.items():
        write(out / "experiments" / (arm + ".json"), m)
    write(
        out / "manifest.json",
        dict(schema_version=SCHEMA, assets=public, bundle_sha256=inputs["bundle_manifest_sha256"]),
    )
    write(out / "environment.json", hardware)
    write(out / "experiment.json", config)
    write(
        out / "comparison.json",
        dict(
            schema_version=SCHEMA,
            verdict=verdict,
            metric=pol["primary_metric"],
            degradation_pct=reg["estimate_pct"],
            ci_pct=reg["ci_pct"],
        ),
    )
    policy = numeric(
        pol,
        "confidence_level practical_regression_threshold aa_tolerance aa_max_within_arm_cv aa_max_temporal_drift aa_max_order_effect aa_multimodal_gap_fraction aa_outlier_modified_z confirmatory_min_complete_blocks exploratory_min_complete_blocks",
    )
    policy.update(
        schema_version=SCHEMA,
        algorithm_version=ALGORITHM_VERSION,
        primary_metric=pol["primary_metric"],
    )
    write(out / "policy.json", policy)
    write(out / "evidence/runs.json", dict(schema_version=SCHEMA, runs=rows))
    with (out / "evidence/runs.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames="block_id run_id arm metric unit value prompt_tps generation_tps".split()
        )
        writer.writeheader()
        writer.writerows(rows)
    commands = [
        "inferbisect validate --config experiments/baseline.json",
        "inferbisect validate --config experiments/candidate.json",
    ]
    if kind != "aa":
        aa = {
            k: v
            for k, v in config.items()
            if k not in ("candidate_workload", "intentional_difference")
        }
        aa.update(comparison_kind="aa", candidate_manifest="experiments/baseline.json")
        write(out / "aa.json", aa)
        commands += [
            "inferbisect run --config aa.json --out new-aa",
            "inferbisect compare --bundle new-aa --policy policy.json --aa --out quality",
        ]
    commands += [
        "inferbisect run --config experiment.json --out new-run",
        "inferbisect compare --bundle new-run --policy policy.json --out analysis "
        + ("--aa" if kind == "aa" else "--aa-bundle new-aa"),
        "inferbisect report --comparison analysis --bundle new-run --policy policy.json --out rendered",
    ]
    write(
        out / "README.md",
        """# Reproduction with InferBisect 0.4.1

Review every file for private information before sharing. Redaction is not guaranteed.
This directory contains derived independent process/session rows, not private raw evidence.
Obtain the release archives from the GitHub URLs in manifest.json and the model from
https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF at the recorded revision.
Place archives, extracted files and GGUF at the relative manifest paths. Verify hashes.
Use Windows and matching hardware. Run from this directory in a fresh working copy.
Review commands individually. Stop before A/B if A/A is not STABLE. A new dataset can differ.
Exit 23 means inconclusive. Exported rows preserve block pairing, not internal samples.

~~~text
"""
        + "\n".join(commands)
        + "\n~~~\n",
    )
    write(
        out / "checksums.sha256",
        "".join(
            f"{_sha(p)}  {p.relative_to(out).as_posix()}\n"
            for p in sorted(out.rglob("*"))
            if p.is_file()
        ),
    )
