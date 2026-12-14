"""Sequential ABBA execution and append-only evidence bundle."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .adapters import PROMPT, run_bench, run_server
from .cli import _sanitize
from .experiment import load_experiment, schedule
from .gate import evaluate

SCHEMA = "1.0.0"


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _power_plan() -> str | None:
    try:
        result = subprocess.run([str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "powercfg.exe"), "/getactivescheme"], capture_output=True,
                                text=True, timeout=3, check=False)
        match = re.search(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", result.stdout, re.I)
        return match.group(0).lower() if result.returncode == 0 and match else None
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None


def _write_new(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    if path.exists():
        raise FileExistsError(path)
    os.replace(temporary, path)


class Bundle:
    def __init__(self, path: Path, root: Path) -> None:
        self.path = path
        self.root = root
        path.mkdir(parents=True, exist_ok=False)
        for name in ("identity", "runs", "raw", "telemetry", "normalized"):
            (path / name).mkdir()
        self.events = path / "events.jsonl"
        self.events.touch(exist_ok=False)

    def event(self, run_id: str | None, state: str, reason: str | None = None) -> None:
        row = {
            "schema_version": SCHEMA,
            "run_id": run_id,
            "state": state,
            "reason": reason,
            "utc": _utc(),
            "monotonic_ns": time.monotonic_ns(),
        }
        with self.events.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def write(self, relative: str, data: Any) -> None:
        _write_new(self.path / relative, _sanitize(data, self.root))

    def finalize(self) -> dict[str, Any]:
        entries = []
        for path in sorted(self.path.rglob("*")):
            if path.is_file() and path.name != "bundle_manifest.json":
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                entries.append(
                    {
                        "path": path.relative_to(self.path).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": digest.hexdigest(),
                    }
                )
        result = {
            "schema_version": SCHEMA,
            "generated_utc": _utc(),
            "files": entries,
            "private_raw": True,
        }
        self.write("bundle_manifest.json", result)
        return result


def _preflight(manifest: dict[str, Any], root: Path) -> dict[str, Any]:
    result = evaluate(manifest, root, do_probe=False)
    artifact_checks = [c for c in result["checks"] if c["id"].startswith("artifact.")]
    bad = [c for c in artifact_checks if c["status"] != "VALID"]
    return {
        "status": "VALID"
        if not bad
        else ("INVALID" if any(c["status"] == "INVALID" for c in bad) else "UNTESTABLE"),
        "checks": artifact_checks,
        "artifact_hashes": result["artifact_hashes"],
    }


def _artifact_consistency(pre: dict[str, Any], post: dict[str, Any]) -> list[str]:
    changes: list[str] = []
    for label, before in pre["artifact_hashes"].items():
        after = post["artifact_hashes"].get(label, {})
        if (
            before.get("status") != "VALID"
            or after.get("status") != "VALID"
            or before.get("observed_sha256") != after.get("observed_sha256")
            or before.get("file_identity") != after.get("file_identity")
        ):
            changes.append(label)
    return changes


def run_experiment(config: Path, root: Path, output: Path) -> dict[str, Any]:
    spec, baseline, candidate = load_experiment(config, root)
    if spec["adapter"] == "server":
        spec = {**spec, "request_config": {"temperature": 0, "seed": 123,
                "ignore_eos": True, "cache_prompt": False, "stream": False,
                "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest()}}
    bundle = Bundle(output, root)
    exp_id = str(uuid.uuid4())
    rows = schedule(spec["blocks"])
    bundle.write(
        "experiment.json",
        {"schema_version": SCHEMA, "experiment_id": exp_id, "spec": spec, "started_utc": _utc()},
    )
    bundle.write(
        "manifest.json", {"schema_version": SCHEMA, "baseline": baseline, "candidate": candidate}
    )
    bundle.write("schedule.json", {"schema_version": SCHEMA, "runs": rows})
    bundle.write(
        "environment.json",
        {
            "schema_version": SCHEMA,
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "cpu_model": platform.processor(),
            "machine": platform.machine(),
            "host_fingerprint": hashlib.sha256(platform.node().encode()).hexdigest(),
            "power_plan": _power_plan(),
        },
    )
    bundle.event(None, "STARTED")
    deadline = time.monotonic() + spec["timeouts"]["experiment"]
    completed = 0
    failures = 0
    cancelled = False
    for row in rows:
        run_id = row["run_id"]
        manifest = baseline if row["label"] == "A" else candidate
        if time.monotonic() >= deadline:
            bundle.event(run_id, "FAILED", "EXPERIMENT_BUDGET_EXHAUSTED")
            bundle.write(
                f"runs/{run_id}.json",
                {
                    "state": "FAILED",
                    "reason": "EXPERIMENT_BUDGET_EXHAUSTED",
                    "run_id": run_id,
                    "block_id": row["block_id"],
                },
            )
            failures += 1
            continue
        bundle.event(run_id, "VALIDATING")
        pre = _preflight(manifest, root)
        bundle.write(f"identity/{run_id}.pre.json", pre)
        if pre["status"] != "VALID":
            state = "INVALID" if pre["status"] == "INVALID" else "FAILED"
            bundle.event(run_id, state, "PREFLIGHT_FAILED")
            bundle.write(
                f"runs/{run_id}.json",
                {
                    "state": state,
                    "reason": "PREFLIGHT_FAILED",
                    "run_id": run_id,
                    "block_id": row["block_id"],
                },
            )
            failures += 1
            continue
        bundle.event(run_id, "STARTING")

        def transition(state: str) -> None:
            bundle.event(run_id, state)

        try:
            adapter = run_bench if spec["adapter"] == "bench" else run_server
            run_spec = {**spec, "_absolute_deadline_monotonic": deadline}
            if row["label"] == "B" and "candidate_workload" in spec:
                run_spec["workload"] = spec["candidate_workload"]
            observed = adapter(
                manifest,
                root,
                run_spec,
                bundle.path / "raw",
                run_id,
                spec["telemetry"]["mode"],
                transition,
            )
            bundle.event(run_id, "FINALIZING")
            post = evaluate(manifest, root, probe_result=observed["probe"])
            changed = _artifact_consistency(pre, post)
            if changed:
                post["checks"].append(
                    {
                        "id": "artifact.consistency",
                        "expected": "same file identity and digest before/after run",
                        "observed": changed,
                        "status": "INVALID",
                        "reason": "ARTIFACT_CHANGED_DURING_RUN",
                        "source": "pre_post_hash_and_file_identity",
                    }
                )
                post["status"] = "INVALID"
            bundle.write(f"identity/{run_id}.post.json", post)
            state = (
                "COMPLETED"
                if post["status"] == "VALID"
                else ("INVALID" if post["status"] == "INVALID" else "FAILED")
            )
            if observed.get("reason") in (
                "EXECUTION_TIMEOUT",
                "REQUEST_TIMEOUT",
                "READINESS_TIMEOUT",
            ):
                state = "TIMED_OUT"
            record = {
                "schema_version": SCHEMA,
                "experiment_id": exp_id,
                "run_id": run_id,
                "block_id": row["block_id"],
                "label": row["label"],
                "adapter": spec["adapter"],
                "runtime_tag": manifest["source"]["tag"],
                "runtime_sha256": manifest["runtime"]["sha256"],
                "model_sha256": manifest["model"]["sha256"],
                "state": state,
                "identity_status": post["status"],
                "reason": "ARTIFACT_CHANGED_DURING_RUN" if changed else observed.get("reason"),
                "artifact_consistency": changed,
                "pid": observed.get("pid"),
                "process_creation_time": observed.get("process_creation_time"),
                "expected_executable": observed.get("expected_executable"),
                "observed_executable": observed["probe"].get("modules", {}).get("image"),
                "job_assignment": observed.get("job_assignment"),
                "cleanup": observed.get("cleanup"),
                "duration_s": observed.get("duration_s"),
                "exit_code": observed.get("exit_code"),
                "exit_reason": observed.get("exit_reason"),
                "metrics": observed.get("metrics"),
                "telemetry": observed.get("telemetry"),
                "raw_paths": observed.get("raw_paths"),
                "observed_device": observed["probe"].get("device_name"),
                "observed_offload": observed["probe"].get("offload"),
                "observed_backend": observed["probe"].get("response",{}).get("backend_reported") or observed["probe"].get("device_log"),
                "effective_config": observed["probe"].get("observed_config"),
            }
            bundle.write(f"runs/{run_id}.json", record)
            if state == "COMPLETED":
                bundle.write(
                    f"normalized/{run_id}.json",
                    {
                        "schema_version": SCHEMA,
                        "run_id": run_id,
                        "block_id": row["block_id"],
                        "metrics": observed["metrics"],
                        "independent_observation": "process"
                        if spec["adapter"] == "bench"
                        else "session",
                    },
                )
                completed += 1
            else:
                failures += 1
            bundle.event(run_id, state, observed.get("reason"))
        except KeyboardInterrupt:
            cancelled = True
            failures += 1
            bundle.event(run_id, "CANCELLED", "KEYBOARD_INTERRUPT")
            bundle.write(
                f"runs/{run_id}.json",
                {
                    "state": "CANCELLED",
                    "run_id": run_id,
                    "block_id": row["block_id"],
                    "reason": "KEYBOARD_INTERRUPT",
                },
            )
            break
        except Exception as exc:
            failures += 1
            bundle.event(run_id, "FAILED", type(exc).__name__)
            bundle.write(
                f"runs/{run_id}.json",
                {
                    "state": "FAILED",
                    "run_id": run_id,
                    "block_id": row["block_id"],
                    "reason": type(exc).__name__,
                },
            )
    status = "CANCELLED" if cancelled else ("COMPLETE" if completed == len(rows) else "PARTIAL")
    result = {
        "schema_version": SCHEMA,
        "experiment_id": exp_id,
        "status": status,
        "completed_runs": completed,
        "failed_runs": failures,
        "planned_runs": len(rows),
        "complete_blocks": sum(
            all((output / "normalized" / f"b{block:03d}-r{i}.json").exists() for i in range(4))
            for block in range(spec["blocks"])
        ),
        "finished_utc": _utc(),
        "performance_verdict": None,
    }
    bundle.write("result.json", result)
    bundle.event(None, status)
    bundle.finalize()
    return result
