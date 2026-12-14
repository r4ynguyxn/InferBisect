"""Two bounded llama.cpp workload adapters. Each observation is one owned process."""

from __future__ import annotations

import json
import math
import re
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from .integrity import resolve_inside
from .lifecycle import ManagedProcess
from .modules import observe
from .probe import (
    _child_env,
    _http,
    _other_listener,
    _owns_port,
    _port,
    parse_build,
    parse_config,
    parse_offload,
)
from .telemetry import TelemetryCollector

PROMPT = (
    "This is a public deterministic benchmark prompt. Continue the sequence: "
    "red, blue, green, yellow, orange, purple, white, black, silver, gold."
)


def _read(path: Path, limit: int = 2_000_000) -> tuple[str, bool]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    return data[:limit].decode("utf-8", "replace"), size > limit


def _observe_union(
    pid: int, created: float, exe: Path, previous: dict[str, Any] | None
) -> dict[str, Any]:
    current = observe(pid, created, exe)
    if current["status"] != "VALID":
        if current.get("reason") in ("PID_REUSED", "EXECUTABLE_PATH_MISMATCH"):
            return current
        return previous or current
    if previous and previous.get("status") == "VALID":
        current["modules"] = sorted(set(previous["modules"]) | set(current["modules"]))
    return current


def _probe_from_logs(
    manifest: dict[str, Any],
    stdout: str,
    stderr: str,
    modules: dict[str, Any] | None,
    props: dict[str, Any] | None,
    response: dict[str, Any] | None,
    status: str,
    reason: str | None,
    truncated: bool,
) -> dict[str, Any]:
    kind = manifest["runtime"]["kind"]
    build = parse_build(props or {}, stderr)
    observed_config = parse_config(stderr, props or {})
    device_log = {
        "cuda": bool(re.search(r"common_param:\s+- CUDA\d+", stderr))
        if kind == "server"
        else "loaded CUDA backend" in stderr,
        "cpu": bool(re.search(r"common_param:\s+- CPU\s", stderr))
        if kind == "server"
        else "loaded CPU backend" in stderr,
    }
    device_match = re.search(r"common_param:\s+- CUDA\d+\s+: (.+?) \(", stderr)
    probe: dict[str, Any] = {
        "status": status,
        "reason": reason,
        "build": build,
        "offload": parse_offload(stderr),
        "observed_config": observed_config,
        "device_log": device_log,
        "device_name": device_match.group(1) if device_match else None,
        "modules": modules or {"status": "UNTESTABLE", "reason": "MODULE_ENUMERATION_UNAVAILABLE"},
        "props": props or {},
        "response": response or {},
        "raw": {"stdout_truncated": truncated, "stderr_truncated": truncated},
    }
    if kind == "bench":
        try:
            rows = json.loads(stdout)
            first = rows[0]
            probe["build"] = {
                "number": first.get("build_number"),
                "commit": first.get("build_commit"),
                "source": "bench_json",
            }
            probe["props"] = {"model_path": first.get("model_filename")}
            probe["observed_config"] = {
                "threads": first.get("n_threads"),
                "batch": first.get("n_batch"),
                "ubatch": first.get("n_ubatch"),
            }
            probe["device_name"] = first.get("gpu_info") or None
            probe["response"] = {
                "backend_reported": first.get("backends"),
                "requested_gpu_layers_reported": first.get("n_gpu_layers"),
            }
        except (ValueError, KeyError, IndexError, TypeError):
            pass
    return probe


def run_bench(
    manifest: dict[str, Any],
    root: Path,
    spec: dict[str, Any],
    raw_dir: Path,
    run_id: str,
    telemetry_mode: str,
    transition: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    workload = spec["workload"]
    exe = resolve_inside(root, manifest["runtime"]["executable"])
    model = resolve_inside(root, manifest["model"]["path"])
    stdout_path = raw_dir / f"{run_id}.stdout.json"
    stderr_path = raw_dir / f"{run_id}.stderr.txt"
    telemetry_path = raw_dir.parent / "telemetry" / f"{run_id}.jsonl"
    args = [
        str(exe),
        "-m",
        str(model),
        "-p",
        str(workload["prompt_tokens"]),
        "-n",
        str(workload["generation_tokens"]),
        "-b",
        str(workload["batch"]),
        "-ub",
        str(workload["ubatch"]),
        "-t",
        str(workload["threads"]),
        "-r",
        str(spec["internal_repetitions"]),
        "-o",
        "json",
        "-ngl",
        str(workload["gpu_layers"]),
        "-fa",
        "off",
        "-v",
    ]
    if spec["warmup"] == "none":
        args.append("--no-warmup")
    collector = TelemetryCollector(telemetry_mode, telemetry_path, spec["telemetry"]["interval_ms"])
    modules: dict[str, Any] | None = None
    status, reason = "UNTESTABLE", None
    pid: int | None = None
    created: float | None = None
    exit_code: int | None = None
    cleanup = "NOT_STARTED"
    started = time.monotonic()
    with stdout_path.open("xb") as so, stderr_path.open("xb") as se:
        process: ManagedProcess | None = None
        try:
            collector.start()
            process = ManagedProcess.start(args, exe.parent, _child_env(exe), so, se)
            pid = process.pid
            if transition:
                transition("READY")
                transition("MEASURING")
            import psutil

            created = psutil.Process(pid).create_time()
            deadline = min(
                time.monotonic() + spec["timeouts"]["run"],
                spec.get("_absolute_deadline_monotonic", float("inf")),
            )
            while process.poll() is None and time.monotonic() < deadline:
                modules = _observe_union(pid, created, exe, modules)
                time.sleep(0.05)
            if process.poll() is None:
                reason = "EXECUTION_TIMEOUT"
            else:
                exit_code = process.poll()
                status = "VALID" if exit_code == 0 else "UNTESTABLE"
                reason = None if exit_code == 0 else "PROCESS_EXIT_NONZERO"
        except KeyboardInterrupt:
            reason = "CANCELLED"
            raise
        except Exception as exc:
            reason = f"EXECUTION_ERROR:{type(exc).__name__}"
        finally:
            if process:
                exit_code = process.stop()
                cleanup = "EXITED" if process.poll() is not None else "UNCONFIRMED"
            telemetry = collector.stop()
    elapsed = time.monotonic() - started
    stdout, stdout_cut = _read(stdout_path)
    stderr, stderr_cut = _read(stderr_path)
    metrics: dict[str, Any] = {}
    if status == "VALID" and not (stdout_cut or stderr_cut):
        try:
            rows = json.loads(stdout)
            pp = workload["prompt_tokens"]
            tg = workload["generation_tokens"]
            if not isinstance(rows, list) or len(rows) != 2:
                raise ValueError("expected pp/tg rows")
            mapped = {(r.get("n_prompt"), r.get("n_gen")): r for r in rows}
            if set(mapped) != {(pp, 0), (0, tg)}:
                raise ValueError("pp/tg rows mismatch")
            for metric, row in (
                ("prompt_processing_tps", mapped[(pp, 0)]),
                ("generation_tps", mapped[(0, tg)]),
            ):
                samples = row.get("samples_ts")
                if not isinstance(samples, list) or len(samples) != spec["internal_repetitions"]:
                    raise ValueError("internal repetition count mismatch")
                if not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) and v > 0 for v in samples
                ):
                    raise ValueError("invalid samples")
                average = row.get("avg_ts")
                if (
                    not isinstance(average, (int, float)) or isinstance(average, bool)
                    or not math.isfinite(average) or average <= 0
                ):
                    raise ValueError("invalid average throughput")
                metrics[metric] = {
                    "value": row.get("avg_ts"),
                    "unit": "tokens/s",
                    "samples": samples,
                    "internal_repetitions": len(samples),
                }
            if any(
                r.get("n_threads") != workload["threads"]
                or r.get("n_batch") != workload["batch"]
                or r.get("n_ubatch") != workload["ubatch"]
                for r in rows
            ):
                raise ValueError("effective configuration mismatch")
            identity_fields = ("build_number", "build_commit", "model_filename", "backends", "n_gpu_layers")
            if any(row.get(field) != rows[0].get(field) for row in rows[1:] for field in identity_fields):
                raise ValueError("conflicting row identity")
        except (ValueError, TypeError, KeyError) as exc:
            status, reason = "INVALID", f"BENCH_OUTPUT_INVALID:{exc}"
            metrics = {}
    elif stdout_cut or stderr_cut:
        status, reason = "UNTESTABLE", "OUTPUT_TRUNCATED"
    response = {"backend_reported": None}
    probe = _probe_from_logs(
        manifest, stdout, stderr, modules, None, response, status, reason, stdout_cut or stderr_cut
    )
    if telemetry_mode != "disabled" and telemetry["status"] != "OK" and status == "VALID":
        status, reason = "UNTESTABLE", "TELEMETRY_ERROR"
        probe["status"], probe["reason"] = status, reason
    return {
        "status": status,
        "reason": reason,
        "pid": pid,
        "process_creation_time": created,
        "expected_executable": manifest["runtime"]["executable"],
        "job_assignment": "CONFIRMED" if pid is not None else "NOT_STARTED",
        "cleanup": cleanup,
        "exit_code": exit_code,
        "exit_reason": "NATURAL_EXIT" if status == "VALID" else reason,
        "duration_s": round(elapsed, 3),
        "metrics": metrics,
        "probe": probe,
        "telemetry": telemetry,
        "raw_paths": {
            "stdout": stdout_path.name,
            "stderr": stderr_path.name,
            "telemetry": telemetry_path.name if telemetry_path.exists() else None,
        },
    }


def run_server(
    manifest: dict[str, Any],
    root: Path,
    spec: dict[str, Any],
    raw_dir: Path,
    run_id: str,
    telemetry_mode: str,
    transition: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    workload = spec["workload"]
    exe = resolve_inside(root, manifest["runtime"]["executable"])
    model = resolve_inside(root, manifest["model"]["path"])
    port = _port()
    key = secrets.token_hex(24)
    stdout_path = raw_dir / f"{run_id}.stdout.txt"
    stderr_path = raw_dir / f"{run_id}.stderr.txt"
    telemetry_path = raw_dir.parent / "telemetry" / f"{run_id}.jsonl"
    responses: list[dict[str, Any]] = []
    modules: dict[str, Any] | None = None
    props: dict[str, Any] | None = None
    status, reason = "UNTESTABLE", None
    startup_ms: float | None = None
    pid: int | None = None
    created: float | None = None
    exit_code: int | None = None
    cleanup = "NOT_STARTED"
    started = time.monotonic()
    collector = TelemetryCollector(telemetry_mode, telemetry_path, spec["telemetry"]["interval_ms"])
    run_end = min(started+spec["timeouts"]["run"],spec.get("_absolute_deadline_monotonic",float("inf")))
    def remaining_timeout(limit: float) -> float:
        left = run_end - time.monotonic()
        if left <= 0:
            raise TimeoutError("run budget exhausted")
        return min(limit,left)

    with tempfile.TemporaryDirectory(prefix="inferbisect-key-") as td:
        key_file = Path(td) / "key.txt"
        key_file.write_text(key + "\n", encoding="utf-8")
        args = [
            str(exe),
            "-m",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(workload["context"]),
            "-b",
            str(workload["batch"]),
            "-ub",
            str(workload["ubatch"]),
            "-t",
            str(workload["threads"]),
            "-tb",
            str(workload["threads"]),
            "-ngl",
            str(workload["gpu_layers"]),
            "-fa",
            "off",
            "-np",
            "1",
            "--no-webui",
            "--offline",
            "--no-cache-prompt",
            "--api-key-file",
            str(key_file),
            "-lv",
            "5",
        ]
        with stdout_path.open("xb") as so, stderr_path.open("xb") as se:
            process: ManagedProcess | None = None
            try:
                collector.start()
                process = ManagedProcess.start(args, exe.parent, _child_env(exe), so, se)
                pid = process.pid
                import psutil

                created = psutil.Process(pid).create_time()
                deadline = min(
                    time.monotonic() + spec["timeouts"]["startup"], run_end,
                    spec.get("_absolute_deadline_monotonic", float("inf")),
                )
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        reason = "STARTUP_FAILURE"
                        break
                    if _other_listener(pid, port):
                        reason = "PORT_CONFLICT"
                        break
                    if _owns_port(pid, port, created, exe):
                        try:
                            health = _http(
                                f"http://127.0.0.1:{port}/health",
                                key,
                                None,
                                remaining_timeout(min(1, spec["timeouts"]["request"])),
                            )
                            if health.get("status") == "ok":
                                startup_ms = (time.monotonic() - started) * 1000
                                if transition:
                                    transition("READY")
                                break
                        except Exception:
                            pass
                    time.sleep(0.1)
                else:
                    reason = "READINESS_TIMEOUT"
                if reason is None:
                    if not _owns_port(pid, port, created, exe):
                        raise RuntimeError("PORT_OWNERSHIP_LOST")
                    modules = _observe_union(pid, created, exe, modules)
                    props = _http(
                        f"http://127.0.0.1:{port}/props", key, None, remaining_timeout(spec["timeouts"]["request"])
                    )
                    expected_build = (
                        manifest["source"]["tag"] + "-" + manifest["runtime"]["build"]["commit"]
                    )
                    if (
                        props.get("build_info") != expected_build
                        or Path(str(props.get("model_path", ""))).resolve() != model.resolve()
                    ):
                        raise RuntimeError("LIVE_IDENTITY_MISMATCH")
                    if transition:
                        transition("MEASURING")
                    for stage in ("first", "repeated"):
                        if not _owns_port(pid, port, created, exe):
                            raise RuntimeError("PORT_OWNERSHIP_LOST")
                        payload = {
                            "prompt": PROMPT,
                            "n_predict": workload["generation_tokens"],
                            "temperature": 0,
                            "seed": 123,
                            "ignore_eos": True,
                            "cache_prompt": False,
                            "stream": False,
                        }
                        request_start = time.monotonic()
                        remaining = (
                            spec.get("_absolute_deadline_monotonic", float("inf")) - request_start
                        )
                        if remaining <= 0:
                            raise TimeoutError("experiment wall budget exhausted")
                        reply = _http(
                            f"http://127.0.0.1:{port}/completion",
                            key,
                            payload,
                            remaining_timeout(min(spec["timeouts"]["request"], remaining)),
                        )
                        remaining_timeout(1)
                        latency_ms = (time.monotonic() - request_start) * 1000
                        response_path = raw_dir / f"{run_id}.{stage}.json"
                        with response_path.open("x", encoding="utf-8") as handle:
                            json.dump(reply, handle, ensure_ascii=False)
                        timings = reply.get("timings")
                        if (
                            not isinstance(timings, dict)
                            or not isinstance(timings.get("predicted_per_second"), (int, float))
                            or not math.isfinite(timings["predicted_per_second"])
                            or timings["predicted_per_second"] <= 0
                        ):
                            raise ValueError("MISSING_SERVER_TIMINGS")
                        responses.append(
                            {
                                "stage": stage,
                                "request_settings": {k:v for k,v in payload.items() if k!="prompt"},
                                "units": {"client_latency_ms":"ms","predicted_per_second":"tokens/s","prompt_per_second":"tokens/s"},
                                "client_latency_ms": round(latency_ms, 3),
                                "timings": timings,
                                "tokens_predicted": reply.get("tokens_predicted"),
                                "tokens_evaluated": reply.get("tokens_evaluated"),
                                "tokens_cached": reply.get("tokens_cached"),
                                "stop_type": reply.get("stop_type"),
                                "raw_response": response_path.name,
                            }
                        )
                        modules = _observe_union(pid, created, exe, modules)
                    status = "VALID"
            except KeyboardInterrupt:
                reason = "CANCELLED"
                raise
            except TimeoutError:
                reason = "REQUEST_TIMEOUT"
            except Exception as exc:
                reason = f"SERVER_ERROR:{type(exc).__name__}:{exc}"
            finally:
                if process:
                    exit_code = process.stop()
                    cleanup = "EXITED" if process.poll() is not None else "UNCONFIRMED"
                telemetry = collector.stop()
    elapsed = time.monotonic() - started
    stdout, stdout_cut = _read(stdout_path)
    stderr, stderr_cut = _read(stderr_path)
    if reason == "STARTUP_FAILURE" and re.search(
        r"address already in use|failed to bind|bind failed|port is in use", stderr, re.I
    ):
        reason = "PORT_CONFLICT"
    if stdout_cut or stderr_cut:
        status, reason = "UNTESTABLE", "OUTPUT_TRUNCATED"
    metrics: dict[str, Any] = {"startup_ms": startup_ms, "requests": responses}
    response = {
        "tokens_predicted": responses[0]["tokens_predicted"] if responses else None,
        "timings_present": bool(responses),
    }
    probe = _probe_from_logs(
        manifest, stdout, stderr, modules, props, response, status, reason, stdout_cut or stderr_cut
    )
    if telemetry_mode != "disabled" and telemetry["status"] != "OK" and status == "VALID":
        status, reason = "UNTESTABLE", "TELEMETRY_ERROR"
        probe["status"], probe["reason"] = status, reason
    return {
        "status": status,
        "reason": reason,
        "pid": pid,
        "process_creation_time": created,
        "expected_executable": manifest["runtime"]["executable"],
        "job_assignment": "CONFIRMED" if pid is not None else "NOT_STARTED",
        "cleanup": cleanup,
        "exit_code": exit_code,
        "exit_reason": "MANAGED_SHUTDOWN" if status == "VALID" else reason,
        "duration_s": round(elapsed, 3),
        "metrics": metrics,
        "probe": probe,
        "telemetry": telemetry,
        "raw_paths": {
            "stdout": stdout_path.name,
            "stderr": stderr_path.name,
            "telemetry": telemetry_path.name if telemetry_path.exists() else None,
        },
    }
