"""Bounded local identity probe; no benchmark scheduling."""

from __future__ import annotations

import json
import os
import re
import secrets
import socket
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from .lifecycle import ManagedProcess
from .modules import observe

BUILD_RE = re.compile(r"\bbuild[: ]+(\d+)\s+\(([0-9a-f]{9,40})\)", re.I)
OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)/(\d+)\s+layers?\s+to GPU", re.I)


def parse_build(props: dict[str, Any], stderr: str) -> dict[str, Any]:
    info = props.get("build_info")
    if isinstance(info, str):
        match = re.fullmatch(r"b(\d+)-([0-9a-f]{9,40})", info)
        if match:
            return {
                "number": int(match.group(1)),
                "commit": match.group(2),
                "source": "props.build_info",
            }
    match = BUILD_RE.search(stderr)
    if match:
        return {"number": int(match.group(1)), "commit": match.group(2), "source": "stderr"}
    return {"number": None, "commit": None, "source": None}


def parse_offload(stderr: str) -> dict[str, Any]:
    matches = OFFLOAD_RE.findall(stderr)
    if matches:
        done, total = matches[-1]
        return {"observed_layers": int(done), "total_layers": int(total), "source": "stderr"}
    return {"observed_layers": None, "total_layers": None, "source": None}


def parse_config(stderr: str, props: dict[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    patterns = {
        "threads": r"\bn_threads\s*=\s*(\d+)",
        "context": r"\bn_ctx\s*=\s*(\d+)",
        "batch": r"\bn_batch\s*=\s*(\d+)",
        "ubatch": r"\bn_ubatch\s*=\s*(\d+)",
    }
    for name, pattern in patterns.items():
        match = re.search(pattern, stderr)
        if match:
            found[name] = int(match.group(1))
    settings = props.get("default_generation_settings")
    if "context" not in found and isinstance(settings, dict):
        value = settings.get("n_ctx")
        if type(value) is int:
            found["context"] = value
    return found


class _LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _http(url: str, key: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {key}"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, method="POST" if payload is not None else "GET", headers=headers
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _LocalOnly())
    with opener.open(request, timeout=timeout) as response:
        content=response.read(2_000_001)
        if len(content)>2_000_000:
            raise ValueError("RESPONSE_SIZE_LIMIT")
        return json.loads(content)


def _tail(path: Path, limit: int) -> tuple[str, bool, int]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        handle.seek(max(0, size - limit))
        data = handle.read(limit)
    return data.decode("utf-8", errors="replace"), size > limit, size


def _child_env(exe: Path) -> dict[str, str]:
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    env = {
        "SystemRoot": system_root,
        "WINDIR": system_root,
        "PATH": os.pathsep.join(
            (str(exe.parent), str(Path(system_root) / "System32"), system_root)
        ),
        "NO_PROXY": "127.0.0.1,localhost",
    }
    for name in ("TEMP", "TMP"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _owns_port(
    pid: int, port: int, creation_time: float | None = None, expected_exe: Path | None = None
) -> bool:
    import psutil

    try:
        process = psutil.Process(pid)
        if creation_time is not None and abs(process.create_time() - creation_time) > 0.01:
            return False
        if expected_exe is not None and Path(process.exe()).resolve() != expected_exe.resolve():
            return False
        owned = any(
            c.status == psutil.CONN_LISTEN and c.laddr
            and c.laddr.port == port and c.laddr.ip == "127.0.0.1"
            for c in process.net_connections(kind="tcp")
        )
        if not owned:
            return False
        listeners = [
            c for c in psutil.net_connections(kind="tcp")
            if c.status == psutil.CONN_LISTEN and c.laddr
            and c.laddr.port == port and c.laddr.ip == "127.0.0.1"
        ]
        return len(listeners) == 1 and listeners[0].pid == pid
    except (psutil.Error, OSError):
        return False


def _other_listener(pid: int, port: int) -> bool:
    import psutil

    try:
        return any(
            c.status == psutil.CONN_LISTEN and c.laddr
            and c.laddr.port == port and c.laddr.ip == "127.0.0.1" and c.pid != pid
            for c in psutil.net_connections(kind="tcp")
        )
    except (psutil.Error, OSError):
        return False


def probe_server(
    exe: Path,
    model: Path,
    backend: str,
    config: dict[str, int],
    gpu_layers: int,
    startup_timeout: float = 35,
    request_timeout: float = 20,
) -> dict[str, Any]:
    import psutil

    port = _port()
    key = secrets.token_hex(24)
    result: dict[str, Any] = {
        "status": "UNTESTABLE",
        "reason": None,
        "backend_requested": backend,
        "requested_config": {**config, "gpu_layers": gpu_layers},
    }
    with tempfile.TemporaryDirectory(prefix="inferbisect-probe-") as td:
        temp = Path(td)
        secret_file = temp / "key.txt"
        secret_file.write_text(key + "\n", encoding="utf-8")
        args = [
            str(exe),
            "-m",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(config["context"]),
            "-b",
            str(config["batch"]),
            "-ub",
            str(config["ubatch"]),
            "-t",
            str(config["threads"]),
            "-tb",
            str(config["threads"]),
            "-ngl",
            str(gpu_layers),
            "-fa",
            "off",
            "-np",
            "1",
            "--no-webui",
            "--offline",
            "--no-cache-prompt",
            "--api-key-file",
            str(secret_file),
            "-lv",
            "5",
        ]
        stdout_path = temp / "stdout.txt"
        stderr_path = temp / "stderr.txt"
        proc: ManagedProcess | None = None
        with stdout_path.open("wb") as stdout_handle, stderr_path.open("wb") as stderr_handle:
            try:
                proc = ManagedProcess.start(
                    args, exe.parent, _child_env(exe), stdout_handle, stderr_handle
                )
                result["pid"] = proc.pid
                creation = psutil.Process(proc.pid).create_time()
                deadline = time.monotonic() + startup_timeout
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        result["reason"] = "STARTUP_FAILURE"
                        break
                    if _owns_port(proc.pid, port, creation, exe):
                        try:
                            health = _http(
                                f"http://127.0.0.1:{port}/health", key, None, timeout=0.7
                            )
                            if health.get("status") == "ok":
                                break
                        except Exception:
                            pass
                    time.sleep(0.15)
                else:
                    result["reason"] = "READINESS_TIMEOUT"
                if result["reason"] is None:
                    if not _owns_port(proc.pid, port, creation, exe):
                        result["reason"] = "PORT_OWNERSHIP_LOST"
                    else:
                        result["modules"] = observe(proc.pid, creation, exe)
                        props = _http(
                            f"http://127.0.0.1:{port}/props", key, None, timeout=request_timeout
                        )
                        result["props"] = props
                        if not isinstance(props.get("build_info"), str):
                            result["reason"] = "BUILD_METADATA_UNAVAILABLE"
                        elif Path(str(props.get("model_path", ""))).resolve() != model.resolve():
                            result["reason"] = "MODEL_PATH_MISMATCH"
                        elif not _owns_port(proc.pid, port, creation, exe):
                            result["reason"] = "PORT_OWNERSHIP_LOST"
                        else:
                            reply = _http(
                                f"http://127.0.0.1:{port}/completion",
                                key,
                                {
                                    "prompt": "Hello",
                                    "n_predict": 2,
                                    "temperature": 0,
                                    "seed": 123,
                                    "stream": False,
                                    "cache_prompt": False,
                                },
                                timeout=request_timeout,
                            )
                            result["response"] = {
                                "tokens_predicted": reply.get("tokens_predicted"),
                                "tokens_evaluated": reply.get("tokens_evaluated"),
                                "timings_present": isinstance(reply.get("timings"), dict),
                            }
                            result["status"] = "VALID"
            except (TimeoutError, socket.timeout):
                result["reason"] = "REQUEST_TIMEOUT"
            except Exception as exc:
                result["reason"] = "PROBE_ERROR"
                result["detail"] = f"{type(exc).__name__}: {exc}"
            finally:
                if proc is not None:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except TimeoutError:
                            proc.kill()
                            proc.wait(timeout=5)
                    result["exit_code"] = proc.returncode
                    proc.stop()
                    result["cleanup"] = "EXITED" if proc.poll() is not None else "UNCONFIRMED"
        stdout, stdout_truncated, stdout_bytes = _tail(stdout_path, 250000)
        stderr, stderr_truncated, stderr_bytes = _tail(stderr_path, 500000)
        result["build"] = parse_build(result.get("props", {}), stderr)
        result["offload"] = parse_offload(stderr)
        result["observed_config"] = parse_config(stderr, result.get("props", {}))
        result["device_log"] = {
            "cuda": bool(re.search(r"common_param:\s+- CUDA\d+", stderr)),
            "cpu": bool(re.search(r"common_param:\s+- CPU\s", stderr)),
        }
        device_match = re.search(r"common_param:\s+- CUDA\d+\s+: (.+?) \(", stderr)
        result["device_name"] = device_match.group(1) if device_match else None
        result["raw"] = {
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "stdout_bytes": stdout_bytes,
            "stderr_bytes": stderr_bytes,
        }
    return result


def probe_bench(
    exe: Path,
    model: Path,
    backend: str,
    config: dict[str, int],
    gpu_layers: int,
    timeout: float = 30,
) -> dict[str, Any]:
    """One process, one repetition, two small rows; no scheduling or regression verdict."""
    import psutil

    args = [
        str(exe),
        "-m",
        str(model),
        "-p",
        "8",
        "-n",
        "8",
        "-b",
        str(config["batch"]),
        "-ub",
        str(config["ubatch"]),
        "-t",
        str(config["threads"]),
        "-r",
        "1",
        "-o",
        "json",
        "-ngl",
        str(gpu_layers),
        "-fa",
        "off",
        "-v",
    ]
    result: dict[str, Any] = {
        "status": "UNTESTABLE",
        "reason": None,
        "backend_requested": backend,
        "requested_config": {**config, "gpu_layers": gpu_layers},
    }
    with tempfile.TemporaryDirectory(prefix="inferbisect-bench-") as td:
        temp = Path(td)
        stdout_path, stderr_path = temp / "stdout.json", temp / "stderr.txt"
        with stdout_path.open("wb") as so, stderr_path.open("wb") as se:
            proc = ManagedProcess.start(args, exe.parent, _child_env(exe), so, se)
            try:
                result["pid"] = proc.pid
                creation = psutil.Process(proc.pid).create_time()
                deadline = time.monotonic() + timeout
                while proc.poll() is None and time.monotonic() < deadline:
                    observation = observe(proc.pid, creation, exe)
                    if observation["status"] == "VALID":
                        previous = result.get("modules", {}).get("modules", [])
                        observation["modules"] = sorted(set(previous) | set(observation["modules"]))
                        result["modules"] = observation
                    time.sleep(0.05)
                if proc.poll() is None:
                    result["reason"] = "EXECUTION_TIMEOUT"
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except TimeoutError:
                        proc.kill()
                        proc.wait(timeout=5)
                else:
                    result["reason"] = "PROCESS_EXITED" if proc.returncode else None
                result["exit_code"] = proc.returncode
            finally:
                proc.stop()
            result["cleanup"] = "EXITED" if proc.poll() is not None else "UNCONFIRMED"
        stdout, stdout_truncated, stdout_bytes = _tail(stdout_path, 250000)
        stderr, stderr_truncated, stderr_bytes = _tail(stderr_path, 250000)
        result["raw"] = {
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "stdout_bytes": stdout_bytes,
            "stderr_bytes": stderr_bytes,
        }
        result["offload"] = parse_offload(stderr)
        result["device_log"] = {
            "cuda": "loaded CUDA backend" in stderr,
            "cpu": "loaded CPU backend" in stderr,
        }
        if result["reason"] is None:
            try:
                rows = json.loads(stdout)
                if not isinstance(rows, list) or len(rows) != 2:
                    raise ValueError("expected two benchmark rows")
                if {(r.get("n_prompt"), r.get("n_gen")) for r in rows} != {(8, 0), (0, 8)}:
                    raise ValueError("wrong prompt/generation rows")
                first = rows[0]
                result["build"] = {
                    "number": first.get("build_number"),
                    "commit": first.get("build_commit"),
                    "source": "bench_json",
                }
                result["props"] = {"model_path": first.get("model_filename")}
                result["observed_config"] = {
                    "threads": first.get("n_threads"),
                    "batch": first.get("n_batch"),
                    "ubatch": first.get("n_ubatch"),
                }
                result["response"] = {
                    "rows": 2,
                    "backend_reported": first.get("backends"),
                    "requested_gpu_layers_reported": first.get("n_gpu_layers"),
                    "prompt_tokens": 8,
                    "generation_tokens": 8,
                }
                if any(
                    not isinstance(r.get("avg_ts"), (int, float)) or r["avg_ts"] <= 0 for r in rows
                ):
                    raise ValueError("missing positive throughput")
                result["status"] = "VALID"
            except (ValueError, KeyError, TypeError) as exc:
                result["reason"] = "BENCH_OUTPUT_INVALID"
                result["detail"] = str(exc)
        result.setdefault("build", parse_build({}, stderr))
        result.setdefault(
            "modules", {"status": "UNTESTABLE", "reason": "MODULE_ENUMERATION_UNAVAILABLE"}
        )
    return result
