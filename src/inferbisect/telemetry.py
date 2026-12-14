"""Optional read-only NVIDIA telemetry, streamed to JSONL."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class NvmlUnavailable(RuntimeError):
    pass


def _system32() -> Path:
    if os.name != "nt":
        raise NvmlUnavailable("WINDOWS_ONLY")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    directory = kernel.GetSystemDirectoryW
    directory.argtypes = [ctypes.c_wchar_p, ctypes.c_uint]
    directory.restype = ctypes.c_uint
    buffer = ctypes.create_unicode_buffer(32768)
    count = directory(buffer, len(buffer))
    if count == 0 or count >= len(buffer):
        raise NvmlUnavailable("SYSTEM_DIRECTORY_UNAVAILABLE")
    return Path(buffer.value)


class Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_uint64), ("free", ctypes.c_uint64), ("used", ctypes.c_uint64)]


class NvmlSource:
    def __init__(self, device_index: int = 0) -> None:
        path = _system32() / "nvml.dll"
        if not path.is_file():
            raise NvmlUnavailable("TRUSTED_NVML_DLL_MISSING")
        self.library = ctypes.WinDLL(str(path))
        self.calls: dict[str, Any] = {}

        def bind(name: str, args: list[Any]) -> Any:
            fn = getattr(self.library, name)
            fn.argtypes = args
            fn.restype = ctypes.c_int
            self.calls[name] = fn
            return fn

        self.init = bind("nvmlInit_v2", [])
        self.shutdown = bind("nvmlShutdown", [])
        self.count = bind("nvmlDeviceGetCount_v2", [ctypes.POINTER(ctypes.c_uint)])
        self.handle_at = bind(
            "nvmlDeviceGetHandleByIndex_v2", [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        )
        if self.init() != 0:
            raise NvmlUnavailable("NVML_INIT_FAILED")
        self.initialized = True
        try:
            number = ctypes.c_uint()
            if self.count(ctypes.byref(number)) != 0 or device_index >= number.value:
                raise NvmlUnavailable("NVML_DEVICE_UNAVAILABLE")
            handle = ctypes.c_void_p()
            if self.handle_at(device_index, ctypes.byref(handle)) != 0:
                raise NvmlUnavailable("NVML_HANDLE_FAILED")
            self.device = handle
            self.device_index = device_index
            self.util = bind(
                "nvmlDeviceGetUtilizationRates", [ctypes.c_void_p, ctypes.POINTER(Util)]
            )
            self.mem = bind("nvmlDeviceGetMemoryInfo", [ctypes.c_void_p, ctypes.POINTER(Memory)])
            self.temp = bind(
                "nvmlDeviceGetTemperature",
                [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)],
            )
            self.clock = bind(
                "nvmlDeviceGetClockInfo",
                [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)],
            )
            self.power = bind(
                "nvmlDeviceGetPowerUsage", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            )
            self.pstate = bind(
                "nvmlDeviceGetPerformanceState", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            )
            self.name_fn = bind(
                "nvmlDeviceGetName", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
            )
            self.uuid_fn = bind(
                "nvmlDeviceGetUUID", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
            )
            self.identity = {
                "index": device_index,
                "name": self._string(self.name_fn, 96),
                "uuid": self._string(self.uuid_fn, 96),
                "dll": "System32/nvml.dll",
            }
        except BaseException:
            self.close()
            raise

    def _string(self, fn: Any, length: int) -> str | None:
        buf = ctypes.create_string_buffer(length)
        rc = fn(self.device, buf, length)
        return buf.value.decode("utf-8", "replace") if rc == 0 else None

    def sample(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        failures: dict[str, int] = {}
        u = Util()
        rc = self.util(self.device, ctypes.byref(u))
        data["gpu_util_pct"] = u.gpu if rc == 0 else None
        data["memory_util_pct"] = u.memory if rc == 0 else None
        if rc:
            failures["utilization"] = rc
        m = Memory()
        rc = self.mem(self.device, ctypes.byref(m))
        data["vram_used_bytes"] = m.used if rc == 0 else None
        data["vram_total_bytes"] = m.total if rc == 0 else None
        if rc:
            failures["memory"] = rc
        for name, fn, args in (
            ("temperature_c", self.temp, (self.device, 0)),
            ("graphics_clock_mhz", self.clock, (self.device, 0)),
            ("memory_clock_mhz", self.clock, (self.device, 2)),
            ("power_mw", self.power, (self.device,)),
            ("pstate", self.pstate, (self.device,)),
        ):
            value = ctypes.c_uint()
            rc = fn(*args, ctypes.byref(value))
            data[name] = value.value if rc == 0 else None
            if rc:
                failures[name] = rc
        data["errors"] = failures
        return data

    def close(self) -> None:
        if getattr(self, "initialized", False):
            self.shutdown()
            self.initialized = False


class SmiSource:
    """Research comparator; production default stays disabled."""

    identity = {"source": "nvidia-smi", "scope": "GPU"}

    def sample(self) -> dict[str, Any]:
        exe = _system32() / "nvidia-smi.exe"
        query = "utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.gr,clocks.mem,power.draw,pstate"
        result = subprocess.run(
            [str(exe), "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode:
            raise RuntimeError("NVIDIA_SMI_QUERY_FAILED")
        parts = [p.strip() for p in result.stdout.splitlines()[0].split(",")]
        if len(parts) != 8:
            raise RuntimeError("NVIDIA_SMI_OUTPUT_INVALID")
        names = (
            "gpu_util_pct",
            "vram_used_mib",
            "vram_total_mib",
            "temperature_c",
            "graphics_clock_mhz",
            "memory_clock_mhz",
            "power_w",
            "pstate",
        )
        return dict(zip(names, parts))

    def close(self) -> None:
        pass


class TelemetryCollector:
    def __init__(
        self, mode: str, path: Path, interval_ms: int = 500, device_index: int = 0
    ) -> None:
        if mode not in ("disabled", "nvml", "smi"):
            raise ValueError("INVALID_TELEMETRY_MODE")
        self.mode, self.path, self.interval_ms = mode, path, interval_ms
        self.device_index = device_index
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.samples = 0
        self.errors: list[str] = []
        self.error_count = 0
        self.metric_error_count = 0
        self.sample_duration_ns_total = 0
        self.sample_cpu_ns_total = 0
        self.source: NvmlSource | SmiSource | None = None

    def start(self) -> None:
        if self.mode == "disabled":
            return
        try:
            self.source = NvmlSource(self.device_index) if self.mode == "nvml" else SmiSource()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.thread = threading.Thread(target=self._loop, name="inferbisect-telemetry", daemon=True)
            self.thread.start()
        except Exception as exc:
            self._error(f"{type(exc).__name__}: {exc}")
            if self.source is not None and (self.thread is None or not self.thread.is_alive()):
                try:
                    self.source.close()
                except Exception as close_exc:
                    self._error(f"TELEMETRY_SHUTDOWN: {type(close_exc).__name__}: {close_exc}")
                self.thread = None

    def _error(self, message: str) -> None:
        self.error_count += 1
        if len(self.errors) < 20:
            self.errors.append(message)

    def _loop(self) -> None:
        assert self.source is not None
        previous_ns: int | None = None
        consecutive_failures = 0
        try:
            with self.path.open("x", encoding="utf-8") as handle:
                while not self.stop_event.is_set():
                    start = time.perf_counter_ns()
                    cpu_start = time.process_time_ns()
                    row: dict[str, Any] = {
                        "monotonic_ns": start,
                        "utc": datetime.now(timezone.utc).isoformat(),
                        "scope": "GPU",
                        "actual_interval_ms": None
                        if previous_ns is None
                        else round((start - previous_ns) / 1e6, 3),
                    }
                    previous_ns = start
                    try:
                        row.update(self.source.sample())
                        consecutive_failures = 0
                        self.metric_error_count += len(row.get("errors", {}))
                    except Exception as exc:
                        row["error"] = f"{type(exc).__name__}: {exc}"
                        self._error(row["error"])
                        consecutive_failures += 1
                    duration = time.perf_counter_ns() - start
                    cpu_duration = time.process_time_ns() - cpu_start
                    row["sample_duration_ns"] = duration
                    row["sample_process_cpu_ns"] = cpu_duration
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    self.samples += 1
                    self.sample_duration_ns_total += duration
                    self.sample_cpu_ns_total += cpu_duration
                    if consecutive_failures >= 3:
                        break
                    self.stop_event.wait(max(0, self.interval_ms / 1000 - duration / 1e9))
        except Exception as exc:
            self._error(f"TELEMETRY_STREAM: {type(exc).__name__}: {exc}")
        finally:
            try:
                self.source.close()
            except Exception as exc:
                self._error(f"TELEMETRY_SHUTDOWN: {type(exc).__name__}: {exc}")

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                self._error("TELEMETRY_THREAD_STILL_RUNNING")
        return {
            "mode": self.mode,
            "status": "DISABLED" if self.mode == "disabled" else (
                "ERROR" if self.error_count or self.samples == 0 else "OK"
            ),
            "identity": getattr(self.source, "identity", None),
            "samples": self.samples,
            "errors": self.errors,
            "error_count": self.error_count,
            "metric_error_count": self.metric_error_count,
            "sample_duration_ms_total": round(self.sample_duration_ns_total / 1e6, 3),
            "sample_process_cpu_ms_total": round(self.sample_cpu_ns_total / 1e6, 3),
            "interval_ms": self.interval_ms,
        }
