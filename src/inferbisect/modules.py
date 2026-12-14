"""Read-only Windows module observation for a process we own."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def observe(pid: int, creation_time: float, expected_exe: Path) -> dict[str, Any]:
    try:
        import psutil

        process = psutil.Process(pid)
        if abs(process.create_time() - creation_time) > 0.01:
            return {"status": "UNTESTABLE", "reason": "PID_REUSED"}
        image = Path(process.exe()).resolve()
        if image != expected_exe.resolve():
            return {"status": "INVALID", "reason": "EXECUTABLE_PATH_MISMATCH"}
        paths = sorted(
            {
                str(Path(m.path).resolve())
                for m in process.memory_maps(grouped=True)
                if m.path.lower().endswith((".dll", ".exe"))
            }
        )
        return {
            "status": "VALID",
            "pid": pid,
            "creation_time": creation_time,
            "image": str(image),
            "modules": paths,
        }
    except Exception as exc:
        return {
            "status": "UNTESTABLE",
            "reason": "MODULE_ENUMERATION_UNAVAILABLE",
            "detail": type(exc).__name__,
        }
