"""Streaming file hashing and path safety."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any


def resolve_inside(root: Path, relative: str) -> Path:
    base = root.resolve(strict=True)
    target = (base / relative).resolve(strict=False)
    if not target.is_relative_to(base):
        raise ValueError(f"PATH_ESCAPE: {relative}")
    return target


def inspect_file(path: Path, expected: str) -> dict[str, Any]:
    started = time.perf_counter()
    result: dict[str, Any] = {"path": path.name, "expected_sha256": expected}
    try:
        before = path.stat()
        if not path.is_file():
            raise OSError("not a regular file")
        sha = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                sha.update(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, getattr(before, "st_ino", None)) != (
            after.st_size,
            after.st_mtime_ns,
            getattr(after, "st_ino", None),
        ):
            result.update(status="UNTESTABLE", reason="FILE_CHANGED")
        else:
            actual = sha.hexdigest()
            result.update(
                status="VALID" if actual == expected else "INVALID",
                reason="HASH_MATCH" if actual == expected else "HASH_MISMATCH",
                observed_sha256=actual,
                bytes=after.st_size,
                file_identity={"device": after.st_dev, "inode": after.st_ino},
            )
    except FileNotFoundError:
        result.update(status="UNTESTABLE", reason="FILE_MISSING")
    except PermissionError:
        result.update(status="UNTESTABLE", reason="ACCESS_DENIED")
    except OSError as exc:
        result.update(status="UNTESTABLE", reason="FILE_IO_ERROR", detail=str(exc))
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result
