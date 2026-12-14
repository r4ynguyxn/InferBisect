import hashlib
from pathlib import Path

import pytest

from inferbisect.integrity import inspect_file, resolve_inside


def test_hash_match_mismatch_and_missing(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    assert inspect_file(path, digest)["status"] == "VALID"
    assert inspect_file(path, "0" * 64)["reason"] == "HASH_MISMATCH"
    assert inspect_file(tmp_path / "absent", digest)["reason"] == "FILE_MISSING"


def test_permission_denied(tmp_path, monkeypatch):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc")
    original = Path.open

    def denied(self, *args, **kwargs):
        if self == path:
            raise PermissionError("blocked")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied)
    assert inspect_file(path, "0" * 64)["reason"] == "ACCESS_DENIED"


def test_path_escape(tmp_path):
    with pytest.raises(ValueError, match="PATH_ESCAPE"):
        resolve_inside(tmp_path, "../outside")


def test_symlink_escape(tmp_path):
    outside = tmp_path.parent / "outside"
    outside.mkdir(exist_ok=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink privilege unavailable")
    with pytest.raises(ValueError, match="PATH_ESCAPE"):
        resolve_inside(tmp_path, "link/file")
