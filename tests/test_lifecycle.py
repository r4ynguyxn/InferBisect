import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

import inferbisect.lifecycle as lifecycle

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object only")


def wait_file(path: Path) -> int:
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert path.exists()
    return int(path.read_text())


def wait_gone(pid: int) -> None:
    deadline = time.monotonic() + 5
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(pid)


@pytest.mark.parametrize("mode", ["normal", "timeout", "interrupt"])
def test_job_kills_child_and_grandchild(tmp_path, mode):
    fixture = Path(__file__).parent / "fixtures" / "tree_child.py"
    with (tmp_path / "out").open("wb") as stdout, (tmp_path / "err").open("wb") as stderr:
        process = lifecycle.ManagedProcess.start(
            [sys.executable, str(fixture), str(tmp_path / "grandchild.pid")],
            tmp_path,
            os.environ,
            stdout,
            stderr,
        )
        try:
            grandchild = wait_file(tmp_path / "grandchild.pid")
            assert psutil.pid_exists(grandchild)
            if mode == "timeout":
                with pytest.raises(TimeoutError):
                    process.wait(0.01)
            if mode == "interrupt":
                try:
                    raise KeyboardInterrupt
                except KeyboardInterrupt:
                    pass
        finally:
            process.stop()
    wait_gone(grandchild)
    wait_gone(process.pid)


def test_assignment_failure_does_not_run_child(tmp_path, monkeypatch):
    marker = tmp_path / "executed"
    monkeypatch.setattr(lifecycle, "_assign", lambda *_: False)
    with (tmp_path / "out").open("wb") as stdout, (tmp_path / "err").open("wb") as stderr:
        with pytest.raises(OSError, match="AssignProcessToJobObject"):
            lifecycle.ManagedProcess.start(
                [sys.executable, "-c", f"open({str(marker)!r},'w').close()"],
                tmp_path,
                os.environ,
                stdout,
                stderr,
            )
    assert not marker.exists()


def test_controller_termination_closes_job(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "job_controller.py"
    controller = subprocess.Popen(
        [sys.executable, str(fixture), str(tmp_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    parent = None
    grandchild = None
    try:
        parent = wait_file(tmp_path / "parent.pid")
        grandchild = wait_file(tmp_path / "grandchild.pid")
        assert psutil.pid_exists(parent) and psutil.pid_exists(grandchild)
    finally:
        controller.terminate()
        controller.wait(timeout=5)
    wait_gone(parent)
    wait_gone(grandchild)
