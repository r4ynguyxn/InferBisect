import subprocess
import sys

from inferbisect.modules import observe


def test_process_exit_before_module_inspection(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=5)
    result = observe(proc.pid, 0.0, tmp_path / "expected.exe")
    assert result["status"] == "UNTESTABLE"
    assert result["reason"] in {"MODULE_ENUMERATION_UNAVAILABLE", "PID_REUSED"}
