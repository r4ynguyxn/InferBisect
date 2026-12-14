"""Child creates grandchild and publishes PIDs for Job Object tests."""

import subprocess
import sys
import time
from pathlib import Path

grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path(sys.argv[1]).write_text(str(grandchild.pid), encoding="utf-8")
time.sleep(60)
