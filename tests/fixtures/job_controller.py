"""Controller fixture: launch a managed tree, publish parent PID, then wait."""

import os
import sys
import time
from pathlib import Path

from inferbisect.lifecycle import ManagedProcess

root = Path(sys.argv[1])
with (
    (root / "controller.stdout").open("wb") as stdout,
    (root / "controller.stderr").open("wb") as stderr,
):
    process = ManagedProcess.start(
        [
            sys.executable,
            str(Path(__file__).with_name("tree_child.py")),
            str(root / "grandchild.pid"),
        ],
        root,
        os.environ,
        stdout,
        stderr,
    )
    (root / "parent.pid").write_text(str(process.pid), encoding="utf-8")
    time.sleep(60)
