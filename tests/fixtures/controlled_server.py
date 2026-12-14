"""Local failure-path server; launched inside an InferBisect Job Object."""

import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

mode, port_text, model_text, state_text, build = sys.argv[1:6]
state = Path(state_text)
state.mkdir(parents=True, exist_ok=True)
if mode == "exit_early":
    print("controlled early exit", file=sys.stderr, flush=True)
    sys.exit(7)

if mode != "unrelated":
    tree = Path(__file__).with_name("tree_child.py")
    child = subprocess.Popen([sys.executable, str(tree), str(state / "grandchild.pid")])
    (state / "child.pid").write_text(str(child.pid))
(state / "server.pid").write_text(str(os.getpid()))

if mode in ("never_ready", "writer"):
    while True:
        if mode == "writer":
            print("controlled output while running", file=sys.stderr, flush=True)
        time.sleep(0.02)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def _reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        with (state / "requests.txt").open("a") as stream:
            stream.write(self.path + "\n")
        if self.path == "/health":
            if mode == "health_hang":
                time.sleep(60)
            self._reply({"status": "ok"})
        elif self.path == "/props":
            self._reply({"build_info": build, "model_path": model_text})
        else:
            self.send_error(404)

    def do_POST(self):
        with (state / "requests.txt").open("a") as stream:
            stream.write(self.path + "\n")
        if mode == "completion_hang":
            time.sleep(60)
        self._reply({"tokens_predicted": 4, "tokens_evaluated": 4, "tokens_cached": 0,
                     "timings": {"predicted_per_second": 20, "prompt_per_second": 30}})


try:
    server = ThreadingHTTPServer(("127.0.0.1", int(port_text)), Handler)
except OSError as exc:
    print(f"failed to bind: {exc}", file=sys.stderr, flush=True)
    sys.exit(8)
(state / "listening.txt").write_text(str(port_text))
server.serve_forever()
