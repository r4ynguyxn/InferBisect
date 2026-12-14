"""Small structured llama-bench stand-in for full adapter-path rejection tests."""

import json
import sys
import time
from pathlib import Path

mode, model = sys.argv[1:3]
time.sleep(0.12)
if mode == "hang":
    while True:
        time.sleep(0.1)
if mode in ("no_offload", "partial_offload"):
    print("loaded CUDA backend", file=sys.stderr, flush=True)
    if mode == "partial_offload":
        print("load_tensors: offloaded 1/25 layers to GPU", file=sys.stderr, flush=True)
else:
    print("loaded CPU backend", file=sys.stderr, flush=True)
    print("load_tensors: offloaded 0/25 layers to GPU", file=sys.stderr, flush=True)
common = {
    "build_number": 10428, "build_commit": "885c5bbe8", "model_filename": str(Path(model)),
    "backends": "CPU", "n_gpu_layers": 0, "n_threads": 8, "n_batch": 64, "n_ubatch": 64,
    "avg_ts": 100.0, "samples_ts": [100.0],
}
rows = [{**common, "n_prompt": 8, "n_gen": 0}, {**common, "n_prompt": 0, "n_gen": 8}]
if mode in ("no_offload", "partial_offload"):
    for row in rows:
        row["backends"] = "CUDA"
        row["n_gpu_layers"] = 99
if mode == "invalid_json":
    sys.stdout.write("not-json")
elif mode == "truncated_json":
    sys.stdout.write('{"rows":')
elif mode == "schema":
    print(json.dumps({"rows": rows}))
elif mode == "missing":
    rows.pop()
    print(json.dumps(rows))
elif mode == "duplicate":
    rows[1] = dict(rows[0])
    print(json.dumps(rows))
elif mode == "nan":
    rows[1]["avg_ts"] = float("nan")
    print(json.dumps(rows))
elif mode == "infinity":
    rows[1]["avg_ts"] = float("inf")
    print(json.dumps(rows))
elif mode == "negative":
    rows[1]["samples_ts"] = [-100.0]
    print(json.dumps(rows))
elif mode == "tokens":
    rows[1]["n_gen"] = 7
    print(json.dumps(rows))
elif mode == "build":
    rows[0]["build_commit"] = "badc0ffee"
    rows[1]["build_commit"] = "badc0ffee"
    print(json.dumps(rows))
elif mode == "conflicting_build":
    rows[1]["build_commit"] = "badc0ffee"
    print(json.dumps(rows))
elif mode == "config":
    rows[1]["n_batch"] = 32
    print(json.dumps(rows))
else:
    print(json.dumps(rows))
