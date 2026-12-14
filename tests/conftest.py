"""Build synthetic records in pytest's temporary directory. No benchmark executes."""

import json
from pathlib import Path

import pytest

from inferbisect.comparison import compare_bundle
from inferbisect.coordinator import Bundle
from inferbisect.experiment import schedule

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/cpu-aa"
VERSION = "1.0.0"


def example(name):
    return json.loads((EXAMPLE / name).read_text())


def make_bundle(root, name, blocks):
    server = name.endswith("server")
    cuda = "cuda" in name
    kind = (
        "aa"
        if name.endswith("_aa")
        else "intervention"
        if name.endswith("intervention")
        else "version"
    )
    adapter = "server" if server else "bench"
    spec = example("experiment.json")
    spec.update(
        comparison_kind=kind, blocks=blocks, adapter=adapter, backend="cuda" if cuda else "cpu"
    )
    workload = spec["workload"]
    if cuda:
        workload["gpu_layers"] = 99
    if server:
        workload["context"] = 1024
    if kind == "intervention":
        spec.update(
            candidate_workload=dict(workload, threads=1), intentional_difference={"threads": [4, 1]}
        )
    manifests = {}
    for arm in ("baseline", "candidate"):
        m = example("experiments/baseline.json")
        rt = m["runtime"]
        rt.update(kind=adapter, dlls={}, optional_dlls={})
        for key in ("archive", "archive_sha256"):
            rt.pop(key)
        if arm == "candidate" and kind == "version":
            rt.update(sha256="b" * 64, build=dict(number=10429, commit="f" * 9))
            m["source"].update(commit="f" * 40, tag="b10429")
        cfg = m["expected"]["config"]
        if server:
            cfg["context"] = 1024
        if arm == "candidate" and kind == "intervention":
            cfg["threads"] = 1
        m["expected"].update(
            backend=spec["backend"], gpu_layers=workload["gpu_layers"], full_offload=cuda
        )
        manifests[arm] = m
    path = root / "evidence/synthetic" / name
    bundle = Bundle(path, root)
    rows = schedule(blocks)

    def put(file, **fields):
        bundle.write(file, dict(schema_version=VERSION, **fields))

    put("manifest.json", **manifests)
    put(
        "environment.json",
        cpu_count=4,
        host_fingerprint="fixture",
        cpu_model="fixture",
        power_plan="fixture",
    )
    put("experiment.json", experiment_id=name, spec=spec)
    put("schedule.json", runs=rows)
    for row in rows:
        label = row["label"]
        rid = row["run_id"]
        m = manifests["baseline" if label == "A" else "candidate"]
        rt = m["runtime"]
        cfg = m["expected"]["config"]
        checks = []
        hashes = {}
        for key, digest in (("executable", rt["sha256"]), ("model", m["model"]["sha256"])):
            checks.append(dict(id="artifact." + key, status="VALID", observed=digest))
            hashes[key] = dict(status="VALID", observed_sha256=digest, file_identity=dict(inode=1))
        identity = dict(status="VALID", checks=checks, artifact_hashes=hashes)
        probe = dict(
            build=rt["build"],
            observed_config=cfg,
            device_name="Fixture",
            offload=dict(observed_layers=25, total_layers=25) if cuda else {},
        )
        put(f"identity/{rid}.pre.json", **identity)
        put(f"identity/{rid}.post.json", **identity, probe=probe)
        raw = dict(
            stdout=rid + (".stdout.txt" if server else ".stdout.json"), stderr=rid + ".stderr.txt"
        )
        for file in raw.values():
            if file.endswith(".txt"):
                (path / "raw" / file).touch()
        metrics = {}
        if server:
            requests = []
            for stage in ("first", "repeated"):
                response = dict(
                    tokens_predicted=128,
                    tokens_evaluated=32,
                    tokens_cached=0,
                    timings=dict(
                        predicted_n=128,
                        prompt_n=32,
                        cache_n=0,
                        predicted_per_second=55,
                        prompt_per_second=100,
                    ),
                )
                file = f"{rid}.{stage}.json"
                bundle.write("raw/" + file, response)
                requests.append(
                    dict(response, raw_response=file, stage=stage, client_latency_ms=3000)
                )
            metrics.update(startup_ms=500, requests=requests)
        else:
            data = []
            for key, pp, tg, value in [
                ("prompt_processing_tps", 256, 0, 300),
                ("generation_tps", 0, 128, 45 if label == "B" else 60),
            ]:
                metrics[key] = dict(
                    value=value, samples=[value], unit="tokens/s", internal_repetitions=1
                )
                data.append(
                    dict(
                        n_prompt=pp,
                        n_gen=tg,
                        avg_ts=value,
                        samples_ts=[value],
                        build_number=rt["build"]["number"],
                        build_commit=rt["build"]["commit"],
                        model_filename=m["model"]["path"],
                        backends=spec["backend"],
                        n_gpu_layers=workload["gpu_layers"],
                        n_threads=cfg["threads"],
                        n_batch=256,
                        n_ubatch=256,
                    )
                )
            bundle.write("raw/" + raw["stdout"], data)
        shared = dict(run_id=rid, block_id=row["block_id"], metrics=metrics)
        put(
            f"runs/{rid}.json",
            **shared,
            state="COMPLETED",
            label=label,
            experiment_id=name,
            adapter=adapter,
            runtime_sha256=rt["sha256"],
            model_sha256=m["model"]["sha256"],
            runtime_tag=m["source"]["tag"],
            identity_status="VALID",
            effective_config=cfg,
            telemetry=spec["telemetry"],
            raw_paths=raw,
        )
        put(
            f"normalized/{rid}.json",
            **shared,
            independent_observation="session" if server else "process",
        )
    put(
        "result.json",
        status="COMPLETE",
        experiment_id=name,
        planned_runs=len(rows),
        completed_runs=len(rows),
        failed_runs=0,
        complete_blocks=blocks,
    )
    bundle.finalize()
    return path


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    plans = root / "experiments/synthetic"
    plans.mkdir(parents=True)
    for metric in ("bench", "server.first"):
        policy = example("policy.json")
        policy["primary_metric"] = metric + ".generation_tps"
        (plans / f"comparison_policy_{metric}.json").write_text(json.dumps(policy))
    (plans / "fresh_cpu_aa.json").write_text(json.dumps(example("experiment.json")))
    for name, n in [
        ("full_bench_cpu_aa", 2),
        ("full_bench_cpu_ab", 4),
        ("fresh_cpu_aa", 6),
        ("fresh_cpu_ab", 6),
        ("historical_cpu_server", 4),
        ("historical_cuda_bench", 4),
        ("historical_cuda_server", 4),
        ("controlled_threads_intervention", 6),
    ]:
        path = make_bundle(root, name, n)
        metric = "server.first" if name.endswith("server") else "bench"
        compare_bundle(
            path,
            plans / f"comparison_policy_{metric}.json",
            root / "analysis/synthetic" / name,
            retrospective=name.startswith("historical"),
        )
    return root


@pytest.fixture
def sandbox(synthetic, monkeypatch):
    monkeypatch.chdir(synthetic)
