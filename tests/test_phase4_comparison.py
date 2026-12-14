import copy
from pathlib import Path

import pytest

from inferbisect.comparison import compare_bundle, compatibility
from inferbisect.evidence import load_bundle
from inferbisect.metrics import extract
from inferbisect.statistics_engine import block_effects

pytestmark = pytest.mark.usefixtures("sandbox")
ROOT = Path(".")
BUNDLE = ROOT / "evidence" / "synthetic" / "full_bench_cpu_ab"
POLICY = ROOT / "experiments" / "synthetic" / "comparison_policy_bench.json"


def test_retrospective_is_exploratory_and_writes_separate_artifacts(tmp_path):
    output = tmp_path / "analysis"
    summary = compare_bundle(BUNDLE, POLICY, output, retrospective=True)
    assert summary["verdict"] == "INCONCLUSIVE"
    assert all((output / name).is_file() for name in (
        "input_manifest.json", "validity.json", "metric_contract.json", "block_effects.json",
        "noise_analysis.json", "statistics.json", "decision.json", "comparison.json"))


def test_missing_input_is_untestable(tmp_path):
    summary = compare_bundle(tmp_path / "missing", POLICY, tmp_path / "analysis")
    assert summary["verdict"] == "UNTESTABLE"


def test_compatibility_rejects_model_backend_and_configuration():
    source = load_bundle(BUNDLE)
    for field, mutate, expected in (
        ("model", lambda b: b["manifests"]["candidate"]["model"].update(sha256="0" * 64),
         "MODEL_MISMATCH"),
        ("backend", lambda b: b["manifests"]["candidate"]["expected"].update(backend="cuda"),
         "BACKEND_MISMATCH"),
        ("config", lambda b: b["manifests"]["candidate"]["expected"]["config"].update(threads=1),
         "EFFECTIVE_CONFIG_MISMATCH"),
    ):
        altered = copy.deepcopy(source)
        mutate(altered)
        result = compatibility(altered, "bench.generation_tps")
        assert result["status"] == "INVALID", field
        assert expected in result["issues"]


def test_adapter_metric_mismatch_rejected():
    source = load_bundle(BUNDLE)
    result = compatibility(source, "server.first.generation_tps")
    assert "METRIC_ADAPTER_MISMATCH" in result["issues"]


def test_incomplete_block_excluded_without_run_replacement():
    source = load_bundle(BUNDLE)
    source["runs"][0]["state"] = "FAILED"
    effects, excluded = block_effects(source, "bench.generation_tps")
    assert len(effects) == 3
    assert len(excluded) == 1
    assert excluded[0]["block_id"] == "block-000"


def test_internal_samples_are_not_independent_observations():
    source = load_bundle(BUNDLE)
    run = source["runs"][0]
    original = extract(run, "bench.generation_tps")
    run["metrics"]["generation_tps"]["samples"].extend([1.0] * 1000)
    assert extract(run, "bench.generation_tps") == original
    effects, _ = block_effects(source, "bench.generation_tps")
    assert len(effects) == 4
