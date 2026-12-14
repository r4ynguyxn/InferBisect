import hashlib
import json
import shutil
from pathlib import Path

import pytest

from inferbisect.evidence import EvidenceError, load_bundle

pytestmark = pytest.mark.usefixtures("sandbox")
ROOT = Path(".")
HISTORICAL = ROOT / "evidence" / "synthetic" / "full_bench_cpu_aa"


def test_historical_bundle_ingests_and_preserves_independent_runs():
    bundle = load_bundle(HISTORICAL)
    assert bundle["result"]["complete_blocks"] == 2
    assert len(bundle["runs"]) == 8
    assert bundle["file_count"] > 8


def test_missing_bundle_is_untestable(tmp_path):
    with pytest.raises(EvidenceError, match="BUNDLE_NOT_FOUND") as exc:
        load_bundle(tmp_path / "absent")
    assert exc.value.status == "UNTESTABLE"


@pytest.mark.parametrize("mutation,code", [
    ("tamper", "BUNDLE_HASH_MISMATCH"),
    ("path_escape", "UNSAFE_BUNDLE_PATH"),
    ("duplicate_json_key", "DUPLICATE_JSON_KEY"),
    ("nonfinite", "NONFINITE_JSON_NUMBER"),
])
def test_corrupt_bundle_rejected(tmp_path, mutation, code):
    copy = tmp_path / "bundle"
    shutil.copytree(HISTORICAL, copy)
    manifest = copy / "bundle_manifest.json"
    if mutation == "tamper":
        (copy / "experiment.json").write_text("{}", encoding="utf-8")
    elif mutation == "path_escape":
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["files"][0]["path"] = "../escape.json"
        manifest.write_text(json.dumps(data), encoding="utf-8")
    elif mutation == "duplicate_json_key":
        manifest.write_text('{"schema_version":"1.0.0","schema_version":"1.0.0"}', encoding="utf-8")
    else:
        manifest.write_text('{"schema_version":NaN}', encoding="utf-8")
    with pytest.raises(EvidenceError, match=code):
        load_bundle(copy)


@pytest.mark.parametrize("file_name,mutation,code", [
    ("schedule.json", lambda d: d["runs"][0].update(label="B"), "INVALID_ABBA_SCHEDULE"),
    ("result.json", lambda d: d.update(completed_runs=100), "RESULT_COUNT_MISMATCH"),
    ("result.json", lambda d: d.update(failed_runs=2), "RESULT_COUNT_MISMATCH"),
    ("result.json", lambda d: d.update(status="PARTIAL"), "RESULT_STATUS_MISMATCH"),
    ("manifest.json", lambda d: d["candidate"]["model"].update(sha256="0" * 64),
     "RUN_IDENTITY_MISMATCH"),
])
def test_rehashed_semantic_corruption_is_rejected(tmp_path, file_name, mutation, code):
    copy = tmp_path / "bundle"
    shutil.copytree(HISTORICAL, copy)
    target = copy / file_name
    data = json.loads(target.read_text(encoding="utf-8"))
    mutation(data)
    target.write_text(json.dumps(data), encoding="utf-8")
    index_path = copy / "bundle_manifest.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    entry = next(item for item in index["files"] if item["path"] == file_name)
    content = target.read_bytes()
    entry["bytes"] = len(content)
    entry["sha256"] = hashlib.sha256(content).hexdigest()
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(EvidenceError, match=code):
        load_bundle(copy)
