import csv
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from inferbisect.cli import main
from inferbisect.comparison import compare_bundle
from inferbisect.experiment import load_experiment
from inferbisect.reporting import generate, guard, portable

pytestmark = pytest.mark.usefixtures("sandbox")
C = Path("analysis/synthetic/fresh_cpu_ab")
B = Path("evidence/synthetic/fresh_cpu_ab")
P = Path("experiments/synthetic/comparison_policy_bench.json")


@pytest.mark.parametrize(
    "name",
    [
        "fresh_cpu_ab",
        "historical_cpu_server",
        "historical_cuda_bench",
        "historical_cuda_server",
        "controlled_threads_intervention",
        "fresh_cpu_aa",
    ],
)
def test_reports(name, tmp_path):
    c = C.parent / name
    out = tmp_path / "html"
    generate(c, out, "html")
    body = (out / "report.html").read_text()
    stats = json.loads((c / "statistics.json").read_text())
    assert "INCONCLUSIVE" in body and "tokens/s" in body and "higher" in body
    assert str(stats["regression"]["ci_pct"]) in body and "<svg" in body
    assert ("exploratory" in body) == name.startswith("historical")
    assert "<script" not in body and "threshold 10%" in body
    with pytest.raises(FileExistsError):
        generate(c, out, "html")


def test_export(tmp_path):
    out = tmp_path / "portable"
    assert (
        main(["export", "--comparison", str(C), "--bundle", str(B), "--out", str(out), "--json"])
        == 0
    )
    for entry in (out / "checksums.sha256").read_text().splitlines():
        digest, name = entry.split("  ")
        data = (out / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        assert all(
            k not in data.lower()
            for k in (b"users\\", b"host_fingerprint", b"gpu_uuid", b"bearer ", b"private_prompt")
        )
    load_experiment(out / "experiment.json", out)
    load_experiment(out / "aa.json", out)
    payload = json.loads((out / "evidence/runs.json").read_text())
    assert payload["schema_version"] == "1.0.0"
    with (out / "evidence/runs.csv").open() as f:
        csvrows = list(csv.DictReader(f))
    assert len(csvrows) == len(payload["runs"]) == 24
    assert len({r["block_id"] for r in csvrows}) == 6
    for a, b in zip(csvrows, payload["runs"]):
        assert a["run_id"] == b["run_id"] and float(a["value"]) == b["value"]


@pytest.mark.parametrize("bad", ["missing", "corrupt"])
def test_diagnostic(tmp_path, bad):
    p = tmp_path / "source"
    if bad == "corrupt":
        p.mkdir()
        (p / "bundle_manifest.json").write_text("NaN")
    c = tmp_path / "analysis"
    result = compare_bundle(p, P, c)
    assert result["verdict"] == ("INVALID" if bad == "corrupt" else "UNTESTABLE")
    for f in ("decision", "comparison"):
        path = c / (f + ".json")
        data = json.loads(path.read_text())
        data["reason"] = "<script>alert(1)</script>[x](file:///private)"
        path.write_text(json.dumps(data))
    generate(c, tmp_path / "diagnostic", "html")
    body = (tmp_path / "diagnostic/report.html").read_text()
    assert result["verdict"] in body and "<script>" not in body and "GOOD" not in body
    with pytest.raises(ValueError):
        generate(c, tmp_path / "export", "reproduction", p)


@pytest.mark.parametrize(
    "file,content",
    [
        ("comparison", '{"verdict":"GOOD"}'),
        ("statistics", "NaN"),
        ("validity", "{}"),
        ("decision", None),
        ("block_effects", "{"),
    ],
)
def test_corruption(tmp_path, file, content):
    c = tmp_path / "input"
    shutil.copytree(C, c)
    p = c / (file + ".json")
    if content is None:
        p.unlink()
    else:
        p.write_text(content)
    assert main(["report", "--comparison", str(c), "--out", str(tmp_path / "out")]) == 64
    assert not (tmp_path / "out").exists()


def test_paths_and_identity(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        guard(tmp_path / ".." / "outside")
    with pytest.raises(ValueError):
        generate(C, tmp_path / "out", "reproduction", B.parent / "fresh_cpu_aa")
    with pytest.raises(ValueError):
        generate(C, B / "unexpected", "markdown", B)
    from types import SimpleNamespace

    monkeypatch.setattr(
        Path, "lstat", lambda self: SimpleNamespace(st_mode=0, st_file_attributes=1024)
    )
    with pytest.raises(ValueError, match="REPARSE"):
        guard(tmp_path)


def test_private_fields():
    m = json.loads((B / "manifest.json").read_text())["baseline"]
    m["source"]["url"] = "https://secret@example.org"
    m["runtime"]["executable"] = "fixture/secret/bin.exe"
    m["prompt"] = "secret"
    assert "secret" not in json.dumps(portable(m))
