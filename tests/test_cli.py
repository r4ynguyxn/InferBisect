import json

from inferbisect.cli import main


def test_cli_evidence_split_sanitize_and_no_overwrite(tmp_path, monkeypatch, capsys):
    config = tmp_path / "manifest.json"
    config.write_text("{}")
    monkeypatch.setattr("inferbisect.cli.load", lambda _: {"fake": True})
    monkeypatch.setattr(
        "inferbisect.cli.evaluate",
        lambda *_args, **_kwargs: {
            "status": "VALID",
            "checks": [],
            "raw": {"stderr": json.dumps({"model_filename": str(tmp_path / "secret.log")})},
            "props": {"model_path": str(tmp_path / "model.gguf")},
        },
    )
    out = tmp_path / "identity.json"
    assert (
        main(["validate", "--config", str(config), "--root", str(tmp_path), "--out", str(out)]) == 0
    )
    derived = json.loads(out.read_text())
    raw = json.loads((tmp_path / "identity.raw.json").read_text())
    assert "raw" not in derived and "props" not in derived
    assert "<WORKSPACE>" in raw["logs"]["stderr"]
    assert str(tmp_path) not in raw["logs"]["stderr"]
    assert tmp_path.name not in raw["logs"]["stderr"]
    assert len(derived["raw_sha256"]) == 64
    assert (
        main(["validate", "--config", str(config), "--root", str(tmp_path), "--out", str(out)])
        == 64
    )
    assert "EVIDENCE_EXISTS" in capsys.readouterr().err
