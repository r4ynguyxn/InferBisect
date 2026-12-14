import json

from inferbisect.privacy import sanitize_share


def test_curated_sanitizer_removes_controlled_sensitive_data(tmp_path):
    data = {
        "api_key": "fixture-key",
        "access_token": "fixture-token",
        "prompt": "private text",
        "uuid": "GPU-12345678-" + "0" * 24,
        "environment_variables": {"PRIVATE": "sensitive"},
        "model_path": str(tmp_path / "models" / "private.gguf"),
        "note": "Bearer abcDEF123 and Z:\\fixtures\\person\\private.txt",
        "tokens_predicted": 32,
    }
    cleaned = sanitize_share(data, tmp_path)
    encoded = json.dumps(cleaned)
    for secret in (
        "fixture-key",
        "fixture-token",
        "private text",
        "sensitive",
        "person",
        "GPU-12345678",
        str(tmp_path),
    ):
        assert secret not in encoded
    assert cleaned["tokens_predicted"] == 32
