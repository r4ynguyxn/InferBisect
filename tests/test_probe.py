from inferbisect.probe import parse_build, parse_config, parse_offload


def test_runtime_parsers():
    assert parse_build({"build_info": "b10429-77918caf3"}, {})["number"] == 10429
    assert parse_offload("offloaded 25/25 layers to GPU")["observed_layers"] == 25
    log = "n_threads = 8\nn_ctx = 1024\nn_batch = 256\nn_ubatch = 128"
    assert parse_config(log, {}) == {"threads": 8, "context": 1024, "batch": 256, "ubatch": 128}


def test_malformed_runtime_output():
    assert parse_build({"build_info": "nonsense"}, "")["commit"] is None
    assert parse_offload("no information")["observed_layers"] is None
    assert parse_config("", {}) == {}
