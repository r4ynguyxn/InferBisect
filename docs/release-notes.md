# Draft | InferBisect 0.4.1 Windows alpha

Proposed pre-release tag v0.4.1-alpha.1. Package metadata remains 0.4.1. The package is licensed under Apache-2.0. No public registry release is implied.

The alpha checks local llama.cpp assets and process identity, runs sequential blocks, reports uncertainty and produces offline review files. Try the [CPU example](../examples/cpu-aa/) for a real inconclusive result.

Use Windows 11 x64, Python 3.12 and ASCII asset paths. Supply trusted llama.cpp and GGUF files separately. Hardware selection, CPU dispatch, noise and correlated samples can limit comparisons. Independent-machine testing is pending. See [limitations](technical.md). No automatic commit search or root-cause diagnosis is provided.

## Verify and install

Check the wheel or source archive against a trusted copy of SHA256SUMS using Get-FileHash -Algorithm SHA256. In a clean Python 3.12 environment, run `python -m pip install ./inferbisect-0.4.1-py3-none-any.whl`, then `inferbisect --version` and `inferbisect --help`.

The CPU example covers 24 processes in six balanced blocks. Its 95% B/A interval of 0.9541 to 1.0955 extends beyond the equivalence window. The result is INCONCLUSIVE.
