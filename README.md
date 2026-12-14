# InferBisect | Windows alpha

**Trust your benchmark before blaming the code.**

A throughput drop can come from a different model, a CPU fallback or a noisy machine. InferBisect checks the local llama.cpp assets and observed execution, runs a balanced comparison, then reports the uncertainty behind the result.

[Example report](examples/cpu-aa/report.md) | [Downloadable offline HTML](examples/cpu-aa/report.html) | [Method and limitations](docs/technical.md) | [Volunteer check](docs/volunteer.md)

## How it works

1. Inspect and validate a manifest against the files, runtime build, loaded modules and backend. Both commands execute a short probe.
2. Run one managed process at a time. Keep the schedule, identity checks, raw output and normalized metrics in a private directory.
3. Compare complete blocks against a fixed policy. Render Markdown or offline HTML and export selected measurements for review.

Tested locally on Windows 11 x64 with Python 3.12 and the CPU example below. Metadata allows Python 3.10+, but other interpreters have not been validated. CUDA and local llama-server paths have more limited evidence. This alpha does not find regression commits.

## Quick start in PowerShell

Install 64-bit Python 3.12 and open the repository root. Use an ASCII-only directory for the checkout and assets. Spaces worked locally. On the tested b10428 build, non-ASCII model paths could cause exit 21.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
$cli = (Resolve-Path .\.venv\Scripts\inferbisect.exe).Path
& $cli --version
Copy-Item -Recurse examples\cpu-aa work
Set-Location work
~~~

Supply the following files separately under work. Verify their origin and compare Get-FileHash -Algorithm SHA256 with [the manifest](examples/cpu-aa/experiments/baseline.json) before running probes.

- [llama.cpp b10428](https://github.com/ggml-org/llama.cpp/releases/tag/b10428) | save llama-b10428-bin-win-cpu-x64.zip in runtimes/llama.cpp/b10428/ and extract the executable and DLLs together into its cpu/ subdirectory. The executable must be cpu/llama-bench.exe.
- [Qwen2.5 0.5B Instruct GGUF](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/tree/41ba88dbac95fed2528c92514c131d73eb5a174b) | put Qwen2.5-0.5B-Instruct-Q4_K_M.gguf in models/. Review the upstream asset terms.

The supplied experiment.json compares the same runtime with itself. It uses 4 threads, 256 prompt tokens, 128 generated tokens and six blocks, with telemetry off. This is 24 launches with a 420-second experiment budget. CPU dispatch may choose a different DLL on another processor. Stop on a failed probe and review the manifest. Do not bypass the checks.

~~~powershell
& $cli inspect --config experiments/baseline.json
& $cli validate --config experiments/candidate.json
& $cli run --config experiment.json --out new-run
& $cli compare --bundle new-run --policy policy.json --aa --out analysis
& $cli report --comparison analysis --bundle new-run --policy policy.json --out rendered --format html
& $cli export --comparison analysis --bundle new-run --policy policy.json --out curated --format reproduction
~~~

Run each line separately. Use new output directories on repeat runs. A completed run prints **COMPLETE 24/24**. An example comparison prints **INCONCLUSIVE AA_QUALITY_INSUFFICIENT** (exit 23). You can still open rendered/report.html and inspect analysis/noise_analysis.json. The curated directory needs human review before sharing. Keep new-run private.

## Reading a result

A/A checks repeatability. The example [real measurement](examples/cpu-aa/) had a ratio of 1.0224 and a 95% interval of 0.9541 to 1.0955, outside the required 0.95 to 1.05. It remained INCONCLUSIVE. A new run can differ.

For a version comparison use an independently measured matching A/A with --aa-bundle instead of --aa. With all gates satisfied, GOOD means the upper degradation bound is below the policy threshold. BAD means the lower bound is above it. INCONCLUSIVE means there is insufficient evidence for either claim. GOOD does not establish a speedup.

| Exit | Meaning |
|---|---|
| 0 | Success, GOOD or STABLE |
| 20 / 21 | Invalid probe / untestable probe or partial run |
| 22 / 23 | BAD / INCONCLUSIVE |
| 24 / 25 | INVALID / UNTESTABLE comparison |
| 64 / 130 | Configuration or output error / cancelled run |

## Limits and development

Only use trusted local files. Matching hashes cannot establish authorship. Windows process and filesystem checks have race windows. Measurements from correlated blocks may give overconfident intervals. Reproduction exports omit private raw evidence and require original assets for a new run. Full reporting and export are limited to the supported manifest family. See [security](SECURITY.md).

From the repository root, install the development dependencies and run the hardware-free suite.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" coverage
.\.venv\Scripts\python.exe -m pytest -q
~~~

See [contributing](CONTRIBUTING.md). Next priorities are independent Windows validation, stronger device attribution and more evidence about correlated measurements.

## License and ownership

InferBisect is licensed under the [Apache License 2.0](LICENSE). Obtain llama.cpp and model files separately under their respective licenses.

r4ynguyxn is the sole owner and maintainer of InferBisect.

Copyright 2026 r4ynguyxn
