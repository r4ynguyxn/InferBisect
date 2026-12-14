# Independent Windows check

Status at preparation: no second machine tested. Use a Windows 11 x64 machine you control, Python 3.12, an ASCII directory, a trusted copy of this candidate and the separately obtained assets in the [Quick Start](../README.md). Verify example checksums and asset SHA-256. Ensure at least 2 GiB of available RAM before starting. Record the CPU family and power mode without personal identifiers.

For a short smoke check, copy the example as described in the Quick Start. After entering work, create a one-block plan.

~~~powershell
$plan = Get-Content experiment.json -Raw | ConvertFrom-Json
$plan.blocks = 1
$plan | ConvertTo-Json -Depth 12 | Set-Content smoke.json -Encoding utf8
~~~

Follow the six Quick Start commands with smoke.json as the run config. Expect two VALID probes, 4/4 completed processes, exit 23 for insufficient blocks and new HTML and export directories. If a probe fails, check CPU DLL selection, asset paths and hashes. Do not weaken checks. Use separate directories for the full six-block example.

Optional CUDA only with a separately reviewed CUDA manifest pair, model and matching runtime. Use inspect and validate on those manifests first. Check the observed layers, backend and loaded DLLs. Run one matching GPU block only if both probes pass and the plan explicitly names CUDA. The supplied example is CPU-only. Skip GPU if these prerequisites are absent.

Record package and Python versions, installation outcome, command exit codes, counts, quality flags, report readability and any confusing steps. Do not post personal paths, host names, GPU UUIDs, prompts, raw logs or credentials. Review all data before deciding whether to share feedback.
