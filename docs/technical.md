# What a comparison measures

## Execution and evidence

The CLI loads two asset manifests and a plan. Each manifest specifies source revision, executable, model, archive and DLL digests, expected build, backend, offload and configuration. Paths are relative to the chosen root. Review the [CPU manifest](../examples/cpu-aa/experiments/baseline.json). Hashes and runtime self-reports establish local consistency only.

The Windows coordinator runs one process at a time. It checks assets before execution and again afterward. The job starts suspended and is assigned to a kill-on-close Job Object before resume. A crash before assignment may leave a suspended process. The child uses a restricted PATH and selected handles. Module observations are snapshots and do not prevent untrusted DLL execution. TCP owner checks before local server requests and path checks before I/O can race concurrent changes. Socket timeouts are not hard wall limits on slow streams. Keep the working directory private.

The bench adapter records prompt processing and token generation in tokens/s, using one reported average per process. Repetitions stay nested. The server adapter separates startup, first request and repeated request. Client latency and server timings are distinct. One session supplies one value for the selected phase. Backend availability alone does not establish execution. CUDA uses runtime evidence and observed offload. NVML sampling is optional and off by default. A sampled index does not establish which GPU executed the work. Missing identity can prevent confirmation.

## Decision rule

Within one ABBA or BAAB block, subtract the mean log value for A from the mean log value for B. Across n complete blocks, exponentiate the mean contrast to estimate the geometric mean of block ratios B/A. The two-sided interval exponentiates mean plus or minus the Student t critical value with n−1 degrees of freedom times the contrast sample SD divided by sqrt(n). Blocks are the units of uncertainty. Incomplete blocks are recorded and block confirmation.

For throughput, degradation is 100 × (1 − B/A), with interval endpoints reversed. For duration it is 100 × (B/A − 1). Positive means worse. The example policy requires six complete blocks, matching hardware, independent A/A evidence, and gates for CV, drift, order, outliers, separated clusters and interval equivalence. A/A requires the whole interval strictly inside ±5%. A version comparison uses a separate 10% practical threshold. Touching it is inconclusive. An intervention is a configuration comparison. Results cannot identify a responsible commit.

## Sensitivity

The local audit reproduced 6,000 synthetic normal-contrast cases. In a separate fixed-seed sensitivity check (606), each condition used 10,000 sequences of six contrasts. Nominal 95% intervals covered zero 95.20% of the time under independent standard normals, 71.77% with Gaussian AR(1) correlation 0.6 and 82.84% with centered lognormal contrasts. For a linear shift from 0 to 1 standard deviation, 85.52% included the starting value. This last target differs from the changing mean. These simulations illustrate risks and do not calibrate any particular laptop.

## Sharing

The comparison references private evidence and policy digests. Rendering checks consistency and preserves the decision. Export creates a separate allowlisted directory with normalized measurements, public asset references and instructions. Keep API keys, model files, command lines, device identifiers and raw responses out of public reports. A recipient can inspect the measurements and supply their own matching assets. Fresh execution may produce a different result. Direct import requires the original complete bundle.
