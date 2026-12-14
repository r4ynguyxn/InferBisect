# CPU A/A | measured example

This is a curated same-machine Windows measurement from the 0.4.1 release audit. Both arms ran llama.cpp b10428 with Qwen2.5 0.5B Q4_K_M. The policy was fixed before measurement. The six balanced blocks include all 24 processes. Other analysis was running on this machine. Background load was not measured separately.

The result is **INCONCLUSIVE**. Both arm CVs passed the 8% limit, but the 95% B/A interval [0.9541, 1.0955] exceeded the equivalence window [0.95, 1.05]. Three runs were flagged and retained. No speedup or regression claim follows.

Read report.md or open report.html offline. The CSV contains one completed process per row in order, with the prompt and generation rates kept separate. The policy and manifests support a fresh run via the [Quick Start](../../README.md). No executable or model is included. This curated example is not an input to compare. The original private bundle and original policy digests in the report refer to the source measurement, not to the reformatted files here.

Verify a trusted copy of checksums.sha256 from this directory before adding assets.

~~~powershell
Get-Content checksums.sha256 | ForEach-Object {
    $digest, $file = $_ -split '  ', 2
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file -ErrorAction Stop).Hash -ne $digest) { throw "Mismatch in $file" }
}
~~~
