# InferBisect

    InferBisect | INCONCLUSIVE
    No performance claim. Check failed gates before interpreting even a narrow interval.
    Validity VALID | AA_QUALITY_INSUFFICIENT
    Degradation -2.24% | CI [-9.55%, +4.59%]
    Primary bench.generation_tps (tokens/s, higher is better)
    Experiment aa | bench cpu | {'cpu_count': 32, 'architecture': 'AMD64', 'os': 'Windows'}
    Configuration {'threads': 4, 'batch': 256, 'ubatch': 256, 'prompt_tokens': 256, 'generation_tokens': 128, 'gpu_layers': 0} | warmup internal | repetitions 1 | telemetry {'mode': 'disabled', 'interval_ms': 500}
    baseline b10428 commit 885c5bbe8e04dc78db25beb911a2715312ad7b54 executable SHA256 782b5728ac1b87fc2cd3a8a7c836a0e836d847e7a0abfb92366b503f9a31e532
    candidate b10428 commit 885c5bbe8e04dc78db25beb911a2715312ad7b54 executable SHA256 782b5728ac1b87fc2cd3a8a7c836a0e836d847e7a0abfb92366b503f9a31e532
    Model bartowski/Qwen2.5-0.5B-Instruct-GGUF SHA256 6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653
    Runs 24/24 complete | blocks 6/6 | excluded []
    Descriptive results | B/A 1.022354923600009 | positive degradation means worse
    Degradation -2.2354923600008902 % | 95% CI [-9.553122641969969, 4.593354839822828] % | threshold 10%
    Decision scope quality assessment
    A/A INCONCLUSIVE | CV fractions {'A': 0.07062475247017609, 'B': 0.02826364382051973} limit 0.08 | ratio CI [0.9540664516017717, 1.0955312264196997] tolerance 0.05
    Checks {'sufficient_blocks': True, 'two_sided_ci_inside_tolerance': False, 'within_arm_cv': True, 'temporal_drift': True, 'order_effect': True, 'outliers': False, 'multimodal': True} | drift 0.02705661461180764 | order 0.015418280889672564
    Check background load and drift. Repeat a predeclared independent A/A before A/B.
    Unverified []
    Assumes independent block effects suitable for a paired t interval. Local hashes do not establish authenticity.
    Bundle SHA256 271e85bf849bb30864f9af58f6215c89ffcca98f3b9de5f9c50e0af558d63e7b | policy SHA256 b2e05423eb736ba9fffe8f0393a62b4e015c167576f6811bcf5dc792a4b3bff9
    Review manifests and assets, run inferbisect run with the original plan, then compare using the same policy and matching A/A. See reproduction README.md.
    Execution order | arm | primary | prompt tokens/s | generation tokens/s
    b000-r0 | A | 51.721347 | 288.076902 | 51.721347
    b000-r1 | B | 61.723222 | 290.686485 | 61.723222
    b000-r2 | B | 62.535219 | 293.68771 | 62.535219
    b000-r3 | A | 60.942526 | 292.002075 | 60.942526
    b001-r0 | B | 61.088947 | 296.82536 | 61.088947
    b001-r1 | A | 55.282607 | 295.406623 | 55.282607
    b001-r2 | A | 54.279334 | 218.433613 | 54.279334
    b001-r3 | B | 61.247114 | 289.304732 | 61.247114
    b002-r0 | A | 63.414145 | 292.957865 | 63.414145
    b002-r1 | B | 62.535194 | 300.489305 | 62.535194
    b002-r2 | B | 61.779336 | 282.685419 | 61.779336
    b002-r3 | A | 63.708403 | 300.470013 | 63.708403
    b003-r0 | B | 61.955769 | 297.941596 | 61.955769
    b003-r1 | A | 60.37633 | 291.975532 | 60.37633
    b003-r2 | A | 64.732965 | 295.709327 | 64.732965
    b003-r3 | B | 62.202524 | 300.329682 | 62.202524
    b004-r0 | A | 63.673574 | 301.665559 | 63.673574
    b004-r1 | B | 60.597427 | 292.083732 | 60.597427
    b004-r2 | B | 62.740239 | 256.432114 | 62.740239
    b004-r3 | A | 60.95275 | 288.226034 | 60.95275
    b005-r0 | B | 62.11232 | 301.11986 | 62.11232
    b005-r1 | A | 59.561007 | 268.884516 | 59.561007
    b005-r2 | A | 63.480252 | 301.718463 | 63.480252
    b005-r3 | B | 56.273608 | 260.549799 | 56.273608
    Block B/A in included order [1.1066021068290988, 1.1166385615363834, 0.9778954802958877, 0.9929989161022525, 0.9897463537911725, 0.9614814707656454]
