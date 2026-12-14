import math

import pytest
from scipy.stats import ttest_1samp

from inferbisect.statistics_engine import (
    paired_log_interval,
    regression_scale,
    verdict_from_interval,
)


def test_paired_interval_matches_independent_scipy_calculation():
    contrasts = [math.log(x) for x in (0.80, 0.84, 0.87, 0.82, 0.86, 0.83)]
    result = paired_log_interval(contrasts, 0.95)
    reference = ttest_1samp(contrasts, 0).confidence_interval(0.95)
    assert result["n_blocks"] == 6
    assert result["ratio_ci"] == pytest.approx([math.exp(reference.low), math.exp(reference.high)])
    assert result["estimate_ratio"] == pytest.approx(math.exp(sum(contrasts) / 6))
    regression = regression_scale(result, "bench.generation_tps")
    assert regression["ci_pct"] == pytest.approx(
        [100 * (1 - math.exp(reference.high)), 100 * (1 - math.exp(reference.low))]
    )
    assert verdict_from_interval(regression, 0.10) == "BAD"


def test_lower_is_better_and_strict_boundaries():
    interval = {"estimate_ratio": 1.2, "ratio_ci": [1.15, 1.25]}
    regression = regression_scale(interval, "server.first.client_latency_ms")
    assert regression["estimate_pct"] == pytest.approx(20)
    assert regression["ci_pct"] == pytest.approx([15, 25])
    assert verdict_from_interval(regression, 0.10) == "BAD"
    assert verdict_from_interval({"ci_pct": [-1, 10]}, 0.10) == "INCONCLUSIVE"
    assert verdict_from_interval({"ci_pct": [10, 20]}, 0.10) == "INCONCLUSIVE"
    assert verdict_from_interval({"ci_pct": [-1, 9.999]}, 0.10) == "GOOD"


def test_zero_variance_and_no_independent_blocks():
    result = paired_log_interval([math.log(0.8)] * 6, 0.95)
    assert result["ratio_ci"] == pytest.approx([0.8, 0.8])
    assert paired_log_interval([0.0], 0.95)["ratio_ci"] is None
    assert paired_log_interval([], 0.95)["ratio_ci"] is None
    with pytest.raises(ValueError, match="INVALID_STATISTICAL_INPUT"):
        paired_log_interval([float("nan"), 0], 0.95)
    with pytest.raises(ValueError, match="RATIO_NUMERIC_RANGE"):
        paired_log_interval([1000.0] * 6, 0.95)
