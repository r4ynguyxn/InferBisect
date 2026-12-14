"""Versioned metric contracts for existing llama-bench and llama-server evidence."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Metric:
    identifier: str
    adapter: str
    unit: str
    direction: str
    observation_unit: str
    aggregation: str
    source: str


def _metric(identifier: str, adapter: str, unit: str, direction: str,
            observation_unit: str, aggregation: str, source: str) -> Metric:
    return Metric(identifier, adapter, unit, direction, observation_unit, aggregation, source)


METRICS: dict[str, Metric] = {
    "bench.prompt_tps": _metric("bench.prompt_tps", "bench", "tokens/s", "higher",
                                "process", "one avg_ts per process; internal samples nested",
                                "metrics.prompt_processing_tps.value"),
    "bench.generation_tps": _metric("bench.generation_tps", "bench", "tokens/s", "higher",
                                    "process", "one avg_ts per process; internal samples nested",
                                    "metrics.generation_tps.value"),
    "server.startup_ms": _metric("server.startup_ms", "server", "ms", "lower", "session",
                                 "one startup duration per server session", "metrics.startup_ms"),
}
for stage in ("first", "repeated"):
    for suffix, unit, direction, source in (
        ("prompt_tps", "tokens/s", "higher", "timings.prompt_per_second"),
        ("generation_tps", "tokens/s", "higher", "timings.predicted_per_second"),
        ("client_latency_ms", "ms", "lower", "client_latency_ms"),
        ("prompt_ms", "ms", "lower", "timings.prompt_ms"),
        ("generation_ms", "ms", "lower", "timings.predicted_ms"),
    ):
        identifier = f"server.{stage}.{suffix}"
        METRICS[identifier] = _metric(
            identifier, "server", unit, direction, "session",
            f"one {stage} request per independently launched server session",
            f"metrics.requests[{stage}].{source}",
        )


def contract(identifier: str) -> dict[str, str]:
    if identifier not in METRICS:
        raise ValueError("UNKNOWN_METRIC")
    result = asdict(METRICS[identifier])
    result["numeric_domain"] = "positive finite real, excluding bool"
    return result


def extract(run: dict[str, Any], identifier: str) -> float:
    if identifier not in METRICS:
        raise ValueError("UNKNOWN_METRIC")
    metric = METRICS[identifier]
    if run.get("adapter") != metric.adapter:
        raise ValueError("METRIC_ADAPTER_MISMATCH")
    values = run["metrics"]
    if identifier == "bench.prompt_tps":
        value = values["prompt_processing_tps"]["value"]
    elif identifier == "bench.generation_tps":
        value = values["generation_tps"]["value"]
    elif identifier == "server.startup_ms":
        value = values["startup_ms"]
    else:
        stage = identifier.split(".")[1]
        suffix = identifier.split(".")[2]
        matches = [r for r in values["requests"] if r["stage"] == stage]
        if len(matches) != 1:
            raise ValueError("REQUEST_STAGE_MISMATCH")
        request = matches[0]
        field = {
            "prompt_tps": ("timings", "prompt_per_second"),
            "generation_tps": ("timings", "predicted_per_second"),
            "client_latency_ms": ("client_latency_ms",),
            "prompt_ms": ("timings", "prompt_ms"),
            "generation_ms": ("timings", "predicted_ms"),
        }[suffix]
        value = request
        for part in field:
            value = value[part]
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("INVALID_METRIC_VALUE")
    return float(value)
