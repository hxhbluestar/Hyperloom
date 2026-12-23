# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pure request metrics from the pinned Hyperloom 1.3.0 dataset client."""

import math
from dataclasses import dataclass

PERCENTILE_METRICS = ("ttft", "tpot", "e2el")


@dataclass
class RequestOutput:
    """One request as InferenceX's ``RequestFuncOutput`` records it, and the HTTP ``status`` the server answered
    (0 when it answered none)."""

    success: bool = False
    status: int = 0
    latency: float = 0.0
    ttft: float = 0.0
    prompt_len: int = 0
    output_tokens: int = 0
    generated_text: str = ""
    error: str = ""


def percentile(values: list[float], p: float) -> float:
    """``numpy.percentile`` with its default linear interpolation."""
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _stats(name: str, seconds: list[float], percentiles: list[float]) -> dict[str, float]:
    values = [value * 1000 for value in seconds] or [0.0]
    mean = sum(values) / len(values)
    stats = {
        f"mean_{name}_ms": mean,
        f"median_{name}_ms": percentile(values, 50),
    }
    for p in percentiles:
        stats[f"p{int(p) if int(p) == p else p}_{name}_ms"] = percentile(values, p)
    return stats


def summarize(outputs: list[RequestOutput], duration: float, percentiles: list[float]) -> dict[str, object]:
    """The metrics of InferenceX's ``calculate_metrics`` a fixed round reads, keyed as its result saves them."""
    done = [out for out in outputs if out.success]
    total_input, total_output = sum(out.prompt_len for out in done), sum(out.output_tokens for out in done)
    tpots = [(out.latency - out.ttft) / (out.output_tokens - 1) for out in done if out.output_tokens > 1]
    result: dict[str, object] = {
        "completed": len(done),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "request_throughput": len(done) / duration,
        "output_throughput": total_output / duration,
        "total_token_throughput": (total_input + total_output) / duration,
    }
    latencies = {
        "ttft": [out.ttft for out in done],
        "tpot": tpots,
        "e2el": [out.latency for out in done],
    }
    for name in PERCENTILE_METRICS:
        result.update(_stats(name, latencies[name], percentiles))
    return result
