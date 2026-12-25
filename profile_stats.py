"""Descriptive statistics for repeated latency measurements."""
from math import ceil, isfinite
from statistics import median


def summarize(samples):
    if not samples or any(not isfinite(x) or x <= 0 for x in samples):
        raise ValueError("Expected positive finite durations")
    ordered = sorted(samples)
    return dict(median_ms=median(ordered), p95_ms=ordered[ceil(.95*len(ordered))-1])
