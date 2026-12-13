"""Descriptive statistics used by summaries."""

from __future__ import annotations

import math
import statistics

# Below this many samples a P95 is shown as reference only (protocol v0.1).
P95_MIN_SAMPLES = 20


def percentile_nearest_rank(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if not 0 < pct <= 100:
        raise ValueError("pct must be in (0, 100]")
    ordered = sorted(values)
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def mad(values: list[float]) -> float | None:
    if not values:
        return None
    med = statistics.median(values)
    return statistics.median(abs(v - med) for v in values)


def describe(values: list[float | None]) -> dict:
    """Summarise ``values``; ``None`` entries are counted as excluded, not dropped silently."""
    present = [v for v in values if v is not None]
    excluded = len(values) - len(present)
    if not present:
        return {"n": 0, "excluded": excluded, "median": None, "p95": None,
                "p95_reference_only": True, "min": None, "max": None, "mad": None}
    return {
        "n": len(present),
        "excluded": excluded,
        "median": statistics.median(present),
        "p95": percentile_nearest_rank(present, 95),
        "p95_reference_only": len(present) < P95_MIN_SAMPLES,
        "min": min(present),
        "max": max(present),
        "mad": mad(present),
    }
