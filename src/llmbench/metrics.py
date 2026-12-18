"""Metric definitions (see docs/benchmark-protocol.md).

Rules: ``None`` means "not observed", ``0`` means "observed zero". Raw server
counters are kept next to the derived values, and every ``None`` carries a reason
in ``missing_reasons`` so that gaps are never silently turned into zeros.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

METRIC_DEFINITION_VERSION = "ollama-stream-v1"

# Raw counters reported in the final ``done`` chunk of Ollama /api/generate.
RAW_COUNTERS = (
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
)


@dataclass
class StreamObservation:
    """Client-side timestamps (seconds from a monotonic high-resolution clock) of one streamed request."""

    sent_at: float
    first_chunk_at: float | None = None  # first non-empty thinking or response
    first_visible_at: float | None = None  # first non-empty response
    done_at: float | None = None
    final: dict = field(default_factory=dict)  # the ``done`` chunk
    output_chars: int = 0
    thinking_chars: int = 0


def _non_negative_int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def ns_to_ms(ns: int | None) -> float | None:
    return None if ns is None else ns / 1e6


def tokens_per_second(count: int | None, duration_ns: int | None) -> float | None:
    if count is None or duration_ns is None or duration_ns <= 0:
        return None
    value = count / (duration_ns / 1e9)
    return value if math.isfinite(value) else None


def _elapsed_ms(start: float, end: float | None) -> float | None:
    return None if end is None else (end - start) * 1000.0


def compute_metrics(obs: StreamObservation) -> tuple[dict, dict, dict]:
    """Return ``(metrics, raw, missing_reasons)`` for one completed stream."""
    raw = {name: _non_negative_int(obs.final.get(name)) for name in RAW_COUNTERS}
    missing: dict[str, str] = {}

    metrics = {
        "ttft_ms": _elapsed_ms(obs.sent_at, obs.first_chunk_at),
        "first_visible_ms": _elapsed_ms(obs.sent_at, obs.first_visible_at),
        "e2e_ms": _elapsed_ms(obs.sent_at, obs.done_at),
        "server_total_ms": ns_to_ms(raw["total_duration"]),
        "load_ms": ns_to_ms(raw["load_duration"]),
        "prompt_tokens": raw["prompt_eval_count"],
        "output_tokens": raw["eval_count"],
        "prefill_tps": tokens_per_second(raw["prompt_eval_count"], raw["prompt_eval_duration"]),
        "decode_tps": tokens_per_second(raw["eval_count"], raw["eval_duration"]),
        "output_chars": obs.output_chars,
        "thinking_chars": obs.thinking_chars,
    }

    if obs.first_chunk_at is None:
        missing["ttft_ms"] = "no non-empty chunk received"
    if obs.first_visible_at is None:
        missing["first_visible_ms"] = (
            "only thinking output received" if obs.thinking_chars else "no visible response received"
        )
    if obs.done_at is None:
        missing["e2e_ms"] = "done chunk not received"
    for name, counter in (
        ("server_total_ms", "total_duration"),
        ("load_ms", "load_duration"),
        ("prompt_tokens", "prompt_eval_count"),
        ("output_tokens", "eval_count"),
    ):
        if metrics[name] is None:
            missing[name] = f"{counter} not reported by engine"
    for name, count, duration in (
        ("prefill_tps", "prompt_eval_count", "prompt_eval_duration"),
        ("decode_tps", "eval_count", "eval_duration"),
    ):
        if metrics[name] is None:
            if raw[count] is None or raw[duration] is None:
                missing[name] = f"{count} or {duration} not reported by engine"
            else:
                missing[name] = f"{duration} is zero"
    return metrics, raw, missing
