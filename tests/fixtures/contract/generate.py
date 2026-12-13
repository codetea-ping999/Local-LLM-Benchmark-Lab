"""Generate the API-independent contract fixtures.

Run from the repository root:  python tests/fixtures/contract/generate.py

Each Ollama case is one JSON file under ``ollama/``:

    {
      "id": str,
      "description": str,
      "request_sent_ms": 0,
      "chunks": [{"t_ms": float, "data_b64": str}, ...],   # raw bytes as received
      "expected": {...}                                   # see README.md
    }

``chunks`` are raw transport reads, so a JSON line or a UTF-8 character may be
split across two chunks. ``t_ms`` is the client monotonic time at which the
chunk was received, relative to the request being sent.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NS = 1_000_000  # ns per ms

DONE_STATS = {
    "total_duration": 2_500 * NS,
    "load_duration": 300 * NS,
    "prompt_eval_count": 40,
    "prompt_eval_duration": 200 * NS,
    "eval_count": 50,
    "eval_duration": 1_000 * NS,
}


def line(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def chunk(t_ms: float, data: bytes) -> dict:
    return {"t_ms": t_ms, "data_b64": base64.b64encode(data).decode("ascii")}


def part(model="fixture-model:1b", **kw) -> dict:
    return {"model": model, "created_at": "2026-12-13T00:00:00Z", "done": False, **kw}


def done(**overrides) -> dict:
    d = {
        "model": "fixture-model:1b",
        "created_at": "2026-12-13T00:00:01Z",
        "response": "",
        "done": True,
        "done_reason": "stop",
        **DONE_STATS,
    }
    for k, v in overrides.items():
        if v is _DROP:
            d.pop(k, None)
        else:
            d[k] = v
    return d


_DROP = object()

OK_METRICS = {
    "load_ms": 300.0,
    "prompt_tokens": 40,
    "output_tokens": 50,
    "prefill_tps": 200.0,  # 40 / 0.2 s
    "decode_tps": 50.0,  # 50 / 1.0 s
}


def ok(ttft, visible, e2e, stop="stop", text="", thinking="", **metric_overrides):
    m = {"ttft_ms": ttft, "first_visible_ms": visible, "e2e_ms": e2e, **OK_METRICS}
    m.update(metric_overrides)
    return {
        "status": "ok",
        "stop_reason": stop,
        "error_code": None,
        "response_text": text,
        "thinking_text": thinking,
        "metrics": m,
    }


def err(code, e2e=None):
    return {"status": "error", "error_code": code, "metrics": {"e2e_ms": e2e}}


CASES = []


def case(id, description, chunks, expected):
    CASES.append(
        {
            "id": id,
            "description": description,
            "request_sent_ms": 0,
            "chunks": chunks,
            "expected": expected,
        }
    )


# 1. plain streaming answer
case(
    "basic_stream",
    "Normal response chunks followed by a done chunk with all counters.",
    [
        chunk(120, line(part(response="Hello"))),
        chunk(140, line(part(response=", world"))),
        chunk(900, line(done())),
    ],
    ok(120, 120, 900, text="Hello, world"),
)

# 2. leading empty response chunk must not count as first token
case(
    "leading_empty_chunk",
    "An empty response chunk arrives first; TTFT is the first NON-empty chunk.",
    [
        chunk(50, line(part(response=""))),
        chunk(130, line(part(response="A"))),
        chunk(700, line(done())),
    ],
    ok(130, 130, 700, text="A"),
)

# 3. thinking precedes visible answer
case(
    "thinking_then_response",
    "TTFT counts thinking; first_visible counts only response text.",
    [
        chunk(100, line(part(response="", thinking="Let me"))),
        chunk(160, line(part(response="", thinking=" think."))),
        chunk(400, line(part(response="Answer"))),
        chunk(1000, line(done())),
    ],
    ok(100, 400, 1000, text="Answer", thinking="Let me think."),
)

# 4. thinking only
case(
    "thinking_only",
    "The model only emits thinking; first_visible is null (not 0).",
    [
        chunk(90, line(part(response="", thinking="hmm"))),
        chunk(800, line(done(done_reason="length"))),
    ],
    ok(90, None, 800, stop="length", thinking="hmm"),
)

# 5. no non-empty output at all
case(
    "empty_output",
    "Stream completes but every chunk is empty: TTFT and first_visible are null.",
    [
        chunk(70, line(part(response=""))),
        chunk(300, line(done(eval_count=0, eval_duration=0))),
    ],
    ok(None, None, 300, output_tokens=0, decode_tps=None),
)

# 6. JSON line split across reads
_l1 = line(part(response="split"))
case(
    "line_split_across_chunks",
    "One NDJSON line arrives in two transport reads; time is when the line completes.",
    [
        chunk(100, _l1[:10]),
        chunk(150, _l1[10:]),
        chunk(600, line(done())),
    ],
    ok(150, 150, 600, text="split"),
)

# 7. UTF-8 multibyte char split across reads
_l2 = line(part(response="日本語"))
_cut = _l2.index("本".encode()) + 1  # cut inside the 3-byte char
case(
    "utf8_split_across_chunks",
    "A multi-byte UTF-8 character is split between reads and must decode intact.",
    [
        chunk(100, _l2[:_cut]),
        chunk(130, _l2[_cut:]),
        chunk(600, line(done())),
    ],
    ok(130, 130, 600, text="日本語"),
)

# 8. several lines in one read, plus blank lines and CRLF
case(
    "multiple_lines_one_chunk_crlf",
    "Multiple lines in one read, CRLF endings and blank lines are tolerated.",
    [
        chunk(
            110,
            json.dumps(part(response="a")).encode() + b"\r\n\r\n"
            + json.dumps(part(response="b")).encode() + b"\r\n",
        ),
        chunk(500, line(done())),
    ],
    ok(110, 110, 500, text="ab"),
)

# 9. final done line without trailing newline
case(
    "done_without_trailing_newline",
    "The last line has no newline but is complete JSON; accept it at EOF.",
    [
        chunk(100, line(part(response="x"))),
        chunk(500, json.dumps(done()).encode()),
    ],
    ok(100, 100, 500, text="x"),
)

# 10. stream ends without done
case(
    "missing_done",
    "Connection closes before a done chunk: not a success, no speed metrics.",
    [
        chunk(100, line(part(response="partial"))),
        chunk(200, line(part(response=" answer"))),
    ],
    err("incomplete_stream"),
)

# 11. truncated final JSON
case(
    "truncated_final_line",
    "Stream ends inside a JSON object: incomplete stream, not a parse success.",
    [
        chunk(100, line(part(response="x"))),
        chunk(300, json.dumps(done()).encode()[:25]),
    ],
    err("incomplete_stream"),
)

# 12. NDJSON error object mid-stream
case(
    "ndjson_error",
    "Server sends {\"error\": ...} mid-stream: engine error, message not stored verbatim.",
    [
        chunk(100, line(part(response="x"))),
        chunk(150, line({"error": "model runner has unexpectedly stopped"})),
    ],
    err("engine_error"),
)

# 13. zero eval_duration
case(
    "zero_eval_duration",
    "eval_duration is 0 with eval_count > 0: decode_tps is null, never inf or 0.",
    [
        chunk(100, line(part(response="x"))),
        chunk(400, line(done(eval_duration=0))),
    ],
    ok(100, 100, 400, text="x", decode_tps=None),
)

# 14. missing counters
case(
    "missing_prompt_eval_fields",
    "prompt_eval_count/duration absent (e.g. fully cached): prefill fields null, not 0.",
    [
        chunk(100, line(part(response="x"))),
        chunk(400, line(done(prompt_eval_count=_DROP, prompt_eval_duration=_DROP, load_duration=_DROP))),
    ],
    ok(100, 100, 400, text="x", prompt_tokens=None, prefill_tps=None, load_ms=None),
)

# 15. observed zero load
case(
    "observed_zero_load",
    "load_duration reported as 0 is an observed zero and stays 0.0 (not null).",
    [
        chunk(100, line(part(response="x"))),
        chunk(400, line(done(load_duration=0))),
    ],
    ok(100, 100, 400, text="x", load_ms=0.0),
)

# 16. non-JSON garbage line
case(
    "invalid_json_line",
    "A line that is not JSON is a protocol error, not silently skipped.",
    [
        chunk(100, line(part(response="x"))),
        chunk(120, b"<html>proxy error</html>\n"),
        chunk(400, line(done())),
    ],
    err("invalid_stream"),
)


# ---------------------------------------------------------------- storage


def run_record(run_id: str, **overrides) -> dict:
    """An ``attempt`` record in the run-v1 shape used by ``llmbench.storage``."""
    r = {
        "schema_version": "run-v1",
        "record_type": "attempt",
        "run_id": run_id,
        "experiment_id": "exp-fixture",
        "attempt_index": 0,
        "phase": "measure",
        "started_at_utc": "2026-12-13T00:00:00Z",
        "status": "ok",
        "metric_definition_version": "ollama-stream-v1",
        "comparison": {},
        "metrics": {"ttft_ms": 120.0, "e2e_ms": 900.0, "decode_tps": 50.0},
        "missing_reasons": {},
    }
    r.update(overrides)
    return r


def jl(*records) -> str:
    return "".join(json.dumps(r) + "\n" for r in records)


STORAGE = {
    "valid.jsonl": (
        jl(run_record("r1"), run_record("r2", attempt_index=1)),
        {"valid": True, "records": 2},
    ),
    "duplicate_run_id.jsonl": (
        jl(run_record("r1"), run_record("r1")),
        {"valid": False, "error": "duplicate_run_id", "line": 2},
    ),
    "partial_last_line.jsonl": (
        jl(run_record("r1")) + json.dumps(run_record("r2"))[:40],
        {"valid": False, "error": "incomplete_line", "line": 2, "complete_records": 1},
    ),
    "unknown_schema_version.jsonl": (
        jl(run_record("r1", schema_version="run-v99")),
        {"valid": False, "error": "unknown_schema_version", "line": 1},
    ),
    "nan_metric.jsonl": (
        json.dumps(run_record("r1", metrics={"ttft_ms": float("nan"), "e2e_ms": 900.0})) + "\n",
        {"valid": False, "error": "non_finite_metric", "line": 1},
    ),
    "negative_metric.jsonl": (
        jl(run_record("r1", metrics={"ttft_ms": -1.0, "e2e_ms": 900.0})),
        {"valid": False, "error": "negative_metric", "line": 1},
    ),
    "utf8_bom.jsonl": (
        "﻿" + jl(run_record("r1")),
        {"valid": False, "error": "encoding", "line": 1},
    ),
}


def main() -> None:
    out = ROOT / "ollama"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    for c in CASES:
        (out / f"{c['id']}.json").write_text(
            json.dumps(c, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    sdir = ROOT / "storage"
    sdir.mkdir(exist_ok=True)
    expectations = {}
    for name, (content, exp) in STORAGE.items():
        (sdir / name).write_bytes(content.encode("utf-8"))
        expectations[name] = exp
    (sdir / "expected.json").write_text(
        json.dumps(expectations, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(CASES)} ollama cases, {len(STORAGE)} storage cases")


if __name__ == "__main__":
    main()
