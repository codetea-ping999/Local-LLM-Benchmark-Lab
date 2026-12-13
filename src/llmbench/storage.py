"""Versioned JSONL storage (FR-06). One file per run, created exclusively."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from . import RUN_SCHEMA_VERSION
from .engines.base import STATUSES

RECORD_TYPES = ("attempt", "run_summary")
_ATTEMPT_KEYS = ("schema_version", "record_type", "run_id", "experiment_id", "attempt_index", "phase",
                 "started_at_utc", "status", "metric_definition_version", "comparison", "metrics",
                 "missing_reasons")
_SUMMARY_KEYS = ("schema_version", "record_type", "run_id", "experiment_id", "finished_at_utc",
                 "digest_before", "digest_after", "digest_stable")


class RunWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # "x": never overwrite an existing run file.
        self._fh = open(path, "x", encoding="utf-8", newline="\n")  # noqa: SIM115 - closed in close()
        self.path = path

    def write(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
        self._fh.write(line + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _check_numbers(value, where: str, problems: list[str]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or value < 0:
            problems.append(f"{where}: numbers must be finite and non-negative")
    elif isinstance(value, dict):
        for k, v in value.items():
            _check_numbers(v, f"{where}.{k}", problems)


def validate_record(record: dict) -> list[str]:
    problems: list[str] = []
    if not isinstance(record, dict):
        return ["record is not an object"]
    if record.get("schema_version") != RUN_SCHEMA_VERSION:
        return [f"unknown schema_version {record.get('schema_version')!r}"]
    rtype = record.get("record_type")
    if rtype not in RECORD_TYPES:
        return [f"unknown record_type {rtype!r}"]
    required = _ATTEMPT_KEYS if rtype == "attempt" else _SUMMARY_KEYS
    problems += [f"missing key {k!r}" for k in required if k not in record]
    if rtype == "attempt":
        if record.get("status") not in STATUSES:
            problems.append(f"invalid status {record.get('status')!r}")
        if record.get("phase") not in ("warmup", "measure"):
            problems.append(f"invalid phase {record.get('phase')!r}")
        metrics = record.get("metrics")
        if isinstance(metrics, dict):
            _check_numbers(metrics, "metrics", problems)
        elif "metrics" in record:
            problems.append("metrics must be an object")
        if record.get("status") == "ok" and isinstance(metrics, dict) and metrics.get("e2e_ms") is None:
            problems.append("ok attempt without e2e_ms")
    return problems


def read_records(path: str | Path) -> tuple[list[dict], list[str]]:
    """Read a run file, returning valid records and a list of problems (line-numbered)."""
    records: list[dict] = []
    problems: list[str] = []
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b"\n"):
        problems.append("file does not end with a newline (possibly truncated write)")
    seen: set[tuple] = set()
    for lineno, line in enumerate(raw.split(b"\n"), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            problems.append(f"line {lineno}: invalid JSON")
            continue
        issues = validate_record(record)
        if issues:
            problems += [f"line {lineno}: {msg}" for msg in issues]
            continue
        key = (record["record_type"], record["run_id"], record.get("phase"), record.get("attempt_index"))
        if key in seen:
            problems.append(f"line {lineno}: duplicate record {key}")
            continue
        seen.add(key)
        records.append(record)
    return records, problems
