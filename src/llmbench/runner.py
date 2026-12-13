"""Experiment runner: warmup + measured repeats, one JSONL record per attempt (FR-05)."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import secrets
from collections.abc import Callable
from pathlib import Path

from . import RUN_SCHEMA_VERSION, __version__
from .collectors import system
from .config import Experiment
from .engines.base import STATUS_CANCELLED, STATUS_OK, EngineError
from .engines.ollama import OllamaAdapter
from .metrics import METRIC_DEFINITION_VERSION, compute_metrics
from .storage import RunWriter


def utc_now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def new_run_id() -> str:
    stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(4)}"


def config_hash(effective: dict) -> str:
    canonical = json.dumps(effective, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


class RunResult:
    def __init__(self, path: Path, run_id: str):
        self.path = path
        self.run_id = run_id
        self.counts = {"ok": 0, "failed": 0}
        self.aborted_reason: str | None = None
        self.digest_stable: bool | None = None


def run_experiment(
    exp: Experiment,
    out_dir: str | Path,
    adapter: OllamaAdapter | None = None,
    env_snapshot: Callable[[], dict] = system.snapshot,
    progress: Callable[[str], None] = lambda _msg: None,
) -> RunResult:
    adapter = adapter or OllamaAdapter(exp.base_url)
    engine_version = adapter.version()
    model = adapter.resolve_model(exp.model)  # raises model_not_installed; never pulls
    environment = env_snapshot()
    environment["engine"] = {"name": adapter.name, "version": engine_version}

    effective = exp.effective_config()
    comparison = {
        # Fields that must match for attempts to be aggregated together (FR-07).
        "engine": adapter.name,
        "engine_version": engine_version,
        "metric_definition_version": METRIC_DEFINITION_VERSION,
        "model_digest": model.digest,
        "model_digest_kind": model.digest_kind,
        "workload_id": exp.workload.id,
        "workload_version": exp.workload.version,
        "workload_hash": exp.workload.hash,
        "config_hash": config_hash(effective),
        "cache_policy": exp.cache_policy,
        "machine_alias": exp.machine_alias,
    }

    run_id = new_run_id()
    path = Path(out_dir) / f"{exp.experiment_id}_{run_id}.jsonl"
    result = RunResult(path, run_id)
    request = exp.generate_request()

    plan = [("warmup", i) for i in range(exp.warmup)] + [("measure", i) for i in range(exp.repeats)]
    with RunWriter(path) as writer:
        for phase, index in plan:
            record = {
                "schema_version": RUN_SCHEMA_VERSION,
                "record_type": "attempt",
                "tool_version": __version__,
                "run_id": run_id,
                "experiment_id": exp.experiment_id,
                "attempt_index": index,
                "phase": phase,
                "started_at_utc": utc_now(),
                "metric_definition_version": METRIC_DEFINITION_VERSION,
                "comparison": comparison,
                "model": model.as_dict(),
                "environment": environment,
                "effective_config": effective,
                "status": STATUS_OK,
                "error_code": None,
                "done_reason": None,
                "metrics": {},
                "raw": {},
                "missing_reasons": {},
            }
            cancelled = False
            try:
                obs = adapter.measure(request, exp.timeout_s)
                metrics, raw, missing = compute_metrics(obs)
                record.update(metrics=metrics, raw=raw, missing_reasons=missing,
                              done_reason=obs.final.get("done_reason"))
            except EngineError as exc:
                record.update(status=exc.status, error_code=exc.code)
            except KeyboardInterrupt:
                record.update(status=STATUS_CANCELLED, error_code="interrupted")
                cancelled = True
            writer.write(record)

            ok = record["status"] == STATUS_OK
            if phase == "measure":
                result.counts["ok" if ok else "failed"] += 1
            progress(f"{phase} #{index + 1}: {record['status']}"
                     + (f" ({record['error_code']})" if record["error_code"] else ""))
            if cancelled:
                result.aborted_reason = "interrupted"
                break
            if phase == "warmup" and not ok:
                # A failed warmup invalidates the condition: stop and keep the cause.
                result.aborted_reason = f"warmup failed: {record['error_code']}"
                break

        digest_after = None
        try:
            digest_after = adapter.resolve_model(exp.model).digest
        except EngineError:
            pass
        result.digest_stable = digest_after is not None and digest_after == model.digest
        writer.write({
            "schema_version": RUN_SCHEMA_VERSION,
            "record_type": "run_summary",
            "run_id": run_id,
            "experiment_id": exp.experiment_id,
            "finished_at_utc": utc_now(),
            "digest_before": model.digest,
            "digest_after": digest_after,
            "digest_stable": result.digest_stable,
            "aborted_reason": result.aborted_reason,
            "residency": adapter.running_models(),
            "counts": result.counts,
        })
    return result
