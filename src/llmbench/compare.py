"""Group attempts by comparison key and summarise them (FR-05, FR-07)."""

from __future__ import annotations

import csv
import io
import json

from .stats import describe

SUMMARY_METRICS = ("ttft_ms", "first_visible_ms", "e2e_ms", "prefill_tps", "decode_tps", "output_tokens")
KEY_FIELDS = ("engine", "engine_version", "metric_definition_version", "model_digest", "workload_hash",
              "config_hash", "cache_policy", "machine_alias")


def _group_key(record: dict) -> tuple:
    comp = record.get("comparison", {})
    return tuple(comp.get(k) for k in KEY_FIELDS)


def summarize(records: list[dict]) -> dict:
    """Return ``{"groups": [...], "warnings": [...]}``.

    Only ``phase == "measure"`` attempts are used. Speed statistics use successful
    attempts only; every attempt counts toward the success-rate denominator.
    """
    groups: dict[tuple, dict] = {}
    warnings: list[str] = []
    unstable_runs = {r["run_id"] for r in records
                     if r.get("record_type") == "run_summary" and r.get("digest_stable") is False}
    for run_id in sorted(unstable_runs):
        warnings.append(f"run {run_id}: model digest changed or could not be re-checked; treat as not comparable")

    for record in records:
        if record.get("record_type") != "attempt" or record.get("phase") != "measure":
            continue
        key = _group_key(record)
        comp = record["comparison"]
        group = groups.setdefault(key, {
            "key": dict(zip(KEY_FIELDS, key)),
            "label": f"{record.get('model', {}).get('ref')} / {comp.get('workload_id')}@{comp.get('workload_version')}"
                     f" / {comp.get('machine_alias') or '-'}",
            "runs": set(), "attempts": 0, "ok": 0, "status_counts": {}, "_values": {m: [] for m in SUMMARY_METRICS},
            "done_reasons": {},
        })
        group["runs"].add(record["run_id"])
        group["attempts"] += 1
        status = record["status"]
        group["status_counts"][status] = group["status_counts"].get(status, 0) + 1
        if status == "ok":
            group["ok"] += 1
            reason = record.get("done_reason") or "unknown"
            group["done_reasons"][reason] = group["done_reasons"].get(reason, 0) + 1
            for m in SUMMARY_METRICS:
                group["_values"][m].append(record["metrics"].get(m))
        if record["run_id"] in unstable_runs:
            group.setdefault("flags", set()).add("digest_unstable")

    out = []
    for group in groups.values():
        values = group.pop("_values")
        group["runs"] = sorted(group["runs"])
        group["flags"] = sorted(group.get("flags", set()))
        group["success_rate"] = group["ok"] / group["attempts"] if group["attempts"] else None
        group["metrics"] = {m: describe(values[m]) for m in SUMMARY_METRICS}
        if group["key"]["model_digest"] is None:
            group["flags"].append("digest_unknown")
        if len(group["done_reasons"]) > 1:
            group["flags"].append("mixed_done_reasons")
        out.append(group)
    out.sort(key=lambda g: g["label"])

    warnings += _mismatch_warnings(out)
    return {"groups": out, "warnings": warnings}


def _mismatch_warnings(groups: list[dict]) -> list[str]:
    """Explain how groups that look alike (same model ref/workload) differ."""
    warnings = []
    by_label_base: dict[str, list[dict]] = {}
    for g in groups:
        base = g["label"].rsplit(" / ", 1)[0]
        by_label_base.setdefault(base, []).append(g)
    for base, members in sorted(by_label_base.items()):
        if len(members) < 2:
            continue
        differing = [f for f in KEY_FIELDS if len({json.dumps(m["key"][f]) for m in members}) > 1]
        warnings.append(f"{base}: {len(members)} groups not aggregated together; differing fields: "
                        + ", ".join(differing))
    return warnings


def _fmt(value, digits=1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_text(summary: dict) -> str:
    lines = []
    for g in summary["groups"]:
        lines.append(f"## {g['label']}")
        lines.append(f"   attempts={g['attempts']} ok={g['ok']} success_rate={_fmt(g['success_rate'], 2)} "
                     f"status={g['status_counts']} runs={len(g['runs'])}"
                     + (f" flags={','.join(g['flags'])}" if g["flags"] else ""))
        lines.append(f"   {'metric':<18}{'n':>4}{'excl':>6}{'median':>12}{'p95':>12}{'min':>12}{'max':>12}")
        for name, d in g["metrics"].items():
            p95 = _fmt(d["p95"]) + ("*" if d["p95"] is not None and d["p95_reference_only"] else "")
            lines.append(f"   {name:<18}{d['n']:>4}{d['excluded']:>6}{_fmt(d['median']):>12}{p95:>12}"
                         f"{_fmt(d['min']):>12}{_fmt(d['max']):>12}")
    if any(d["p95_reference_only"] and d["p95"] is not None
           for g in summary["groups"] for d in g["metrics"].values()):
        lines.append("* p95 from fewer than 20 samples: reference only")
    for w in summary["warnings"]:
        lines.append(f"WARNING: {w}")
    return "\n".join(lines) + "\n"


def render_csv(summary: dict) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["label", *KEY_FIELDS, "attempts", "ok", "success_rate", "flags", "metric",
                     "n", "excluded", "median", "p95", "p95_reference_only", "min", "max", "mad"])
    for g in summary["groups"]:
        for name, d in g["metrics"].items():
            writer.writerow([g["label"], *(g["key"][f] for f in KEY_FIELDS), g["attempts"], g["ok"],
                             g["success_rate"], ";".join(g["flags"]), name, d["n"], d["excluded"],
                             d["median"], d["p95"], d["p95_reference_only"], d["min"], d["max"], d["mad"]])
    return buf.getvalue()
