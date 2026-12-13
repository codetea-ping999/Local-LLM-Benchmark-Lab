"""Command line interface: doctor, models, run, summarize, validate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .collectors import system
from .compare import render_csv, render_text, summarize
from .config import ConfigError, load_experiment
from .engines.base import EngineError
from .engines.ollama import DEFAULT_BASE_URL, OllamaAdapter
from .runner import run_experiment
from .storage import read_records


def _print_json(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def cmd_doctor(args) -> int:
    report = {"llmbench": __version__, "environment": system.snapshot(), "engine": None}
    status = 0
    try:
        adapter = OllamaAdapter(args.base_url)
        report["engine"] = {"name": "ollama", "version": adapter.version(),
                            "installed_models": len(adapter.list_models())}
    except EngineError as exc:
        report["engine"] = {"name": "ollama", "error_code": exc.code, "message": str(exc)}
        status = 1
    _print_json(report)
    return status


def cmd_models(args) -> int:
    adapter = OllamaAdapter(args.base_url)
    _print_json([m.as_dict() for m in adapter.list_models()])
    return 0


def cmd_run(args) -> int:
    exp = load_experiment(args.config)
    if args.base_url:
        exp.base_url = args.base_url
    result = run_experiment(exp, args.out, progress=lambda msg: print(msg, file=sys.stderr))
    print(f"wrote {result.path}", file=sys.stderr)
    print(f"measured: ok={result.counts['ok']} failed={result.counts['failed']}", file=sys.stderr)
    if result.aborted_reason:
        print(f"ABORTED: {result.aborted_reason}", file=sys.stderr)
    if result.digest_stable is False:
        print("WARNING: model digest changed during the run or could not be re-checked", file=sys.stderr)
    return 0 if not result.aborted_reason and result.digest_stable else 1


def _collect(paths: list[str]) -> tuple[list[dict], list[str]]:
    records, problems = [], []
    for p in paths:
        path = Path(p)
        files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        for f in files:
            recs, probs = read_records(f)
            records += recs
            problems += [f"{f.name}: {msg}" for msg in probs]
    return records, problems


def cmd_summarize(args) -> int:
    records, problems = _collect(args.paths)
    for msg in problems:
        print(f"SKIPPED: {msg}", file=sys.stderr)
    summary = summarize(records)
    if args.format == "json":
        _print_json(summary)
    elif args.format == "csv":
        sys.stdout.write(render_csv(summary))
    else:
        sys.stdout.write(render_text(summary))
    return 0


def cmd_validate(args) -> int:
    records, problems = _collect(args.paths)
    for msg in problems:
        print(msg)
    print(f"{len(records)} valid records, {len(problems)} problems")
    return 1 if problems else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmbench", description="Reproducible local LLM benchmarks")
    parser.add_argument("--version", action="version", version=f"llmbench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="show environment and engine status")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("models", help="list installed Ollama models with digests (never pulls)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("run", help="run an experiment config and write a JSONL run file")
    p.add_argument("--config", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--base-url", help="override engine.base_url (loopback only)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("summarize", help="aggregate run files by comparison key")
    p.add_argument("paths", nargs="+", help="JSONL files or directories")
    p.add_argument("--format", choices=("text", "csv", "json"), default="text")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("validate", help="check run files against run-v1")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_validate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except EngineError as exc:
        print(f"engine error [{exc.code}]: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
