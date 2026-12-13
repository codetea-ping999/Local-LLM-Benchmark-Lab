import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from llmbench import cli
from llmbench.compare import summarize
from llmbench.config import parse_experiment
from llmbench.engines.ollama import OllamaAdapter
from llmbench.runner import run_experiment
from llmbench.storage import RunWriter, read_records

from .mock_ollama import MockOllama, ndjson, normal_stream

FAKE_ENV = lambda: {"os": {"system": "Test"}, "ram_bytes": 1, "accelerators": None, "missing_reasons": {}}


def experiment(**overrides):
    data = {
        "schema_version": "experiment-v1", "experiment_id": "exp1", "model": "mock",
        "workload": {"id": "w", "version": "1", "prompt": "秘密のプロンプト本文"},
        "options": {"temperature": 0, "seed": 42, "num_predict": 16},
        "warmup": 1, "repeats": 3, "timeout_s": 5, "machine_alias": "pc-a",
    }
    data.update(overrides)
    return parse_experiment(data)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.mock = MockOllama().__enter__()
        self.addCleanup(self.mock.__exit__)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)

    def run_exp(self, exp=None):
        exp = exp or experiment()
        return run_experiment(exp, self.out, adapter=OllamaAdapter(self.mock.base_url), env_snapshot=FAKE_ENV)

    def test_successful_run_writes_valid_jsonl(self):
        self.mock.scenarios = [normal_stream()]
        result = self.run_exp()
        records, problems = read_records(result.path)
        self.assertEqual(problems, [])
        attempts = [r for r in records if r["record_type"] == "attempt"]
        self.assertEqual([r["phase"] for r in attempts], ["warmup", "measure", "measure", "measure"])
        self.assertEqual(records[-1]["record_type"], "run_summary")
        self.assertTrue(records[-1]["digest_stable"])
        self.assertEqual(result.counts, {"ok": 3, "failed": 0})
        self.assertAlmostEqual(attempts[1]["metrics"]["decode_tps"], 100.0)
        # Prompt and response text are not stored (NFR-04).
        text = result.path.read_text(encoding="utf-8")
        self.assertNotIn("秘密のプロンプト本文", text)
        self.assertNotIn("こんにちは", text)

        summary = summarize(records)
        self.assertEqual(len(summary["groups"]), 1)
        group = summary["groups"][0]
        self.assertEqual(group["attempts"], 3)  # warmup excluded
        self.assertEqual(group["metrics"]["decode_tps"]["median"], 100.0)

    def test_failures_counted_but_excluded_from_speed(self):
        self.mock.scenarios = [normal_stream(), normal_stream(),
                               ndjson({"response": "a", "done": False}), normal_stream()]
        result = self.run_exp()
        self.assertEqual(result.counts, {"ok": 2, "failed": 1})
        records, _ = read_records(result.path)
        group = summarize(records)["groups"][0]
        self.assertEqual(group["status_counts"], {"ok": 2, "error": 1})
        self.assertAlmostEqual(group["success_rate"], 2 / 3)
        self.assertEqual(group["metrics"]["e2e_ms"]["n"], 2)

    def test_warmup_failure_aborts(self):
        self.mock.scenarios = [ndjson({"error": "boom"})]
        result = self.run_exp()
        self.assertEqual(result.aborted_reason, "warmup failed: engine_error")
        records, _ = read_records(result.path)
        self.assertEqual(sum(r["record_type"] == "attempt" for r in records), 1)

    def test_digest_change_is_flagged(self):
        self.mock.scenarios = [normal_stream()]

        def change_digest(mock):
            mock.models[0]["digest"] = "sha256:" + "b" * 64
        self.mock.after_generate = change_digest
        result = self.run_exp(experiment(warmup=0, repeats=1))
        self.assertFalse(result.digest_stable)
        records, _ = read_records(result.path)
        self.assertTrue(any("digest" in w for w in summarize(records)["warnings"]))

    def test_mismatched_conditions_not_aggregated(self):
        self.mock.scenarios = [normal_stream()]
        a = self.run_exp(experiment(warmup=0, repeats=2))
        b = self.run_exp(experiment(warmup=0, repeats=2, options={"temperature": 0.7, "num_predict": 16}))
        records = read_records(a.path)[0] + read_records(b.path)[0]
        summary = summarize(records)
        self.assertEqual(len(summary["groups"]), 2)
        self.assertTrue(any("config_hash" in w for w in summary["warnings"]))

    def test_same_conditions_across_runs_aggregate(self):
        self.mock.scenarios = [normal_stream()]
        a = self.run_exp(experiment(warmup=0, repeats=2))
        b = self.run_exp(experiment(warmup=0, repeats=2))
        summary = summarize(read_records(a.path)[0] + read_records(b.path)[0])
        self.assertEqual(len(summary["groups"]), 1)
        self.assertEqual(summary["groups"][0]["attempts"], 4)
        self.assertEqual(len(summary["groups"][0]["runs"]), 2)

    def test_cli_run_summarize_validate(self):
        self.mock.scenarios = [normal_stream()]
        cfg = self.out / "exp.json"
        cfg.write_text(json.dumps({
            "schema_version": "experiment-v1", "experiment_id": "cli", "model": "mock",
            "engine": {"name": "ollama", "base_url": self.mock.base_url},
            "workload": {"id": "w", "version": "1", "prompt": "hi"},
            "options": {"num_predict": 8}, "warmup": 0, "repeats": 2, "timeout_s": 5,
        }), encoding="utf-8")
        results = self.out / "results"
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(cli.main(["run", "--config", str(cfg), "--out", str(results)]), 0)
        for fmt in ("text", "csv", "json"):
            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["summarize", str(results), "--format", fmt]), 0)
            self.assertIn("decode_tps", buf.getvalue())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["validate", str(results)]), 0)

    def test_cli_config_error_exit_code(self):
        bad = self.out / "bad.json"
        bad.write_text("{}", encoding="utf-8")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["run", "--config", str(bad)]), 2)


class StorageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _attempt(self, **overrides):
        rec = {"schema_version": "run-v1", "record_type": "attempt", "run_id": "r1", "experiment_id": "e",
               "attempt_index": 0, "phase": "measure", "started_at_utc": "2026-01-01T00:00:00Z",
               "status": "ok", "metric_definition_version": "ollama-stream-v1", "comparison": {},
               "metrics": {"e2e_ms": 1.0}, "missing_reasons": {}}
        rec.update(overrides)
        return rec

    def test_exclusive_create(self):
        path = self.dir / "run.jsonl"
        with RunWriter(path) as w:
            w.write(self._attempt())
        with self.assertRaises(FileExistsError):
            RunWriter(path)

    def test_detects_problems(self):
        path = self.dir / "bad.jsonl"
        lines = [
            json.dumps(self._attempt()),
            json.dumps(self._attempt()),  # duplicate
            json.dumps(self._attempt(schema_version="run-v9", attempt_index=1)),
            json.dumps(self._attempt(attempt_index=2, metrics={"e2e_ms": -1})),
            json.dumps(self._attempt(attempt_index=3, metrics={"e2e_ms": None})),
            '{"truncated": ',
        ]
        path.write_text("\n".join(lines), encoding="utf-8")  # no trailing newline
        records, problems = read_records(path)
        self.assertEqual(len(records), 1)
        joined = "\n".join(problems)
        for needle in ("duplicate", "unknown schema_version", "non-negative", "without e2e_ms",
                       "invalid JSON", "newline"):
            self.assertIn(needle, joined)


if __name__ == "__main__":
    unittest.main()
