"""Contract tests: run-v1 JSONL files -> read_records problems (protocol gate 3)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from llmbench.storage import read_records

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "contract" / "storage"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))

# Map the fixture's error kind to wording that ``read_records`` reports.
PROBLEM_TEXT = {
    "duplicate_run_id": "duplicate record",
    "incomplete_line": "invalid JSON",
    "unknown_schema_version": "unknown schema_version",
    "non_finite_metric": "finite and non-negative",
    "negative_metric": "finite and non-negative",
    "encoding": "invalid JSON",
}


class StorageContractTest(unittest.TestCase):
    def test_cases(self):
        self.assertGreaterEqual(len(EXPECTED), 7)
        for name, exp in sorted(EXPECTED.items()):
            with self.subTest(file=name):
                records, problems = read_records(FIXTURES / name)
                if exp["valid"]:
                    self.assertEqual(problems, [])
                    self.assertEqual(len(records), exp["records"])
                    continue
                needle = PROBLEM_TEXT[exp["error"]]
                matching = [p for p in problems if p.startswith(f"line {exp['line']}:") and needle in p]
                self.assertTrue(matching, f"expected 'line {exp['line']}: ...{needle}...' in {problems}")
                if "complete_records" in exp:
                    self.assertEqual(len(records), exp["complete_records"])
                if exp["error"] == "incomplete_line":
                    self.assertTrue(any("does not end with a newline" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
