"""Contract tests: Ollama stream fixtures -> StreamObservation -> metrics.

Fixtures live in tests/fixtures/contract/ollama (see README there). Each case is
replayed twice:

* through a fake connection with a fake clock, so client timings (TTFT,
  first visible, E2E) are checked exactly against the fixture's ``t_ms``;
* through the loopback mock HTTP server, so the real ``http.client`` path sees
  the same byte splits.
"""

from __future__ import annotations

import base64
import json
import unittest
from pathlib import Path

from llmbench.engines.base import EngineError
from llmbench.engines.ollama import OllamaAdapter
from llmbench.metrics import compute_metrics

from .mock_ollama import MockOllama

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "contract" / "ollama"
CASES = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(FIXTURES.glob("*.json"))]


def _chunks(case):
    return [(c["t_ms"], base64.b64decode(c["data_b64"])) for c in case["chunks"]]


class _FakeClock:
    def __init__(self):
        self.now_ms = 0.0

    def __call__(self) -> float:
        return self.now_ms / 1000.0


class _FakeResponse:
    """Serves the fixture bytes through ``readline`` and advances the clock to the
    receive time of the last transport chunk a line needed."""

    status = 200

    def __init__(self, chunks, clock):
        self._chunks = list(chunks)
        self._buf = b""
        self._clock = clock

    def readline(self, limit=-1):
        while b"\n" not in self._buf and self._chunks:
            t_ms, data = self._chunks.pop(0)
            self._buf += data
            self._clock.now_ms = t_ms
        if b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            return line + b"\n"
        line, self._buf = self._buf, b""
        return line


class _FakeConnection:
    sock = None

    def __init__(self, response):
        self._response = response

    def request(self, *args, **kwargs):
        pass

    def getresponse(self):
        return self._response

    def close(self):
        pass


class _ReplayAdapter(OllamaAdapter):
    def __init__(self, case, clock):
        super().__init__("http://127.0.0.1:11434")
        self._response = _FakeResponse(_chunks(case), clock)

    def _connect(self, timeout):
        return _FakeConnection(self._response)


def _expected_chars(text: str) -> int:
    return len(text)


class OllamaContractTimingTest(unittest.TestCase):
    def test_fixtures_present(self):
        self.assertGreaterEqual(len(CASES), 16)

    def test_cases(self):
        for case in CASES:
            with self.subTest(case=case["id"]):
                self._check(case)

    def _check(self, case):
        exp = case["expected"]
        clock = _FakeClock()
        adapter = _ReplayAdapter(case, clock)
        request = {"model": "fixture-model:1b", "prompt": "p"}
        if exp["status"] == "error":
            with self.assertRaises(EngineError) as ctx:
                adapter.measure(request, timeout_s=60, clock=clock)
            self.assertEqual(ctx.exception.code, exp["error_code"])
            return

        obs = adapter.measure(request, timeout_s=60, clock=clock)
        metrics, _raw, missing = compute_metrics(obs)
        self.assertEqual(obs.final.get("done_reason"), exp["stop_reason"])
        self.assertEqual(obs.output_chars, _expected_chars(exp["response_text"]))
        self.assertEqual(obs.thinking_chars, _expected_chars(exp["thinking_text"]))
        for name, want in exp["metrics"].items():
            got = metrics[name]
            if want is None:
                self.assertIsNone(got, name)
                self.assertIn(name, missing, f"{name} is null without a missing reason")
            else:
                self.assertIsNotNone(got, name)
                self.assertAlmostEqual(got, want, places=6, msg=name)
                self.assertNotIn(name, missing)


class OllamaContractHttpTest(unittest.TestCase):
    """Same fixtures over real loopback HTTP: status, error code and char counts."""

    def test_cases(self):
        for case in CASES:
            with self.subTest(case=case["id"]), MockOllama() as mock:
                mock.scenarios = [[data for _, data in _chunks(case)]]
                adapter = OllamaAdapter(mock.base_url)
                exp = case["expected"]
                request = {"model": "mock:latest", "prompt": "p"}
                if exp["status"] == "error":
                    with self.assertRaises(EngineError) as ctx:
                        adapter.measure(request, timeout_s=10)
                    self.assertEqual(ctx.exception.code, exp["error_code"])
                else:
                    obs = adapter.measure(request, timeout_s=10)
                    self.assertEqual(obs.output_chars, len(exp["response_text"]))
                    self.assertEqual(obs.thinking_chars, len(exp["thinking_text"]))
                    self.assertEqual(obs.first_chunk_at is None, exp["metrics"]["ttft_ms"] is None)
                    self.assertEqual(
                        obs.first_visible_at is None, exp["metrics"]["first_visible_ms"] is None
                    )


if __name__ == "__main__":
    unittest.main()
