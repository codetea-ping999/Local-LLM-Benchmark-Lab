import unittest

from llmbench.metrics import StreamObservation, compute_metrics, tokens_per_second
from llmbench.stats import describe, percentile_nearest_rank


class MetricsTest(unittest.TestCase):
    def test_full_stream(self):
        obs = StreamObservation(sent_at=1.0, first_chunk_at=1.1, first_visible_at=1.2, done_at=2.0,
                                final={"total_duration": 900_000_000, "load_duration": 0,
                                       "prompt_eval_count": 10, "prompt_eval_duration": 50_000_000,
                                       "eval_count": 40, "eval_duration": 800_000_000})
        m, raw, missing = compute_metrics(obs)
        self.assertAlmostEqual(m["ttft_ms"], 100.0)
        self.assertAlmostEqual(m["first_visible_ms"], 200.0)
        self.assertAlmostEqual(m["e2e_ms"], 1000.0)
        self.assertEqual(m["load_ms"], 0.0)  # observed zero stays zero
        self.assertAlmostEqual(m["prefill_tps"], 200.0)
        self.assertAlmostEqual(m["decode_tps"], 50.0)
        self.assertEqual(raw["eval_count"], 40)
        self.assertEqual(missing, {})

    def test_missing_and_zero_durations_are_null_with_reason(self):
        obs = StreamObservation(sent_at=0.0, first_chunk_at=0.1, done_at=0.5, thinking_chars=5,
                                final={"eval_count": 3, "eval_duration": 0})
        m, raw, missing = compute_metrics(obs)
        self.assertIsNone(m["decode_tps"])
        self.assertIn("zero", missing["decode_tps"])
        self.assertIsNone(m["prefill_tps"])
        self.assertIn("not reported", missing["prefill_tps"])
        self.assertIsNone(m["first_visible_ms"])
        self.assertIn("thinking", missing["first_visible_ms"])
        self.assertIsNone(raw["prompt_eval_count"])

    def test_invalid_counters_ignored(self):
        self.assertIsNone(tokens_per_second(None, 10))
        obs = StreamObservation(sent_at=0, done_at=1, final={"eval_count": -1, "eval_duration": True})
        _m, raw, _ = compute_metrics(obs)
        self.assertIsNone(raw["eval_count"])
        self.assertIsNone(raw["eval_duration"])


class StatsTest(unittest.TestCase):
    def test_nearest_rank(self):
        values = list(range(1, 21))
        self.assertEqual(percentile_nearest_rank(values, 95), 19)
        self.assertEqual(percentile_nearest_rank([5], 95), 5)
        self.assertIsNone(percentile_nearest_rank([], 95))

    def test_describe_counts_excluded(self):
        d = describe([1.0, None, 3.0, 2.0])
        self.assertEqual(d["n"], 3)
        self.assertEqual(d["excluded"], 1)
        self.assertEqual(d["median"], 2.0)
        self.assertTrue(d["p95_reference_only"])
        self.assertEqual(describe([None])["median"], None)


if __name__ == "__main__":
    unittest.main()
