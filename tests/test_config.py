import copy
import json
import tempfile
import unittest
from pathlib import Path

from llmbench.config import ConfigError, load_experiment, parse_experiment

BASE = {
    "schema_version": "experiment-v1",
    "experiment_id": "t1",
    "model": "mock",
    "workload": {"id": "w", "version": "1", "prompt": "hi"},
    "options": {"temperature": 0, "seed": 42, "num_predict": 16},
}


class ConfigTest(unittest.TestCase):
    def test_defaults_and_request(self):
        exp = parse_experiment(copy.deepcopy(BASE))
        self.assertEqual(exp.warmup, 1)
        self.assertEqual(exp.repeats, 5)
        self.assertEqual(exp.cache_policy, "unknown")
        req = exp.generate_request()
        self.assertNotIn("think", req)
        self.assertEqual(req["options"]["seed"], 42)
        self.assertTrue(exp.workload.hash.startswith("sha256:"))

    def test_rejections(self):
        cases = [
            ("schema_version", "experiment-v2"),
            ("experiment_id", "bad id/with slash"),
            ("options", {"temperature": "0"}),
            ("options", {"mirostat": 1}),
            ("options", {"num_predict": 0}),
            ("cache_policy", "cold"),
            ("machine_alias", "my host.local"),
            ("repeats", 0),
            ("unexpected", 1),
        ]
        for key, value in cases:
            data = copy.deepcopy(BASE)
            data[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ConfigError):
                parse_experiment(data)

    def test_prompt_file_relative_to_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "p.txt").write_text("日本語プロンプト", encoding="utf-8")
            data = copy.deepcopy(BASE)
            data["workload"] = {"id": "w", "version": "1", "prompt_file": "p.txt"}
            cfg = Path(tmp, "exp.json")
            cfg.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_experiment(cfg).workload.prompt, "日本語プロンプト")

    def test_workload_hash_changes_with_prompt(self):
        a = parse_experiment(copy.deepcopy(BASE)).workload.hash
        data = copy.deepcopy(BASE)
        data["workload"]["prompt"] = "hi!"
        self.assertNotEqual(a, parse_experiment(data).workload.hash)

    def test_shipped_smoke_config_is_valid(self):
        root = Path(__file__).resolve().parents[1]
        exp = load_experiment(root / "configs" / "smoke.json")
        self.assertEqual(exp.options["num_ctx"], 4096)


if __name__ == "__main__":
    unittest.main()
