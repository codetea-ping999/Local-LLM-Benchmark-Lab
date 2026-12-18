import json
import socket
import time
import unittest

from llmbench.engines.base import EngineError
from llmbench.engines.ollama import OllamaAdapter, parse_base_url

from .mock_ollama import DIGEST, MockOllama, done_chunk, ndjson, normal_stream


class BaseUrlTest(unittest.TestCase):
    def test_loopback_only(self):
        self.assertEqual(parse_base_url("http://127.0.0.1:11434"), ("127.0.0.1", 11434))
        self.assertEqual(parse_base_url("http://[::1]:8080"), ("::1", 8080))
        self.assertEqual(parse_base_url("http://localhost"), ("localhost", 11434))
        for bad in ("http://192.168.1.10:11434", "https://127.0.0.1:11434", "http://example.com",
                    "http://127.0.0.1:11434/api", "http://user@127.0.0.1"):
            with self.subTest(url=bad), self.assertRaises(EngineError):
                parse_base_url(bad)


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.mock = MockOllama().__enter__()
        self.addCleanup(self.mock.__exit__)
        self.adapter = OllamaAdapter(self.mock.base_url)

    def measure(self, scenario, timeout=5.0, request=None):
        self.mock.scenarios = [scenario]
        return self.adapter.measure(request or {"model": "mock:latest", "prompt": "hi"}, timeout)

    def assertFails(self, code, scenario, timeout=5.0):
        with self.assertRaises(EngineError) as ctx:
            self.measure(scenario, timeout)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def test_discovery(self):
        self.assertEqual(self.adapter.version(), "0.13.0")
        info = self.adapter.resolve_model("mock")  # implicit :latest
        self.assertEqual(info.digest, DIGEST)
        self.assertEqual(info.quantization, "Q4_K_M")
        with self.assertRaises(EngineError) as ctx:
            self.adapter.resolve_model("missing:7b")
        self.assertEqual(ctx.exception.code, "model_not_installed")

    def test_normal_stream(self):
        obs = self.measure(normal_stream())
        self.assertIsNotNone(obs.first_visible_at)
        self.assertEqual(obs.first_chunk_at, obs.first_visible_at)
        self.assertEqual(obs.output_chars, len("こんにちは"))
        self.assertEqual(obs.final["eval_count"], 30)
        self.assertTrue(self.mock.requests[-1]["stream"])

    def test_split_lines_and_utf8_boundaries(self):
        data = b"".join(normal_stream("日本語のテキスト"))
        pieces = [data[i:i + 3] for i in range(0, len(data), 3)]  # splits multibyte chars too
        obs = self.measure(pieces)
        self.assertEqual(obs.output_chars, len("日本語のテキスト"))
        self.assertIsNotNone(obs.done_at)

    def test_thinking_separated_from_visible(self):
        scenario = (ndjson({"thinking": "考え中", "response": "", "done": False})
                    + [("sleep", 0.05)]
                    + ndjson({"thinking": "", "response": "答え", "done": False}, done_chunk()))
        obs = self.measure(scenario)
        self.assertLess(obs.first_chunk_at, obs.first_visible_at)
        self.assertEqual(obs.thinking_chars, 3)

    def test_empty_response_then_done(self):
        obs = self.measure(ndjson({"response": "", "done": False}, done_chunk()))
        self.assertIsNone(obs.first_chunk_at)
        self.assertIsNone(obs.first_visible_at)
        self.assertIsNotNone(obs.done_at)

    def test_missing_done(self):
        self.assertFails("incomplete_stream", ndjson({"response": "a", "done": False}))

    def test_error_in_stream(self):
        err = self.assertFails("engine_error", ndjson({"response": "a", "done": False},
                                                       {"error": "secret path /home/x"}))
        self.assertNotIn("/home/x", str(err))  # error body is not propagated

    def test_invalid_ndjson(self):
        self.assertFails("invalid_stream", [b"{not json}\n"])

    def test_truncated_final_line_is_incomplete(self):
        done = b"".join(ndjson(done_chunk()))
        self.assertFails("incomplete_stream", ndjson({"response": "a", "done": False}) + [done[:20]])

    def test_complete_final_line_without_newline_succeeds(self):
        done = b"".join(ndjson(done_chunk())).rstrip(b"\n")
        obs = self.measure(ndjson({"response": "a", "done": False}) + [done])
        self.assertIsNotNone(obs.done_at)

    def test_deadline_is_overall_not_per_read(self):
        # Each read is fast, but the total exceeds the deadline.
        scenario = []
        for _ in range(10):
            scenario += ndjson({"response": "x", "done": False}) + [("sleep", 0.1)]
        scenario += ndjson(done_chunk())
        err = self.assertFails("deadline_exceeded", scenario, timeout=0.5)
        self.assertEqual(err.status, "timeout")

    def test_http_errors_and_redirects(self):
        self.mock.generate_status = 500
        self.assertFails("http_error", [])
        self.mock.generate_status = 302
        self.mock.generate_headers = {"Location": "http://example.com/"}
        self.assertFails("redirect_refused", [])
        self.mock.generate_status = 404
        self.assertFails("model_not_installed", [])

    def test_connection_refused(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()  # nothing listens on this port now
        with self.assertRaises(EngineError) as ctx:
            OllamaAdapter(f"http://127.0.0.1:{port}").version()
        self.assertEqual(ctx.exception.code, "connection_failed")

    def test_running_models(self):
        ps = self.adapter.running_models()
        self.assertEqual(ps[0]["size_vram"], 5)
        self.assertEqual(json.loads(json.dumps(ps)), ps)


class DefaultClockTest(unittest.TestCase):
    def test_default_clock_has_sub_millisecond_resolution(self):
        # On Windows with Python <= 3.12, time.monotonic() is GetTickCount64 (15.625 ms steps),
        # which quantises ttft_ms / e2e_ms. The adapter must default to a high-resolution clock.
        default_clock = OllamaAdapter.measure.__defaults__[-1]
        self.assertLess(time.get_clock_info(default_clock.__name__).resolution, 1e-3)


if __name__ == "__main__":
    unittest.main()
