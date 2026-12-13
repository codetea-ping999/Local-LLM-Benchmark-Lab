"""Minimal in-process mock of the Ollama HTTP API for tests (loopback only)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIGEST = "sha256:" + "a" * 64


def done_chunk(**overrides) -> dict:
    chunk = {
        "model": "mock:latest", "response": "", "done": True, "done_reason": "stop",
        "total_duration": 500_000_000, "load_duration": 10_000_000,
        "prompt_eval_count": 20, "prompt_eval_duration": 100_000_000,
        "eval_count": 30, "eval_duration": 300_000_000,
    }
    chunk.update(overrides)
    return chunk


class MockOllama:
    """``scenario`` is a list of raw byte pieces (or ``("sleep", s)``) sent for /api/generate."""

    def __init__(self):
        self.version = "0.13.0"
        self.models = [{
            "name": "mock:latest", "model": "mock:latest", "size": 4_000_000_000, "digest": DIGEST,
            "details": {"format": "gguf", "family": "qwen3", "parameter_size": "8B",
                        "quantization_level": "Q4_K_M"},
        }]
        self.generate_status = 200
        self.generate_headers: dict = {}
        self.scenarios: list[list] = []  # consumed one per request; last one repeats
        self.requests: list[dict] = []
        self.after_generate = None  # optional hook(mock)
        mock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _json(self, status, data):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/version":
                    self._json(200, {"version": mock.version})
                elif self.path == "/api/tags":
                    self._json(200, {"models": mock.models})
                elif self.path == "/api/ps":
                    self._json(200, {"models": [{"name": "mock:latest", "digest": DIGEST, "size": 5,
                                                 "size_vram": 5, "context_length": 4096}]})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                mock.requests.append(json.loads(self.rfile.read(length)))
                if self.path != "/api/generate":
                    self._json(404, {"error": "not found"})
                    return
                if mock.generate_status != 200:
                    self.send_response(mock.generate_status)
                    for k, v in mock.generate_headers.items():
                        self.send_header(k, v)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                scenario = mock.scenarios.pop(0) if len(mock.scenarios) > 1 else mock.scenarios[0]
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Connection", "close")
                self.end_headers()
                for piece in scenario:
                    if isinstance(piece, tuple) and piece[0] == "sleep":
                        time.sleep(piece[1])
                        continue
                    try:
                        self.wfile.write(piece)
                        self.wfile.flush()
                    except OSError:
                        return
                self.close_connection = True
                if mock.after_generate:
                    mock.after_generate(mock)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def ndjson(*chunks: dict) -> list[bytes]:
    return [(json.dumps(c, ensure_ascii=False) + "\n").encode("utf-8") for c in chunks]


def normal_stream(text: str = "こんにちは") -> list[bytes]:
    return ndjson({"response": text[:2], "done": False}, {"response": text[2:], "done": False}, done_chunk())
