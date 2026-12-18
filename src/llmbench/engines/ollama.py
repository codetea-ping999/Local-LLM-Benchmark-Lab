"""Ollama adapter (https://docs.ollama.com/api).

Safety rules from docs/architecture.md:
* loopback hosts only, plain HTTP, no environment proxy, redirects are errors;
* one overall deadline per request (not only a per-read socket timeout);
* error messages exposed to results are short codes, never response bodies.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import time
from urllib.parse import urlsplit

from ..metrics import StreamObservation
from .base import STATUS_TIMEOUT, STATUS_UNSUPPORTED, EngineError, ModelInfo

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
_MAX_LINE_BYTES = 8 * 1024 * 1024
_MAX_JSON_BYTES = 32 * 1024 * 1024


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def parse_base_url(base_url: str) -> tuple[str, int]:
    parts = urlsplit(base_url)
    if parts.scheme != "http":
        raise EngineError("invalid_base_url", "only http:// loopback URLs are allowed")
    if not parts.hostname or not _is_loopback(parts.hostname):
        raise EngineError("non_loopback_host", "engine host must be a loopback address")
    if parts.path not in ("", "/") or parts.query or parts.fragment or parts.username:
        raise EngineError("invalid_base_url", "base URL must not contain path, query or credentials")
    return parts.hostname, parts.port or 11434


class OllamaAdapter:
    name = "ollama"

    def __init__(self, base_url: str = DEFAULT_BASE_URL, request_timeout_s: float = 10.0):
        self.base_url = base_url
        self.host, self.port = parse_base_url(base_url)
        self.request_timeout_s = request_timeout_s

    # -- low level -----------------------------------------------------------------
    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        # http.client never consults proxy environment variables and never follows redirects.
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def _request_json(self, method: str, path: str, body: dict | None = None) -> dict:
        conn = self._connect(self.request_timeout_s)
        try:
            payload = None if body is None else json.dumps(body).encode()
            headers = {"Content-Type": "application/json"} if payload else {}
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            data = resp.read(_MAX_JSON_BYTES + 1)
            if 300 <= resp.status < 400:
                raise EngineError("redirect_refused", f"{path} returned HTTP {resp.status}")
            if resp.status == 404:
                raise EngineError("not_found", f"{path} returned HTTP 404")
            if resp.status != 200:
                raise EngineError("http_error", f"{path} returned HTTP {resp.status}")
            if len(data) > _MAX_JSON_BYTES:
                raise EngineError("response_too_large", f"{path} response exceeded limit")
            try:
                return json.loads(data)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise EngineError("invalid_json", f"{path} returned invalid JSON") from exc
        except TimeoutError as exc:
            raise EngineError("timeout", f"{path} timed out", STATUS_TIMEOUT) from exc
        except OSError as exc:
            raise EngineError("connection_failed", f"cannot reach engine: {type(exc).__name__}") from exc
        finally:
            conn.close()

    # -- discovery -----------------------------------------------------------------
    def version(self) -> str:
        version = self._request_json("GET", "/api/version").get("version")
        if not isinstance(version, str):
            raise EngineError("invalid_response", "/api/version has no version")
        return version

    def list_models(self) -> list[ModelInfo]:
        data = self._request_json("GET", "/api/tags")
        models = data.get("models")
        if not isinstance(models, list):
            raise EngineError("invalid_response", "/api/tags has no models list")
        return [self._model_info(m) for m in models if isinstance(m, dict)]

    def resolve_model(self, ref: str) -> ModelInfo:
        """Find an installed model. Never pulls (FR-02)."""
        candidates = {ref, ref if ":" in ref else f"{ref}:latest"}
        for info in self.list_models():
            if info.ref in candidates:
                return info
        raise EngineError("model_not_installed", f"model {ref!r} is not installed (no automatic pull)")

    def running_models(self) -> list[dict] | None:
        """Residency snapshot from /api/ps; ``None`` when unavailable."""
        try:
            data = self._request_json("GET", "/api/ps")
        except EngineError:
            return None
        out = []
        for m in data.get("models") or []:
            if isinstance(m, dict):
                out.append({k: m.get(k) for k in ("name", "digest", "size", "size_vram", "context_length")})
        return out

    @staticmethod
    def _model_info(m: dict) -> ModelInfo:
        details = m.get("details") if isinstance(m.get("details"), dict) else {}
        size = m.get("size")
        return ModelInfo(
            ref=str(m.get("name") or m.get("model") or ""),
            digest=m.get("digest") if isinstance(m.get("digest"), str) else None,
            digest_kind="ollama-manifest-sha256",
            format=details.get("format"),
            quantization=details.get("quantization_level"),
            family=details.get("family"),
            parameter_size=details.get("parameter_size"),
            size_bytes=size if isinstance(size, int) and not isinstance(size, bool) else None,
        )

    # -- measurement ---------------------------------------------------------------
    def measure(self, request: dict, timeout_s: float, clock=time.perf_counter) -> StreamObservation:
        """Stream one /api/generate request and timestamp the chunks.

        Raises :class:`EngineError` on HTTP errors, NDJSON error objects, malformed or
        incomplete streams, and when the overall deadline ``timeout_s`` is exceeded.
        """
        body = dict(request, stream=True)
        deadline = clock() + timeout_s
        conn = self._connect(timeout_s)
        try:
            payload = json.dumps(body).encode()
            obs = StreamObservation(sent_at=clock())
            conn.request("POST", "/api/generate", body=payload,
                         headers={"Content-Type": "application/json"})
            self._set_remaining(conn, deadline, clock)
            resp = conn.getresponse()
            if 300 <= resp.status < 400:
                raise EngineError("redirect_refused", f"/api/generate returned HTTP {resp.status}")
            if resp.status == 404:
                raise EngineError("model_not_installed", "/api/generate returned HTTP 404")
            if resp.status == 400 and body.get("think") is not None:
                raise EngineError("unsupported_option", "engine rejected request (think?)", STATUS_UNSUPPORTED)
            if resp.status != 200:
                raise EngineError("http_error", f"/api/generate returned HTTP {resp.status}")

            while True:
                self._set_remaining(conn, deadline, clock)
                line = resp.readline(_MAX_LINE_BYTES + 1)
                now = clock()
                if now > deadline:
                    raise EngineError("deadline_exceeded", "overall request deadline exceeded", STATUS_TIMEOUT)
                if not line:
                    raise EngineError("incomplete_stream", "stream ended before done")
                if len(line) > _MAX_LINE_BYTES:
                    raise EngineError("response_too_large", "stream line exceeded limit")
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    if not line.endswith(b"\n"):
                        # EOF in the middle of a line: the connection dropped mid-chunk.
                        raise EngineError("incomplete_stream", "stream ended mid-line") from exc
                    raise EngineError("invalid_stream", "stream contained invalid NDJSON") from exc
                if not isinstance(chunk, dict):
                    raise EngineError("invalid_stream", "stream chunk is not an object")
                if "error" in chunk:
                    raise EngineError("engine_error", "engine reported an error in the stream")
                thinking = chunk.get("thinking")
                response = chunk.get("response")
                if isinstance(thinking, str) and thinking:
                    obs.thinking_chars += len(thinking)
                    if obs.first_chunk_at is None:
                        obs.first_chunk_at = now
                if isinstance(response, str) and response:
                    obs.output_chars += len(response)
                    if obs.first_chunk_at is None:
                        obs.first_chunk_at = now
                    if obs.first_visible_at is None:
                        obs.first_visible_at = now
                if chunk.get("done") is True:
                    obs.done_at = now
                    obs.final = chunk
                    return obs
        except TimeoutError as exc:
            raise EngineError("deadline_exceeded", "overall request deadline exceeded", STATUS_TIMEOUT) from exc
        except http.client.HTTPException as exc:
            raise EngineError("invalid_stream", f"HTTP protocol error: {type(exc).__name__}") from exc
        except OSError as exc:
            raise EngineError("connection_failed", f"cannot reach engine: {type(exc).__name__}") from exc
        finally:
            conn.close()

    @staticmethod
    def _set_remaining(conn: http.client.HTTPConnection, deadline: float, clock) -> None:
        remaining = deadline - clock()
        if remaining <= 0:
            raise EngineError("deadline_exceeded", "overall request deadline exceeded", STATUS_TIMEOUT)
        if conn.sock is not None:
            conn.sock.settimeout(remaining)
