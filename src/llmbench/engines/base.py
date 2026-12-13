"""Engine adapter contract and shared errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

# Attempt statuses (NFR-03): only "ok" attempts contribute to speed statistics,
# every attempt counts toward the success-rate denominator.
STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_TIMEOUT = "timeout"
STATUS_CANCELLED = "cancelled"
STATUS_UNSUPPORTED = "unsupported"
STATUSES = (STATUS_OK, STATUS_ERROR, STATUS_TIMEOUT, STATUS_CANCELLED, STATUS_UNSUPPORTED)


class EngineError(Exception):
    """An engine call failed. ``code`` is a stable, non-sensitive identifier."""

    def __init__(self, code: str, message: str, status: str = STATUS_ERROR):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass
class ModelInfo:
    ref: str
    digest: str | None
    digest_kind: str  # e.g. "ollama-manifest-sha256"; never compared with GGUF file digests
    format: str | None
    quantization: str | None
    family: str | None
    parameter_size: str | None
    size_bytes: int | None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class EngineAdapter(Protocol):
    name: str

    def version(self) -> str: ...

    def list_models(self) -> list[ModelInfo]: ...

    def resolve_model(self, ref: str) -> ModelInfo: ...

    def measure(self, request: dict, timeout_s: float):  # -> StreamObservation
        ...
