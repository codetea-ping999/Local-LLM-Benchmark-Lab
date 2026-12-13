"""Experiment configuration (experiment-v1) loading and validation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import EXPERIMENT_SCHEMA_VERSION

CACHE_POLICIES = ("unknown", "warm-resident")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_OPTION_TYPES = {
    "temperature": (int, float),
    "top_p": (int, float),
    "top_k": (int,),
    "seed": (int,),
    "num_ctx": (int,),
    "num_predict": (int,),
}


class ConfigError(ValueError):
    pass


@dataclass
class Workload:
    id: str
    version: str
    prompt: str
    system: str | None = None

    @property
    def hash(self) -> str:
        canonical = json.dumps({"prompt": self.prompt, "system": self.system},
                               ensure_ascii=False, sort_keys=True)
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class Experiment:
    experiment_id: str
    model: str
    workload: Workload
    options: dict
    base_url: str = "http://127.0.0.1:11434"
    engine: str = "ollama"
    think: bool | None = None
    raw: bool = False
    keep_alive: str | None = None
    cache_policy: str = "unknown"
    warmup: int = 1
    repeats: int = 5
    timeout_s: float = 300.0
    machine_alias: str | None = None
    notes: dict = field(default_factory=dict)

    def effective_config(self) -> dict:
        """Everything that changes measured behaviour; part of the comparison key."""
        return {
            "options": dict(sorted(self.options.items())),
            "think": self.think,
            "raw": self.raw,
            "keep_alive": self.keep_alive,
            "cache_policy": self.cache_policy,
            "timeout_s": self.timeout_s,
        }

    def generate_request(self) -> dict:
        req: dict = {"model": self.model, "prompt": self.workload.prompt, "options": dict(self.options)}
        if self.workload.system is not None:
            req["system"] = self.workload.system
        if self.think is not None:
            req["think"] = self.think
        if self.raw:
            req["raw"] = True
        if self.keep_alive is not None:
            req["keep_alive"] = self.keep_alive
        return req


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def _int_in(data: dict, key: str, default: int, lo: int, hi: int) -> int:
    value = data.get(key, default)
    _require(isinstance(value, int) and not isinstance(value, bool) and lo <= value <= hi,
             f"{key} must be an integer in [{lo}, {hi}]")
    return value


def parse_experiment(data: dict, base_dir: Path | None = None) -> Experiment:
    _require(isinstance(data, dict), "experiment must be a JSON object")
    version = data.get("schema_version")
    _require(version == EXPERIMENT_SCHEMA_VERSION,
             f"unsupported schema_version {version!r} (expected {EXPERIMENT_SCHEMA_VERSION!r})")
    known = {"schema_version", "experiment_id", "engine", "model", "workload", "options", "think",
             "raw", "keep_alive", "cache_policy", "warmup", "repeats", "timeout_s",
             "machine_alias", "notes"}
    unknown = sorted(set(data) - known)
    _require(not unknown, f"unknown keys: {', '.join(unknown)}")

    exp_id = data.get("experiment_id")
    _require(isinstance(exp_id, str) and bool(_ID_RE.match(exp_id)),
             "experiment_id must match [A-Za-z0-9._-], max 64 chars")

    engine = data.get("engine", {})
    _require(isinstance(engine, dict), "engine must be an object")
    _require(engine.get("name", "ollama") == "ollama", "only engine.name='ollama' is supported in Phase 0")
    base_url = engine.get("base_url", "http://127.0.0.1:11434")
    _require(isinstance(base_url, str), "engine.base_url must be a string")

    model = data.get("model")
    _require(isinstance(model, str) and model.strip() != "", "model must be a non-empty string")

    wl = data.get("workload")
    _require(isinstance(wl, dict), "workload must be an object")
    _require(isinstance(wl.get("id"), str) and bool(_ID_RE.match(wl["id"])), "workload.id is invalid")
    _require(isinstance(wl.get("version"), str) and wl["version"] != "", "workload.version is required")
    _require(("prompt" in wl) != ("prompt_file" in wl), "workload needs exactly one of prompt / prompt_file")
    if "prompt_file" in wl:
        _require(isinstance(wl["prompt_file"], str), "workload.prompt_file must be a string")
        path = Path(wl["prompt_file"])
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        try:
            prompt = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"cannot read workload.prompt_file: {type(exc).__name__}") from exc
    else:
        prompt = wl["prompt"]
    _require(isinstance(prompt, str) and prompt != "", "workload prompt must be a non-empty string")
    system = wl.get("system")
    _require(system is None or isinstance(system, str), "workload.system must be a string")

    options = data.get("options", {})
    _require(isinstance(options, dict), "options must be an object")
    for key, value in options.items():
        _require(key in _OPTION_TYPES, f"unsupported option {key!r}")
        _require(isinstance(value, _OPTION_TYPES[key]) and not isinstance(value, bool),
                 f"option {key} has wrong type")
    _require(options.get("num_predict", 1) > 0, "options.num_predict must be positive (output limit)")

    think = data.get("think")
    _require(think is None or isinstance(think, bool), "think must be true, false or null")
    raw = data.get("raw", False)
    _require(isinstance(raw, bool), "raw must be a boolean")
    keep_alive = data.get("keep_alive")
    _require(keep_alive is None or isinstance(keep_alive, str), "keep_alive must be a string such as '5m'")
    cache_policy = data.get("cache_policy", "unknown")
    _require(cache_policy in CACHE_POLICIES, f"cache_policy must be one of {CACHE_POLICIES}")
    timeout_s = data.get("timeout_s", 300)
    _require(isinstance(timeout_s, (int, float)) and not isinstance(timeout_s, bool) and 0 < timeout_s <= 3600,
             "timeout_s must be in (0, 3600]")
    alias = data.get("machine_alias")
    _require(alias is None or (isinstance(alias, str) and bool(_ID_RE.match(alias))),
             "machine_alias must match [A-Za-z0-9._-] (do not use host names)")
    notes = data.get("notes", {})
    _require(isinstance(notes, dict), "notes must be an object")

    return Experiment(
        experiment_id=exp_id,
        model=model,
        workload=Workload(id=wl["id"], version=wl["version"], prompt=prompt, system=system),
        options=options,
        base_url=base_url,
        think=think,
        raw=raw,
        keep_alive=keep_alive,
        cache_policy=cache_policy,
        warmup=_int_in(data, "warmup", 1, 0, 100),
        repeats=_int_in(data, "repeats", 5, 1, 1000),
        timeout_s=float(timeout_s),
        machine_alias=alias,
        notes=notes,
    )


def load_experiment(path: str | Path) -> Experiment:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config: {type(exc).__name__}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config is not valid JSON (line {exc.lineno})") from exc
    return parse_experiment(data, base_dir=path.parent)
