"""Configuration resolution (spec 04 §3, D9).

Two layers with a clear split:
  - Secrets (API keys) + simple runtime flags -> env
  - Deploy/build/structured config -> YAML (wesh-eval.yaml)

Resolution order: explicit configure(...) args > env > wesh-eval.yaml > built-in
defaults. Secrets are ONLY read from env, never from YAML.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_YAML = "wesh-eval.yaml"
_PRICES_DEFAULT = str(Path(__file__).parent / "prices.yaml")


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class StorageConfig:
    backend: str = "sqlite"  # "sqlite" | "mongo"
    sqlite_path: str = "./wesh.db"
    content_offload: bool = False
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "wesh_eval"


@dataclass
class CaptureConfig:
    content: bool = True  # ON by default (D12)
    async_writes: bool = False  # opt-in: persist off the caller's hot path


@dataclass
class GroundingConfig:
    nli_enabled: bool = False  # never gates a run; requires [grounding] extra
    nli_model: str | None = None


@dataclass
class PricingConfig:
    table: str = _PRICES_DEFAULT


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 7000
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:5173"])


@dataclass
class AgentConfig:
    contracts: str | None = None
    baseline: str | None = None


@dataclass
class Config:
    storage: StorageConfig = field(default_factory=StorageConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    grounding: GroundingConfig = field(default_factory=GroundingConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    agents: dict[str, AgentConfig] = field(default_factory=dict)

    def agent(self, agent_id: str) -> AgentConfig:
        return self.agents.get(agent_id, AgentConfig())


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{p}: top-level YAML must be a mapping")
    return data


def _from_yaml(data: dict[str, Any]) -> Config:
    cfg = Config()
    if s := data.get("storage"):
        cfg.storage.backend = s.get("backend", cfg.storage.backend)
        if sq := s.get("sqlite"):
            cfg.storage.sqlite_path = sq.get("path", cfg.storage.sqlite_path)
            cfg.storage.content_offload = sq.get(
                "content_offload", cfg.storage.content_offload
            )
        if mo := s.get("mongo"):
            cfg.storage.mongo_uri = mo.get("uri", cfg.storage.mongo_uri)
            cfg.storage.mongo_db = mo.get("db", cfg.storage.mongo_db)
    if c := data.get("capture"):
        cfg.capture.content = c.get("content", cfg.capture.content)
        cfg.capture.async_writes = c.get("async_writes", cfg.capture.async_writes)
    if g := data.get("grounding"):
        cfg.grounding.nli_enabled = g.get("nli_enabled", cfg.grounding.nli_enabled)
        cfg.grounding.nli_model = g.get("nli_model", cfg.grounding.nli_model)
    if p := data.get("pricing"):
        cfg.pricing.table = p.get("table", cfg.pricing.table)
    if sv := data.get("server"):
        cfg.server.host = sv.get("host", cfg.server.host)
        cfg.server.port = sv.get("port", cfg.server.port)
        cfg.server.cors_origins = sv.get("cors_origins", cfg.server.cors_origins)
    if agents := data.get("agents"):
        for name, ac in agents.items():
            cfg.agents[name] = AgentConfig(
                contracts=ac.get("contracts"), baseline=ac.get("baseline")
            )
    return cfg


def _apply_env(cfg: Config) -> Config:
    """Env overrides YAML for the handful of flags that live in env (D9)."""
    cfg.capture.content = _env_bool("WESH_EVAL_CAPTURE_CONTENT", cfg.capture.content)
    cfg.capture.async_writes = _env_bool("WESH_EVAL_ASYNC", cfg.capture.async_writes)
    if db := os.environ.get("WESH_EVAL_DB"):
        cfg.storage.backend = db
    if db_path := os.environ.get("WESH_EVAL_DB_PATH"):
        cfg.storage.sqlite_path = db_path
    if mongo_uri := os.environ.get("WESH_EVAL_MONGO_URI"):
        cfg.storage.mongo_uri = mongo_uri
    if mongo_db := os.environ.get("WESH_EVAL_MONGO_DB"):
        cfg.storage.mongo_db = mongo_db
    return cfg


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
_active: Config | None = None


def load_config(yaml_path: str | Path | None = None) -> Config:
    """Load config from YAML (if present) then apply env overrides."""
    path = yaml_path or os.environ.get("WESH_EVAL_CONFIG", _DEFAULT_YAML)
    cfg = _from_yaml(_load_yaml(path))
    return _apply_env(cfg)


def get_config() -> Config:
    """Return the active config, loading defaults on first use."""
    global _active
    if _active is None:
        _active = load_config()
    return _active


def configure(**overrides: Any) -> Config:
    """Programmatic override — highest precedence in the resolution order.

    Accepts nested dataclass instances or a partial dict per section, e.g.:
        configure(storage=StorageConfig(backend="mongo"))
        configure(capture={"content": False})
    """
    cfg = get_config()
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise AttributeError(f"Unknown config section: {key!r}")
        current = getattr(cfg, key)
        if isinstance(value, dict) and hasattr(current, "__dataclass_fields__"):
            setattr(cfg, key, replace(current, **value))
        else:
            setattr(cfg, key, value)
    global _active
    _active = cfg
    return cfg


def reset_config() -> None:
    """Clear the cached active config (mainly for tests)."""
    global _active
    _active = None
