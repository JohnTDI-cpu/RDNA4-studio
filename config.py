"""
config.py — Load and manage rdna4-studio configuration from config.yaml.

Priority (highest → lowest):
  1. CLI flags / environment variables
  2. config.yaml
  3. Built-in defaults
"""

import os
import yaml
from pathlib import Path

_CONFIG_FILE = Path(__file__).parent / "config.yaml"

_DEFAULTS = {
    "server": {
        "host": "0.0.0.0",
        "port": 8080,
        "auto_load": True,
    },
    "model": {
        "quant_dir": "",
        "max_context": 4096,
        "system_prompt": "You are a helpful assistant.",
    },
    "sampling": {
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 0,
        "max_tokens": 512,
        "repetition_penalty": 1.0,
    },
    "benchmark": {
        "ctx_lengths": [128, 512, 1024, 2048],
        "tokens": 50,
    },
}

_cfg = None


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override into base recursively."""
    merged = base.copy()
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load(config_path: str | None = None) -> dict:
    """Load config from YAML file, merged with defaults."""
    global _cfg
    path = Path(config_path) if config_path else _CONFIG_FILE
    if path.exists():
        with open(path, "r") as f:
            user_cfg = yaml.safe_load(f) or {}
        _cfg = _deep_merge(_DEFAULTS, user_cfg)
    else:
        _cfg = _DEFAULTS.copy()

    # Environment variable overrides
    if os.environ.get("QUANT_DIR"):
        _cfg["model"]["quant_dir"] = os.environ["QUANT_DIR"]

    return _cfg


def get() -> dict:
    """Return current config (auto-loads if not loaded yet)."""
    if _cfg is None:
        load()
    return _cfg


def get_sampling() -> dict:
    """Return sampling section."""
    return get()["sampling"]


def get_model() -> dict:
    """Return model section."""
    return get()["model"]


def get_server() -> dict:
    """Return server section."""
    return get()["server"]


def get_benchmark() -> dict:
    """Return benchmark section."""
    return get()["benchmark"]


def as_dict() -> dict:
    """Return full config as plain dict (safe for JSON serialization)."""
    return get().copy()
