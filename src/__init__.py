"""POM tracer-tracking pipeline for nematic LC droplet vortex flows."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def project_root() -> Path:
    return PROJECT_ROOT


def resolve_path(p: str | Path) -> Path:
    """Resolve a config path relative to the project root (Windows-safe pathlib)."""
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: str | Path | None = None) -> dict:
    """Load the single source of truth: configs/config.yaml."""
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "config.yaml"
    config_path = resolve_path(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg
