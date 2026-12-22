"""Small helper to load config.yaml from the project root."""

from __future__ import annotations

from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path is not None else _ROOT / "config.yaml"
    with open(p) as f:
        return yaml.safe_load(f)
