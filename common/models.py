"""Locate (and lazily fetch) the MediaPipe model bundles."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import setup_models  # noqa: E402

MODEL_DIR = setup_models.MODEL_DIR


def model_path(name: str) -> str:
    """Absolute path to a model bundle, downloading it on first use."""
    p = setup_models.path_for(name)
    if not p.exists():
        print(f"[models] {name} missing -- fetching it once into {MODEL_DIR}")
        p = setup_models.ensure(name)
    return str(p)
