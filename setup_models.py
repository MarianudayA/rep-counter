"""Download the MediaPipe model bundles the projects need.

Run once:  python setup_models.py
Models land in cv-lab/models/ and are skipped if already present.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/mediapipe-models"

MODELS = {
    "hand_landmarker.task":
        f"{BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task":
        f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "pose_landmarker_full.task":
        f"{BASE}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "pose_landmarker_heavy.task":
        f"{BASE}/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
    "face_landmarker.task":
        f"{BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "efficientdet_lite0.tflite":
        f"{BASE}/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite",
}

MODEL_DIR = Path(__file__).resolve().parent / "models"


def path_for(name: str) -> Path:
    return MODEL_DIR / name


def ensure(name: str) -> Path:
    """Return the local path for a model, downloading it if missing."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    dest = path_for(name)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {name} ...", flush=True)
    urllib.request.urlretrieve(MODELS[name], tmp)
    tmp.replace(dest)
    return dest


def main() -> int:
    wanted = sys.argv[1:] or list(MODELS)
    for name in wanted:
        p = ensure(name)
        print(f"  {name:<32} {p.stat().st_size / 1e6:6.2f} MB")
    print(f"models in {MODEL_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
