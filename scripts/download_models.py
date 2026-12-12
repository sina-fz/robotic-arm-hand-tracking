"""Download the MediaPipe model files used for tracking into assets/.

    python scripts/download_models.py

The .task files are ~10-30 MB each and are git-ignored, so every club member runs this once.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "pose_landmarker_full.task": f"{BASE}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "pose_landmarker_lite.task": f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "hand_landmarker.task": f"{BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    # Default tracker since Phase 6: body + both hands + face in one model
    "holistic_landmarker.task": f"{BASE}/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task",
}


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        dest = ASSETS / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"already have {name}")
            continue
        print(f"downloading {name} ...", end=" ", flush=True)
        urllib.request.urlretrieve(url, dest)
        print(f"{dest.stat().st_size / 1e6:.1f} MB")
    print(f"done -> {ASSETS}")


if __name__ == "__main__":
    main()
