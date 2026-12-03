"""Per-person calibration: how noisy your tracking is, and how far your fingers bend.

Two short poses (press `c` in the mirror app):
  1. HOLD STILL - arm relaxed at your side, hand open, fingers straight.
       -> finger "open" values, and the jitter (std-dev) of every joint while you're still.
  2. FIST       - make a tight fist.
       -> finger "closed" values.

How it's used
  * Fingers are remapped so YOUR open hand = robot fully open and YOUR fist = robot fully
    closed, whatever your hand size or how MediaPipe sees it.
  * Joints that were jittery while you held still get stronger smoothing (lower One-Euro
    cutoff); steady joints keep a fast response.

Saved to calibration.json (git-ignored, because it is specific to you and your camera).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CALIB_PATH = Path(__file__).resolve().parent.parent / "calibration.json"
HAND_CURL_JOINTS = ("index", "middle", "ring", "pinky", "thumb", "thumb_opp")

# Smoothing rule: cutoff_hz = BASE_CUTOFF * NOISE_REF_DEG / noise_deg, clamped.
# The floor matters: below ~0.4 Hz slow movements start to lag noticeably.
BASE_CUTOFF = 0.5
NOISE_REF_DEG = 1.0
MIN_CUTOFF, MAX_CUTOFF = 0.4, 1.2


@dataclass
class Calibration:
    finger_open: dict[str, float] = field(default_factory=dict)
    finger_closed: dict[str, float] = field(default_factory=dict)
    noise_deg: dict[str, float] = field(default_factory=dict)

    # -- fingers -------------------------------------------------------------
    def remap(self, name: str, raw: float, robot_max: float) -> float:
        lo, hi = self.finger_open.get(name), self.finger_closed.get(name)
        if lo is None or hi is None or abs(hi - lo) < 1e-3:
            return raw
        return (raw - lo) / (hi - lo) * robot_max

    # -- smoothing -----------------------------------------------------------
    def cutoffs(self) -> dict[str, float]:
        out = {}
        for name, noise in self.noise_deg.items():
            out[name] = float(np.clip(BASE_CUTOFF * NOISE_REF_DEG / max(noise, 1e-3), MIN_CUTOFF, MAX_CUTOFF))
        return out

    # -- building from recorded samples --------------------------------------
    @classmethod
    def from_samples(cls, still: list[dict[str, float]], still_raw_hand: list[dict[str, float]],
                     fist_raw_hand: list[dict[str, float]]) -> "Calibration":
        cal = cls()
        for name in still[0] if still else []:
            vals = np.degrees([s[name] for s in still if name in s])
            if len(vals) > 5 and name not in HAND_CURL_JOINTS:
                cal.noise_deg[name] = float(np.std(vals))
        for name in HAND_CURL_JOINTS:
            o = [s[name] for s in still_raw_hand if name in s]
            c = [s[name] for s in fist_raw_hand if name in s]
            if len(o) > 5 and len(c) > 5:
                cal.finger_open[name] = float(np.median(o))
                cal.finger_closed[name] = float(np.median(c))
        return cal

    def summary(self) -> str:
        lines = []
        if self.noise_deg:
            lines.append("jitter while still (deg) -> smoothing cutoff (Hz):")
            cut = self.cutoffs()
            for n, v in self.noise_deg.items():
                lines.append(f"  {n:14s} {v:5.2f} deg -> {cut[n]:.2f} Hz")
        for n in self.finger_open:
            lines.append(f"  {n:10s} open {self.finger_open[n]:.2f}  fist {self.finger_closed[n]:.2f}")
        return "\n".join(lines)

    # -- persistence ---------------------------------------------------------
    def save(self, path: Path = CALIB_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CALIB_PATH) -> "Calibration | None":
        if not path.exists():
            return None
        return cls(**json.loads(path.read_text(encoding="utf-8")))
