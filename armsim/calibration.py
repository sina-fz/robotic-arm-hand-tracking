"""Per-person calibration: tracking noise, finger range (both hands) and head neutral.

Two short poses (press `c` in the mirror app):
  1. HOLD STILL - arms relaxed, hands OPEN with fingers straight, look straight at the screen.
       -> each hand's "open" values, your head's neutral angles, and the jitter
          (std-dev) of every joint while you're still.
  2. FISTS      - make tight fists with both hands.
       -> each hand's "closed" values.

How it's used
  * Fingers are remapped so YOUR open hand = robot fully open and YOUR fist = robot fully
    closed, per hand, whatever your hand size or how MediaPipe sees it.
  * Head angles are measured relative to how you held your head while looking at the screen.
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
VERSION = 2
CURL_SUFFIXES = ("index", "middle", "ring", "pinky", "thumb", "thumb_opp")   # remapped open -> fist
HEAD_JOINTS = ("neck_yaw", "neck_pitch", "neck_roll")

# Smoothing rule: cutoff_hz = BASE_CUTOFF * NOISE_REF_DEG / noise_deg, clamped.
# The floor matters: below ~0.4 Hz slow movements start to lag noticeably.
BASE_CUTOFF = 0.5
NOISE_REF_DEG = 1.0
MIN_CUTOFF, MAX_CUTOFF = 0.4, 1.2


def is_curl_joint(name: str) -> bool:
    """r_index, l_thumb_opp ... (not the spread joints, not the arm)."""
    return name[2:] in CURL_SUFFIXES if name[:2] in ("r_", "l_") else False


@dataclass
class Calibration:
    finger_open: dict[str, float] = field(default_factory=dict)
    finger_closed: dict[str, float] = field(default_factory=dict)
    noise_deg: dict[str, float] = field(default_factory=dict)
    head_neutral: dict[str, float] = field(default_factory=dict)
    version: int = VERSION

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
                     fist_raw_hand: list[dict[str, float]], still_raw_head: list[dict[str, float]] = ()) -> "Calibration":
        cal = cls()
        names = sorted({k for s in still for k in s})
        for name in names:
            vals = np.degrees([s[name] for s in still if name in s])
            if len(vals) > 5 and not is_curl_joint(name):
                cal.noise_deg[name] = float(np.std(vals))
        hand_names = sorted({k for s in list(still_raw_hand) + list(fist_raw_hand) for k in s})
        for name in hand_names:
            if not is_curl_joint(name):
                continue
            o = [s[name] for s in still_raw_hand if name in s]
            c = [s[name] for s in fist_raw_hand if name in s]
            if len(o) > 5 and len(c) > 5:
                cal.finger_open[name] = float(np.median(o))
                cal.finger_closed[name] = float(np.median(c))
        for name in HEAD_JOINTS:
            vals = [s[name] for s in still_raw_head if name in s]
            if len(vals) > 5:
                cal.head_neutral[name] = float(np.median(vals))
        return cal

    def summary(self) -> str:
        lines = []
        if self.noise_deg:
            lines.append("jitter while still (deg) -> smoothing cutoff (Hz):")
            cut = self.cutoffs()
            for n, v in self.noise_deg.items():
                lines.append(f"  {n:18s} {v:5.2f} deg -> {cut[n]:.2f} Hz")
        if self.finger_open:
            lines.append("hand range (raw open -> fist):")
            for n in self.finger_open:
                lines.append(f"  {n:14s} open {self.finger_open[n]:.2f}  fist {self.finger_closed[n]:.2f}")
        if self.head_neutral:
            lines.append("head neutral (deg): " + "  ".join(f"{k} {np.degrees(v):.0f}" for k, v in self.head_neutral.items()))
        return "\n".join(lines)

    # -- persistence ---------------------------------------------------------
    def save(self, path: Path = CALIB_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CALIB_PATH) -> "Calibration | None":
        """Returns None if there is no file or it is from an older version (re-calibrate)."""
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("version") != VERSION:
                print("calibration.json is from an older version - press c to re-calibrate")
                return None
            return cls(**data)
        except (ValueError, TypeError) as e:
            print(f"could not read calibration.json ({e}) - press c to re-calibrate")
            return None
