"""Compare the two tracking backends on the SAME webcam frames.

    python scripts/compare_trackers.py              # records 10 s, then analyses
    python scripts/compare_trackers.py --seconds 15

While it records: sit or stand in view, hold BOTH hands up with fingers open and keep
as still as you can (the jitter numbers assume you're not moving).

Prints for each backend (holistic vs split):
  * ms per frame (speed)
  * how often each arm / hand / the head was detected
  * jitter: how much the retargeted joint angles wobble while you hold still (lower = better)
And then AGREEMENT: the median |holistic - split| angle per joint group on the same frames.
Small numbers = both backends see the same pose. Tens of degrees on wrists/fingers only
would point to a hand-axis convention difference between the two models.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from armsim.retarget import Retargeter  # noqa: E402
from armsim.sim import ArmSim  # noqa: E402
from armsim.track import open_camera  # noqa: E402
from armsim.tracking import SIDES, ArmTracker  # noqa: E402

GROUPS = {  # report jitter per group of joints (median of the per-joint std-devs)
    "shoulders+elbows": ("shoulder_flex", "shoulder_abd", "elbow"),
    "wrists": ("forearm_rot", "wrist_flex", "wrist_dev"),
    "fingers": ("index", "middle", "ring", "pinky", "thumb"),
    "head": ("neck_yaw", "neck_pitch", "neck_roll"),
}


def record(seconds: float, camera: int) -> list[np.ndarray]:
    cap = open_camera(camera)
    for _ in range(10):
        cap.read()
    frames, t0 = [], time.perf_counter()
    print(f"Recording {seconds:.0f} s: hold both hands up, fingers open, stay still...")
    while time.perf_counter() - t0 < seconds:
        ok, f = cap.read()
        if ok:
            frames.append(f)
            cv2.imshow("recording (hold still)", cv2.flip(f, 1))
            cv2.waitKey(1)
    cap.release()
    cv2.destroyAllWindows()
    print(f"  {len(frames)} frames")
    return frames


def analyse(backend: str, frames: list[np.ndarray], limits) -> list[dict[str, float]]:
    rt = Retargeter(limits)
    counts = {"right arm": 0, "left arm": 0, "right hand": 0, "left hand": 0, "head": 0}
    angles: dict[str, list[float]] = {}
    per_frame: list[dict[str, float]] = []
    ms = []
    with ArmTracker(backend=backend) as tracker:
        for i, f in enumerate(frames):
            t = time.perf_counter()
            res = tracker.process(f, timestamp_ms=33 * i + 1)
            ms.append((time.perf_counter() - t) * 1000)
            for s in SIDES:
                counts[f"{s} arm"] += res.arm_visible(s)
                counts[f"{s} hand"] += res.hand(s) is not None
            counts["head"] += res.head_visible
            out = rt(res)
            per_frame.append(out)
            for k, v in out.items():
                angles.setdefault(k, []).append(v)
    n = len(frames)
    print(f"\n[{backend}]  {np.mean(ms[5:]):.1f} ms/frame")
    print("  detected: " + "  ".join(f"{k} {100 * v / n:3.0f}%" for k, v in counts.items()))
    for group, joints in GROUPS.items():
        stds = [math.degrees(np.std(v)) for k, v in angles.items()
                if (k[2:] if k[:2] in ("r_", "l_") else k) in joints and len(v) > 10]
        print(f"  jitter {group:17s} " + (f"{np.median(stds):5.2f} deg" if stds else "  (not seen)"))
    return per_frame


def agreement(a: list[dict[str, float]], b: list[dict[str, float]]) -> None:
    print("\n[agreement]  median |holistic - split| on the same frames")
    for group, joints in GROUPS.items():
        diffs = [abs(math.degrees(fa[k] - fb[k])) for fa, fb in zip(a, b) for k in fa
                 if k in fb and (k[2:] if k[:2] in ("r_", "l_") else k) in joints]
        print(f"  {group:17s} " + (f"{np.median(diffs):5.1f} deg  (from {len(diffs)} values)" if diffs else "  (not seen by both)"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    arm = ArmSim()
    limits = {n: (arm.ctrl_low[i], arm.ctrl_high[i]) for i, n in enumerate(arm.actuator_names)}
    frames = record(args.seconds, args.camera)
    results = {backend: analyse(backend, frames, limits) for backend in ("holistic", "split")}
    agreement(results["holistic"], results["split"])


if __name__ == "__main__":
    main()
