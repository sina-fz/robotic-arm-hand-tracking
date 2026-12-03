"""Headless sanity checks for the arm model (no window needed).

    python scripts/check_model.py

1. Every actuator reaches its target (with gravity on) within tolerance.
2. Worst case: arm held straight out horizontally does not sag much.
3. Finger coupling: middle/tip joints follow the base joint.
4. Sign conventions match the JOINT CONTRACT in models/bionic_arm.xml.
5. No shiver: a small 3 deg target step (like one new tracking frame) barely overshoots.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from armsim import ArmSim  # noqa: E402

TOL_DEG = 3.0
failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def settle(arm: ArmSim, targets: dict[str, float], seconds: float = 2.0) -> None:
    arm.reset()
    arm.set_targets(targets)
    arm.step(seconds)


def site(arm: ArmSim, body: str) -> np.ndarray:
    return arm.data.body(body).xpos.copy()


print("1) Each actuator reaches mid-range and near-limit targets")
arm = ArmSim()
for i, name in enumerate(arm.actuator_names):
    lo, hi = arm.ctrl_low[i], arm.ctrl_high[i]
    for frac in (0.5, 0.9):
        target = lo + frac * (hi - lo)
        settle(arm, {name: target})
        err = math.degrees(abs(arm.actuated_angles()[name] - target))
        check(err < TOL_DEG, f"{name:14s} target {math.degrees(target):7.1f} deg  error {err:5.2f} deg")

print("2) Worst-case gravity load: arm straight out to the side / forward")
for pose in ({"shoulder_abd": math.pi / 2}, {"shoulder_flex": math.pi / 2}):
    settle(arm, pose, 3.0)
    (name, target), = pose.items()
    err = math.degrees(abs(arm.actuated_angles()[name] - target))
    check(err < TOL_DEG, f"{name} held at 90 deg, sag {err:.2f} deg")

print("3) Finger coupling")
settle(arm, {"index": 1.0, "thumb": 0.8})
check(abs(arm.joint_angle("index_2") - 1.0) < 0.05, f"index_2 follows index_1 (={arm.joint_angle('index_2'):.3f}, want 1.0)")
check(abs(arm.joint_angle("index_3") - 0.8) < 0.05, f"index_3 = 0.8*index_1 (={arm.joint_angle('index_3'):.3f}, want 0.8)")
check(abs(arm.joint_angle("thumb_2") - 0.72) < 0.05, f"thumb_2 = 0.9*thumb_1 (={arm.joint_angle('thumb_2'):.3f}, want 0.72)")

print("4) Sign conventions (positive angle moves the expected way)")
settle(arm, {})
hand0, tip0 = site(arm, "hand"), site(arm, "middle_3")
settle(arm, {"shoulder_abd": 1.0})
check(site(arm, "hand")[1] < hand0[1] - 0.1, "shoulder_abd + moves hand outward (-y)")
settle(arm, {"shoulder_flex": 1.0})
check(site(arm, "hand")[0] > hand0[0] + 0.1, "shoulder_flex + moves hand forward (+x)")
settle(arm, {"elbow": 1.5})
check(site(arm, "hand")[0] > hand0[0] + 0.1, "elbow + brings forearm forward (+x)")
settle(arm, {"elbow": 1.5, "shoulder_rot": 1.0})
check(site(arm, "hand")[1] > -0.22 + 0.05, "shoulder_rot + swings bent forearm toward body (+y)")
settle(arm, {"wrist_dev": 0.4})
check(site(arm, "middle_3")[0] > tip0[0] + 0.01, "wrist_dev + tilts hand toward thumb (+x)")
settle(arm, {"wrist_flex": 1.0})
check(site(arm, "middle_3")[1] > tip0[1] + 0.05, "wrist_flex + bends hand toward palm side (+y)")
settle(arm, {"middle": 1.2})
check(site(arm, "middle_3")[1] > tip0[1] + 0.02, "finger curl + moves fingertip toward palm side (+y)")
settle(arm, {"forearm_rot": 1.0})
thumb = site(arm, "thumb_1")
check(thumb[1] > site(arm, "hand")[1] + 0.02, "forearm_rot + (pronation) turns thumb toward the body (+y)")

print("5) No shiver: overshoot on a small 3 deg target step")
base = {"shoulder_flex": 0.8, "shoulder_abd": 0.3, "elbow": 1.0, "index": 0.6, "thumb": 0.4, "thumb_opp": 0.4}
for name in arm.actuator_names:
    settle(arm, base)
    start = arm.actuated_angles()[name]
    step = 0.05 if start + 0.05 <= arm.ctrl_high[arm.actuator_names.index(name)] else -0.05
    arm.set_target(name, start + step)
    peak = 0.0
    for _ in range(400):
        arm.step()
        peak = max(peak, (arm.actuated_angles()[name] - start) / step)
    over = (peak - 1) * 100
    check(over < 5.0, f"{name:14s} overshoot {over:5.1f} %")

print()
if failures:
    print(f"{len(failures)} check(s) FAILED")
    sys.exit(1)
print("All checks passed.")
