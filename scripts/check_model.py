"""Headless sanity checks for the robot model (no window needed).

    python scripts/check_model.py

1. Every actuator reaches its target (with gravity on) within tolerance.
2. Worst case: each arm held straight out horizontally does not sag.
3. Finger coupling: middle/tip joints follow the base joint.
4. Sign conventions match the JOINT CONTRACT (models/build_model.py), for BOTH arms and the head.
5. Mirror symmetry: the same angles on both arms give exact mirror-image poses.
6. No shiver: a small 3 deg target step (like one new tracking frame) barely overshoots.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from armsim import ArmSim  # noqa: E402

TOL_DEG = 3.0
failures: list[str] = []
SIDES = {"right": ("r_", 1), "left": ("l_", -1)}   # prefix, m (+1 right, -1 left; y is mirrored)


def check(cond: bool, msg: str, quiet: bool = False) -> None:
    if not cond or not quiet:
        print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def settle(arm: ArmSim, targets: dict[str, float], seconds: float = 2.0) -> None:
    arm.reset()
    arm.set_targets(targets)
    arm.step(seconds)


def pos(arm: ArmSim, body: str) -> np.ndarray:
    return arm.data.body(body).xpos.copy()


arm = ArmSim()
print(f"model: {arm.model.nu} actuators")

print("1) Each actuator reaches mid-range and near-limit targets (only failures printed)")
worst = 0.0
for i, name in enumerate(arm.actuator_names):
    lo, hi = arm.ctrl_low[i], arm.ctrl_high[i]
    for frac in (0.3, 0.9):
        target = lo + frac * (hi - lo)
        settle(arm, {name: target})
        err = math.degrees(abs(arm.actuated_angles()[name] - target))
        worst = max(worst, err)
        check(err < TOL_DEG, f"{name:16s} target {math.degrees(target):7.1f} deg  error {err:5.2f} deg", quiet=True)
check(worst < TOL_DEG, f"all {arm.model.nu} actuators within {TOL_DEG} deg (worst {worst:.2f} deg)")

print("2) Worst-case gravity load: arm straight out to the side / forward")
for p, _ in SIDES.values():
    for j in ("shoulder_abd", "shoulder_flex"):
        settle(arm, {p + j: math.pi / 2}, 3.0)
        err = math.degrees(abs(arm.actuated_angles()[p + j] - math.pi / 2))
        check(err < TOL_DEG, f"{p + j} held at 90 deg, sag {err:.2f} deg")

print("3) Finger coupling")
for p, _ in SIDES.values():
    settle(arm, {p + "index": 1.0, p + "thumb": 0.8})
    a = {j: arm.joint_angle(p + j) for j in ("index_2", "index_3", "thumb_2")}
    check(abs(a["index_2"] - 1.0) < 0.05 and abs(a["index_3"] - 0.8) < 0.05 and abs(a["thumb_2"] - 0.72) < 0.05,
          f"{p}index_2/3 = 1.0/0.8 x base, thumb_2 = 0.9 x base  (got {a['index_2']:.2f}/{a['index_3']:.2f}, {a['thumb_2']:.2f})")

print("4) Sign conventions (positive angle moves the expected way), both arms")
for side, (p, m) in SIDES.items():
    settle(arm, {})
    sh = pos(arm, p + "upper_arm")
    hand0, tip0, idx0 = pos(arm, p + "hand"), pos(arm, p + "middle_3"), pos(arm, p + "index_3")
    out = lambda v: -m * v[1]       # "away from the body" coordinate
    palm = lambda v: m * v[1]       # "toward the palm side" coordinate
    settle(arm, {p + "shoulder_abd": 1.0})
    check(out(pos(arm, p + "hand")) > out(hand0) + 0.1, f"{side}: shoulder_abd + raises arm away from the body")
    settle(arm, {p + "shoulder_flex": 1.0})
    check(pos(arm, p + "hand")[0] > hand0[0] + 0.1, f"{side}: shoulder_flex + raises arm forward")
    settle(arm, {p + "elbow": 1.5})
    check(pos(arm, p + "hand")[0] > hand0[0] + 0.1, f"{side}: elbow + brings forearm forward")
    settle(arm, {p + "elbow": 1.5, p + "shoulder_rot": 1.0})
    check(out(pos(arm, p + "hand")) < out(sh) - 0.05, f"{side}: shoulder_rot + swings bent forearm toward the body")
    settle(arm, {p + "wrist_dev": 0.4})
    check(pos(arm, p + "middle_3")[0] > tip0[0] + 0.01, f"{side}: wrist_dev + tilts hand toward the thumb (+x)")
    settle(arm, {p + "wrist_flex": 1.0})
    check(palm(pos(arm, p + "middle_3")) > palm(tip0) + 0.05, f"{side}: wrist_flex + bends hand toward the palm")
    settle(arm, {p + "middle": 1.2})
    check(palm(pos(arm, p + "middle_3")) > palm(tip0) + 0.02, f"{side}: finger curl + closes toward the palm")
    settle(arm, {p + "index_spread": 0.3})
    check(pos(arm, p + "index_3")[0] > idx0[0] + 0.01, f"{side}: index_spread + moves finger toward the thumb (+x)")
    settle(arm, {p + "forearm_rot": 1.0})
    check(out(pos(arm, p + "thumb_1")) < out(pos(arm, p + "hand")) - 0.02,
          f"{side}: forearm_rot + (pronation) turns the thumb toward the body")

print("4b) Head")
def face_dir(arm):
    return arm.data.body("head").xmat.reshape(3, 3)[:, 0]   # head's forward (+x) axis in world
settle(arm, {"neck_yaw": 0.5}); check(face_dir(arm)[1] > 0.3, "neck_yaw + turns head to the robot's left (+y)")
settle(arm, {"neck_pitch": 0.5}); check(face_dir(arm)[2] < -0.3, "neck_pitch + looks down")
settle(arm, {"neck_roll": 0.4})
check(arm.data.body("head").xmat.reshape(3, 3)[:, 2][1] < -0.2, "neck_roll + tilts head toward the right shoulder (-y)")

print("5) Mirror symmetry: same angles on both arms -> mirror-image poses")
rng = np.random.default_rng(0)
worst_mm = 0.0
for _ in range(20):
    q = {}
    for i, name in enumerate(arm.actuator_names):
        if name.startswith("r_"):
            v = rng.uniform(arm.ctrl_low[i], arm.ctrl_high[i])
            q[name], q["l_" + name[2:]] = v, v
    settle(arm, q, 1.5)
    for b in range(arm.model.nbody):
        name = mujoco.mj_id2name(arm.model, mujoco.mjtObj.mjOBJ_BODY, b)
        if name and name.startswith("r_"):
            r, l = pos(arm, name), pos(arm, "l_" + name[2:])
            worst_mm = max(worst_mm, 1000 * np.abs(r - l * np.array([1, -1, 1])).max())
check(worst_mm < 1.0, f"left arm is the exact mirror of the right (worst body mismatch {worst_mm:.3f} mm)")

print("6) No shiver: overshoot on a small 3 deg target step (only failures printed)")
base = {"r_shoulder_flex": 0.8, "r_shoulder_abd": 0.3, "r_elbow": 1.0, "r_index": 0.6, "r_thumb": 0.4, "r_thumb_opp": 0.4,
        "l_shoulder_flex": 0.8, "l_shoulder_abd": 0.3, "l_elbow": 1.0, "l_index": 0.6, "l_thumb": 0.4, "l_thumb_opp": 0.4}
worst_over = 0.0
for i, name in enumerate(arm.actuator_names):
    settle(arm, base)
    start = arm.actuated_angles()[name]
    step = 0.05 if start + 0.05 <= arm.ctrl_high[i] else -0.05
    arm.set_target(name, start + step)
    peak = 0.0
    for _ in range(400):
        arm.step()
        peak = max(peak, (arm.actuated_angles()[name] - start) / step)
    over = (peak - 1) * 100
    worst_over = max(worst_over, over)
    check(over < 5.0, f"{name:16s} overshoot {over:5.1f} %", quiet=True)
check(worst_over < 5.0, f"all {arm.model.nu} actuators overshoot < 5 % (worst {worst_over:.1f} %)")

print()
if failures:
    print(f"{len(failures)} check(s) FAILED")
    sys.exit(1)
print("All checks passed.")
