"""Round-trip test for the retargeting math (no camera needed).

    python scripts/check_retarget.py

The robot plays the "person": we pose BOTH simulated arms, the fingers and the head at
random angles, read off where its shoulders / elbows / wrists / knuckles / fingertips /
nose / ears are, convert those to fake MediaPipe landmarks (camera axes, body turned
at a random angle), run the Retargeter, and check we get the same angles back.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from armsim import ArmSim  # noqa: E402
from armsim.calibration import Calibration  # noqa: E402
from armsim.retarget import Retargeter, rot_z  # noqa: E402
from armsim.tracking import (  # noqa: E402
    L_EAR, L_ELBOW, L_HIP, L_SHOULDER, L_WRIST, NOSE, R_EAR, R_ELBOW, R_HIP, R_SHOULDER, R_WRIST,
    HandData, TrackingResult,
)

rng = np.random.default_rng(0)
arm = ArmSim()
m, d = arm.model, arm.data

# robot world (x fwd, y left, z up)  ->  MediaPipe camera axes (x right, y down, z away)
TORSO_TO_CAM = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], dtype=float)
TIP_LEN = {"thumb_3": 0.024, "index_3": 0.02, "middle_3": 0.021, "ring_3": 0.02, "pinky_3": 0.018}
FINGERS = ("index", "middle", "ring", "pinky")
P = {"right": "r_", "left": "l_"}
# The test calibration: no finger remap, head neutral = exactly level (the robot's fake "nose" is level).
CAL = Calibration(head_neutral={"neck_yaw": 0.0, "neck_pitch": 0.0, "neck_roll": 0.0})


def pose_robot(q: dict[str, float]) -> None:
    mujoco.mj_resetData(m, d)
    for name, v in q.items():
        base = name[2:] if name[:2] in ("r_", "l_") else name
        p = name[:2]
        if base in FINGERS:
            d.joint(f"{p}{base}_1").qpos = v
            d.joint(f"{p}{base}_2").qpos = v
            d.joint(f"{p}{base}_3").qpos = 0.8 * v
        elif base == "thumb":
            d.joint(f"{p}thumb_1").qpos = v
            d.joint(f"{p}thumb_2").qpos = 0.9 * v
            d.joint(f"{p}thumb_3").qpos = 0.7 * v
        else:
            d.joint(name).qpos = v
    mujoco.mj_kinematics(m, d)


def pos(body: str) -> np.ndarray:
    return d.body(body).xpos.copy()


def local(body: str, offset) -> np.ndarray:
    return pos(body) + d.body(body).xmat.reshape(3, 3) @ np.asarray(offset, dtype=float)


def tip(body: str) -> np.ndarray:
    return local(body, (0, 0, -TIP_LEN[body[2:]]))


def hand_points(p: str) -> np.ndarray:
    pts = [pos(p + "hand"), pos(p + "thumb_1"), pos(p + "thumb_2"), pos(p + "thumb_3"), tip(p + "thumb_3")]
    for f in FINGERS:
        pts += [pos(f"{p}{f}_1"), pos(f"{p}{f}_2"), pos(f"{p}{f}_3"), tip(f"{p}{f}_3")]
    return np.array(pts)


def fake_landmarks(yaw: float, hips_visible: bool = True) -> TrackingResult:
    pose = np.zeros((33, 3))
    pose[R_SHOULDER], pose[R_ELBOW], pose[R_WRIST] = pos("r_upper_arm"), pos("r_forearm"), pos("r_hand")
    pose[L_SHOULDER], pose[L_ELBOW], pose[L_WRIST] = pos("l_upper_arm"), pos("l_forearm"), pos("l_hand")
    pose[R_HIP], pose[L_HIP] = [0, -0.1, 0.95], [0, 0.1, 0.95]
    pose[NOSE] = local("head", (0.10, 0, 0.12))          # level with the ears
    pose[L_EAR] = local("head", (0, 0.075, 0.12))
    pose[R_EAR] = local("head", (0, -0.075, 0.12))
    to_cam = TORSO_TO_CAM @ rot_z(yaw)                    # the person stands turned by `yaw`
    pose_cam = (pose - pose[[L_HIP, R_HIP]].mean(0)) @ to_cam.T
    hands = {}
    for side, p in P.items():
        h = hand_points(p)
        hands[side] = HandData(image=np.zeros((21, 3)), world=(h - h.mean(0)) @ to_cam.T)
    vis = np.ones(33)
    if not hips_visible:                                  # seated at a desk: hips hidden
        vis[[L_HIP, R_HIP]] = 0.0
    return TrackingResult(timestamp_ms=0, pose_world=pose_cam, pose_visibility=vis,
                          pose_image=np.zeros((33, 3)), hands=hands)


def random_pose() -> dict[str, float]:
    u = rng.uniform
    q = {"neck_yaw": u(-1.2, 1.2), "neck_pitch": u(-0.7, 0.8), "neck_roll": u(-0.5, 0.5)}
    for p in P.values():
        q.update({
            p + "shoulder_flex": u(-0.5, 2.0), p + "shoulder_abd": u(-0.3, 1.1), p + "shoulder_rot": u(-1.2, 1.2),
            p + "elbow": u(0.6, 2.3), p + "forearm_rot": u(-1.3, 1.3), p + "wrist_flex": u(-1.0, 1.0),
            p + "wrist_dev": u(-0.45, 0.35), p + "thumb": u(0.05, 1.0),
            p + "index_spread": u(-0.3, 0.3), p + "ring_spread": u(-0.3, 0.3), p + "pinky_spread": u(-0.3, 0.3),
        })
        for f in FINGERS:
            q[p + f] = u(0, 1.5)
    return q


limits = {n: (arm.ctrl_low[i], arm.ctrl_high[i]) for i, n in enumerate(arm.actuator_names)}
worst: dict[str, float] = {}
N = 300
for _ in range(N):
    q = random_pose()
    pose_robot(q)
    out = Retargeter(limits, calibration=CAL)(fake_landmarks(yaw=rng.uniform(-0.6, 0.6)))
    for name, v in q.items():
        if name.endswith("_spread") and q[name.replace("_spread", "")] > 0.75:
            continue   # spread is faded out on curled fingers (on purpose), so only compare straight-ish ones
        worst[name] = max(worst.get(name, 0.0), abs(math.degrees(out[name] - v)))

print(f"Round trip over {N} random poses (body turned up to +-34 deg), worst error per joint group:")
fail = False
groups: dict[str, float] = {}
for name, err in worst.items():
    key = name if name.startswith("neck") else name[2:] + " (both arms)"
    groups[key] = max(groups.get(key, 0.0), err)
for key, err in groups.items():
    ok = err < 1.0
    fail |= not ok
    print(f"  {'PASS' if ok else 'FAIL'}  {key:26s} {err:6.3f} deg")
for side, p in P.items():
    e = max(v for k, v in worst.items() if k.startswith(p))
    print(f"  {'PASS' if e < 1.0 else 'FAIL'}  {side} arm worst of all joints {e:.3f} deg")

# Seated: hips hidden -> "up" comes from the camera instead of hips->shoulders.
# (Our fake camera is upright, so this path must also round-trip exactly.)
print("Seated (hips not visible -> camera 'up' fallback)")
worst_seated = 0.0
for _ in range(100):
    q = random_pose()
    pose_robot(q)
    out = Retargeter(limits, calibration=CAL)(fake_landmarks(rng.uniform(-0.6, 0.6), hips_visible=False))
    for name, v in q.items():
        if name.endswith("_spread") and q[name.replace("_spread", "")] > 0.75:
            continue
        worst_seated = max(worst_seated, abs(math.degrees(out[name] - v)))
ok = worst_seated < 1.0
fail |= not ok
print(f"  {'PASS' if ok else 'FAIL'}  worst joint error with hips hidden {worst_seated:.3f} deg")

# Blind spot: straight elbow. Shoulder rotation is unknowable, but the HAND must still end up right.
# (Thumb excluded: thumb opposition is a heuristic from thumb-tip distance, checked live, not here.)
print("Straight elbows (shoulder_rot unobservable): hands must still land in the same place")
max_cm = 0.0
bodies = [p + b for p in P.values() for b in ("hand", "index_3", "pinky_3")]
for _ in range(100):
    q = random_pose()
    q["r_elbow"] = q["l_elbow"] = 0.0
    for k in [k for k in q if k.endswith("_spread")]:
        q[k] = 0.0   # spread fades out on curled fingers by design; keep this test about the elbow
    pose_robot(q)
    want = np.array([pos(b) for b in bodies])
    pose_robot(Retargeter(limits, calibration=CAL)(fake_landmarks(0.0)))
    got = np.array([pos(b) for b in bodies])
    max_cm = max(max_cm, 100 * np.abs(got - want).max())
ok = max_cm < 0.5
fail |= not ok
print(f"  {'PASS' if ok else 'FAIL'}  worst fingertip/wrist position error {max_cm:.3f} cm")

print("\nAll retarget checks passed." if not fail else "\nSome retarget checks FAILED.")
sys.exit(1 if fail else 0)
