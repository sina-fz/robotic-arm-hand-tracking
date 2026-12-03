"""Round-trip test for the retargeting math (no camera needed).

    python scripts/check_retarget.py

The robot plays the "person": we pose the simulated arm at random angles, read off
where its shoulder / elbow / wrist / knuckles / fingertips are, convert those to
fake MediaPipe landmarks (camera axes, body turned at a random angle), run the
Retargeter, and check we get the same angles back.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from armsim import ArmSim  # noqa: E402
from armsim.retarget import Retargeter, rot_z  # noqa: E402
from armsim.tracking import L_HIP, L_SHOULDER, R_ELBOW, R_HIP, R_SHOULDER, R_WRIST, TrackingResult  # noqa: E402

rng = np.random.default_rng(0)
arm = ArmSim()
m, d = arm.model, arm.data

# robot world (x fwd, y left, z up)  ->  MediaPipe camera axes (x right, y down, z away)
TORSO_TO_CAM = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], dtype=float)
TIP_LEN = {"thumb_3": 0.024, "index_3": 0.02, "middle_3": 0.021, "ring_3": 0.02, "pinky_3": 0.018}
FINGER_JOINTS = {"index": "index", "middle": "middle", "ring": "ring", "pinky": "pinky"}


def pose_robot(q: dict[str, float]) -> None:
    mujoco.mj_resetData(m, d)
    for name, v in q.items():
        if name in FINGER_JOINTS:
            d.joint(f"{name}_1").qpos = v
            d.joint(f"{name}_2").qpos = v
            d.joint(f"{name}_3").qpos = 0.8 * v
        elif name == "thumb":
            d.joint("thumb_1").qpos = v
            d.joint("thumb_2").qpos = 0.9 * v
            d.joint("thumb_3").qpos = 0.7 * v
        else:
            d.joint(name).qpos = v
    mujoco.mj_kinematics(m, d)


def pos(body: str) -> np.ndarray:
    return d.body(body).xpos.copy()


def tip(body: str) -> np.ndarray:
    return pos(body) + d.body(body).xmat.reshape(3, 3) @ np.array([0, 0, -TIP_LEN[body]])


def fake_landmarks(yaw: float) -> TrackingResult:
    pose = np.zeros((33, 3))
    pose[R_SHOULDER], pose[R_ELBOW], pose[R_WRIST] = pos("upper_arm"), pos("forearm"), pos("hand")
    pose[L_SHOULDER] = [0, 0.22, 1.42]
    pose[R_HIP], pose[L_HIP] = [0, -0.1, 0.95], [0, 0.1, 0.95]
    hand = [pos("hand"), pos("thumb_1"), pos("thumb_2"), pos("thumb_3"), tip("thumb_3")]
    for f in ("index", "middle", "ring", "pinky"):
        hand += [pos(f"{f}_1"), pos(f"{f}_2"), pos(f"{f}_3"), tip(f"{f}_3")]
    hand = np.array(hand)
    to_cam = TORSO_TO_CAM @ rot_z(yaw)           # the person stands turned by `yaw`
    pose_cam = (pose - pose[[L_HIP, R_HIP]].mean(0)) @ to_cam.T
    hand_cam = (hand - hand.mean(0)) @ to_cam.T  # hand world landmarks are centred on the hand
    return TrackingResult(timestamp_ms=0, pose_world=pose_cam, pose_visibility=np.ones(33),
                          hand_world=hand_cam, pose_image=np.zeros((33, 3)), hand_image=np.zeros((21, 3)))


def random_pose() -> dict[str, float]:
    u = rng.uniform
    return {
        "shoulder_flex": u(-0.5, 2.0), "shoulder_abd": u(-0.3, 1.1), "shoulder_rot": u(-1.2, 1.2),
        "elbow": u(0.6, 2.3), "forearm_rot": u(-1.3, 1.3), "wrist_flex": u(-1.0, 1.0),
        "wrist_dev": u(-0.45, 0.35), "index": u(0, 1.5), "middle": u(0, 1.5), "ring": u(0, 1.5),
        "pinky": u(0, 1.5), "thumb": u(0.05, 1.0),
    }


limits = {n: (arm.ctrl_low[i], arm.ctrl_high[i]) for i, n in enumerate(arm.actuator_names)}
worst: dict[str, float] = {}
N = 300
for _ in range(N):
    q = random_pose()
    pose_robot(q)
    out = Retargeter(limits)(fake_landmarks(yaw=rng.uniform(-0.6, 0.6)))
    for name, v in q.items():
        worst[name] = max(worst.get(name, 0.0), abs(math.degrees(out[name] - v)))

print(f"Round trip over {N} random poses (body turned up to +-34 deg), worst error per joint:")
fail = False
for name, err in worst.items():
    ok = err < 1.0
    fail |= not ok
    print(f"  {'PASS' if ok else 'FAIL'}  {name:14s} {err:6.3f} deg")

# Blind spot: straight elbow. Shoulder rotation is unknowable, but the HAND must still end up right.
# (Thumb excluded: thumb opposition is a heuristic from thumb-tip distance, checked live, not here.)
print("Straight elbow (shoulder_rot unobservable): hand must still land in the same place")
max_cm = 0.0
for _ in range(100):
    q = random_pose()
    q["elbow"] = 0.0
    pose_robot(q)
    lm = fake_landmarks(0.0)
    want = np.array([pos(b) for b in ("hand", "index_3", "pinky_3")])
    pose_robot(Retargeter(limits)(lm))
    got = np.array([pos(b) for b in ("hand", "index_3", "pinky_3")])
    max_cm = max(max_cm, 100 * np.abs(got - want).max())
ok = max_cm < 0.5
fail |= not ok
print(f"  {'PASS' if ok else 'FAIL'}  worst fingertip/wrist position error {max_cm:.3f} cm")

print("\nAll retarget checks passed." if not fail else "\nSome retarget checks FAILED.")
sys.exit(1 if fail else 0)
