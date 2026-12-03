"""Phase 3: retargeting - turn tracked landmarks into the robot's joint angles.

The idea in one sentence: express every tracked direction in the robot's own
coordinate frame, then "undo" the robot's joint chain one joint at a time.

Step by step
------------
1. TORSO FRAME. MediaPipe gives points in camera axes (+x image-right, +y down,
   +z away from camera). We build the robot's frame from your body instead:
       up      = hips-centre  -> shoulders-centre
       left    = right shoulder -> left shoulder   (made perpendicular to up)
       forward = left x up
   so it still works if you stand turned a little away from the camera.

2. SHOULDER (flex, abd). The upper-arm direction d = shoulder->elbow. The robot
   produces   d = Ry(-flex) * Rx(-abd) * (0,0,-1)
              = (cos(abd) sin(flex),  -sin(abd),  -cos(abd) cos(flex))
   so         abd  = asin(-d_y)      flex = atan2(d_x, -d_z)
   Blind spot ("gimbal lock"): arm straight out sideways (abd = 90 deg), where
   flex is undefined. Near it we hold the previous flex value.

3. ELBOW + SHOULDER ROTATION. Put the forearm direction (elbow->wrist) into the
   upper arm's frame. Its angle from straight = elbow; which way it points around
   the upper arm = shoulder_rot. With a straight elbow the rotation is undefined,
   so we hold the previous value (forearm_rot then takes care of the palm).

4. FOREARM TWIST + WRIST. Build the palm's frame from wrist, index knuckle and
   pinky knuckle (finger direction, across-the-knuckles, palm normal). Compare it
   with the robot's forearm frame and pull out the 3 remaining angles:
   M = Rz(forearm_rot) * Rx(wrist_flex) * Ry(-wrist_dev).

5. FINGERS. Each finger's curl = sum of its 3 bend angles. The robot finger bends
   q + q + 0.8q = 2.8q in total (coupled joints), so q = curl / 2.8.
   Thumb: curl over its two outer joints; opposition from how close the thumb tip
   is to the pinky knuckle.

Every angle follows the JOINT CONTRACT in models/bionic_arm.xml.
scripts/check_retarget.py checks this whole file by round-tripping the robot itself.
"""
from __future__ import annotations

import math

import numpy as np

from armsim.tracking import (
    INDEX, L_HIP, L_SHOULDER, MIDDLE, PINKY, R_ELBOW, R_HIP, R_SHOULDER, R_WRIST, RING,
    WRIST, TrackingResult, angle_between,
)

FINGER_LANDMARKS = {"index": INDEX, "middle": MIDDLE, "ring": RING, "pinky": PINKY}
FINGER_COUPLING_SUM = 1.0 + 1.0 + 0.8   # finger_1 + finger_2 + finger_3 (see <equality> in the XML)
THUMB_COUPLING_SUM = 0.9 + 0.7           # thumb_2 + thumb_3 (the joints the landmarks can see)


# ---------------------------------------------------------------------------
# rotation helpers
# ---------------------------------------------------------------------------
def rot_x(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def torso_frame(pose_world: np.ndarray) -> np.ndarray:
    """3x3 matrix whose rows are (forward, left, up) in camera axes.
    Multiply a camera-axes vector by it to get the vector in the robot's frame."""
    sh_mid = 0.5 * (pose_world[L_SHOULDER] + pose_world[R_SHOULDER])
    hip_mid = 0.5 * (pose_world[L_HIP] + pose_world[R_HIP])
    up = _unit(sh_mid - hip_mid)
    left = pose_world[L_SHOULDER] - pose_world[R_SHOULDER]
    left = _unit(left - np.dot(left, up) * up)
    forward = np.cross(left, up)
    return np.vstack([forward, left, up])


# ---------------------------------------------------------------------------
class Retargeter:
    """Stateful landmark -> joint-angle converter (remembers values for blind spots)."""

    def __init__(self, limits: dict[str, tuple[float, float]] | None = None, calibration=None):
        self.limits = limits or {}
        self.calibration = calibration   # armsim.calibration.Calibration or None
        self.prev: dict[str, float] = {"shoulder_flex": 0.0, "shoulder_rot": 0.0}
        self.raw_hand: dict[str, float] = {}   # finger values BEFORE calibration (used to calibrate)

    def _clip(self, name: str, value: float) -> float:
        lo, hi = self.limits.get(name, (-math.inf, math.inf))
        return float(min(max(value, lo), hi))

    # -- arm -----------------------------------------------------------------
    def arm_angles(self, pose_world: np.ndarray, T: np.ndarray) -> dict[str, float]:
        d = _unit(T @ (pose_world[R_ELBOW] - pose_world[R_SHOULDER]))
        abd = math.asin(float(np.clip(-d[1], -1.0, 1.0)))
        flex = math.atan2(d[0], -d[2])
        if flex < -math.pi / 2:          # arm up and slightly back: keep it continuous (e.g. 200 deg not -160)
            flex += 2 * math.pi
        # Blend toward the previous flex as we approach the sideways blind spot.
        w = float(np.clip((math.cos(abd) - 0.15) / 0.25, 0.0, 1.0))
        flex = w * flex + (1 - w) * self.prev["shoulder_flex"]
        flex, abd = self._clip("shoulder_flex", flex), self._clip("shoulder_abd", abd)

        upper = rot_y(-flex) @ rot_x(-abd)               # frame of the upper arm before shoulder_rot
        f = upper.T @ _unit(T @ (pose_world[R_WRIST] - pose_world[R_ELBOW]))
        elbow = math.atan2(math.hypot(f[0], f[1]), -f[2])
        rot = math.atan2(f[1], f[0])
        w = float(np.clip((math.sin(elbow) - 0.2) / 0.3, 0.0, 1.0))   # straight elbow -> rotation unknown
        rot = w * rot + (1 - w) * self.prev["shoulder_rot"]
        elbow, rot = self._clip("elbow", elbow), self._clip("shoulder_rot", rot)

        self.prev["shoulder_flex"], self.prev["shoulder_rot"] = flex, rot
        return {"shoulder_flex": flex, "shoulder_abd": abd, "shoulder_rot": rot, "elbow": elbow}

    # -- wrist -----------------------------------------------------------------
    @staticmethod
    def hand_frame(hand_world: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Columns = robot hand axes (x: toward index side, y: palm normal, z: back up the arm)."""
        knuckles_mid = 0.5 * (hand_world[INDEX[0]] + hand_world[PINKY[0]])
        down = _unit(T @ (knuckles_mid - hand_world[WRIST]))          # finger direction
        across = T @ (hand_world[INDEX[0]] - hand_world[PINKY[0]])
        across = _unit(across - np.dot(across, down) * down)
        palm = np.cross(-down, across)
        return np.column_stack([across, palm, -down])

    @staticmethod
    def _forearm_to_hand(arm: dict[str, float], H: np.ndarray) -> np.ndarray:
        forearm = (rot_y(-arm["shoulder_flex"]) @ rot_x(-arm["shoulder_abd"])
                   @ rot_z(arm["shoulder_rot"]) @ rot_y(-arm["elbow"]))
        return forearm.T @ H

    def wrist_angles(self, arm: dict[str, float], hand_world: np.ndarray, T: np.ndarray) -> dict[str, float]:
        """May also adjust arm["shoulder_rot"] (see the twist hand-off below)."""
        H = self.hand_frame(hand_world, T)
        M = self._forearm_to_hand(arm, H)
        forearm_rot = math.atan2(-M[0, 1], M[1, 1])
        # Twist hand-off: with a (nearly) straight elbow, shoulder_rot and forearm_rot spin
        # about the same line. If the forearm would pass its limit, give the excess to the shoulder.
        overflow = forearm_rot - self._clip("forearm_rot", forearm_rot)
        if overflow and arm["elbow"] < 0.35:
            arm["shoulder_rot"] = self._clip("shoulder_rot", arm["shoulder_rot"] + overflow)
            self.prev["shoulder_rot"] = arm["shoulder_rot"]
            M = self._forearm_to_hand(arm, H)
            forearm_rot = math.atan2(-M[0, 1], M[1, 1])
        wrist_flex = math.asin(float(np.clip(M[2, 1], -1.0, 1.0)))
        wrist_dev = -math.atan2(-M[2, 0], M[2, 2])
        return {
            "forearm_rot": self._clip("forearm_rot", forearm_rot),
            "wrist_flex": self._clip("wrist_flex", wrist_flex),
            "wrist_dev": self._clip("wrist_dev", wrist_dev),
        }

    # -- fingers ---------------------------------------------------------------
    def finger_angles(self, hand_world: np.ndarray) -> dict[str, float]:
        h = hand_world
        palm_dir = 0.5 * (h[INDEX[0]] + h[PINKY[0]]) - h[WRIST]
        raw = {}
        for name, (mcp, pip, dip, tip) in FINGER_LANDMARKS.items():
            seg1, seg2, seg3 = h[pip] - h[mcp], h[dip] - h[pip], h[tip] - h[dip]
            curl = angle_between(palm_dir, seg1) + angle_between(seg1, seg2) + angle_between(seg2, seg3)
            raw[name] = curl / FINGER_COUPLING_SUM
        # Thumb: landmarks 1 (CMC), 2 (MCP), 3 (IP), 4 (tip)
        t1, t2, t3 = h[2] - h[1], h[3] - h[2], h[4] - h[3]
        raw["thumb"] = (angle_between(t1, t2) + angle_between(t2, t3)) / THUMB_COUPLING_SUM
        palm_width = np.linalg.norm(h[INDEX[0]] - h[PINKY[0]]) + 1e-9
        reach = np.linalg.norm(h[4] - h[PINKY[0]]) / palm_width     # ~2+ open, ~1 thumb across palm
        raw["thumb_opp"] = float(np.interp(reach, [1.0, 2.0], [1.2, 0.0]))

        self.raw_hand = dict(raw)
        out = {}
        for name, value in raw.items():
            if self.calibration is not None:   # your open hand -> 0, your fist -> robot's max
                value = self.calibration.remap(name, value, self.limits.get(name, (0.0, 1.57))[1])
            out[name] = self._clip(name, value)
        return out

    # -- everything --------------------------------------------------------------
    def __call__(self, res: TrackingResult) -> dict[str, float]:
        """Joint targets for whatever is visible this frame (missing parts are omitted)."""
        if not res.has_arm:
            return {}
        T = torso_frame(res.pose_world)
        targets = self.arm_angles(res.pose_world, T)
        if res.has_hand:
            targets.update(self.wrist_angles(targets, res.hand_world, T))
            targets.update(self.finger_angles(res.hand_world))
        return targets
