"""Retargeting - turn tracked landmarks into the robot's joint angles (both arms + head).

The idea in one sentence: express every tracked direction in the robot's own
coordinate frame, then "undo" the robot's joint chain one joint at a time.

Step by step
------------
1. TORSO FRAME. MediaPipe gives points in camera axes (+x image-right, +y down,
   +z away from camera). We build the robot's frame from your body instead:
       up      = hips-centre  -> shoulders-centre   (seated, hips hidden: camera "up")
       left    = right shoulder -> left shoulder   (made perpendicular to up)
       forward = left x up
   so it still works if you stand turned a little away from the camera.

2. LEFT ARM = MIRRORED RIGHT ARM. The robot's left arm is an exact mirror of its right
   arm (models/build_model.py). So for the left side we reflect every vector across the
   body's midline (flip the "left" component) and run the very same right-arm math.
   One solver, two arms, and the joint signs mean the same thing on both sides.

3. SHOULDER (flex, abd). The upper-arm direction d = shoulder->elbow. The robot
   produces   d = Ry(-flex) * Rx(-abd) * (0,0,-1)
              = (cos(abd) sin(flex),  -sin(abd),  -cos(abd) cos(flex))
   so         abd  = asin(-d_y)      flex = atan2(d_x, -d_z)
   Blind spot ("gimbal lock"): arm straight out sideways (abd = 90 deg), where
   flex is undefined. Near it we hold the previous flex value.

4. ELBOW + SHOULDER ROTATION. Put the forearm direction (elbow->wrist) into the
   upper arm's frame. Its angle from straight = elbow; which way it points around
   the upper arm = shoulder_rot. With a straight elbow the rotation is undefined,
   so we hold the previous value (forearm_rot then takes care of the palm).

5. FOREARM TWIST + WRIST. Build the palm's frame from wrist, index knuckle and
   pinky knuckle (finger direction, across-the-knuckles, palm normal). Compare it
   with the robot's forearm frame and pull out the 3 remaining angles:
   M = Rz(forearm_rot) * Rx(wrist_flex) * Ry(-wrist_dev).

6. FINGERS. Each finger's first segment, seen in the palm frame, gives its knuckle
   bend AND its sideways spread (same two-angle trick as the shoulder). Curl = knuckle
   bend + the two outer bends; the robot finger bends q + q + 0.8q = 2.8q (coupled), so
   q = curl / 2.8. Spread fades out as the finger curls (it is meaningless in a fist).
   Thumb: curl over its two outer joints; opposition from thumb-tip-to-pinky distance.

7. HEAD. Ears give "left", nose minus mid-ear gives "forward"; that frame relative to
   the torso frame -> yaw, pitch, roll (M = Rz(yaw) Ry(pitch) Rx(roll)). Your nose sits a
   bit below your ears, so "looking straight" reads as slightly down: a neutral offset
   (default, or measured by calibration) is subtracted.

Every angle follows the JOINT CONTRACT at the top of models/build_model.py.
scripts/check_retarget.py checks all of this by round-tripping the robot itself.
"""
from __future__ import annotations

import math

import numpy as np

from armsim.tracking import (
    ARM_IDS, INDEX, L_EAR, L_HIP, L_SHOULDER, MIDDLE, NOSE, PINKY, R_EAR, R_HIP, R_SHOULDER, RING,
    WRIST, TrackingResult, angle_between, cross,
)

PREFIX = {"right": "r_", "left": "l_"}
MIRROR = np.diag([1.0, -1.0, 1.0])     # reflection across the body's midline (flip "left")
FINGER_LANDMARKS = {"index": INDEX, "middle": MIDDLE, "ring": RING, "pinky": PINKY}
SPREAD_FINGERS = ("index", "ring", "pinky")
FINGER_COUPLING_SUM = 1.0 + 1.0 + 0.8   # finger_1 + finger_2 + finger_3 (see <equality> in the model)
THUMB_COUPLING_SUM = 0.9 + 0.7           # thumb_2 + thumb_3 (the joints the landmarks can see)
HEAD_JOINTS = ("neck_yaw", "neck_pitch", "neck_roll")
# Nose tip is ~2-3 cm below ear level, ~10 cm in front: looking straight reads ~14 deg "down".
DEFAULT_HEAD_NEUTRAL = {"neck_yaw": 0.0, "neck_pitch": 0.25, "neck_roll": 0.0}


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
    return v / (math.sqrt(v @ v) + 1e-12)


def clamp(x: float, lo: float, hi: float) -> float:
    """np.clip for a single number, about 10x faster."""
    return float(min(max(x, lo), hi))


def torso_frame(pose_world: np.ndarray, visibility: np.ndarray | None = None) -> np.ndarray:
    """3x3 matrix whose rows are (forward, left, up) in camera axes.
    Multiply a camera-axes vector by it to get the vector in the robot's frame.

    Seated at a desk your hips are often out of view and MediaPipe only guesses them,
    which tilts "up". When the hips are poorly visible we blend toward the camera's own
    up direction (assumes an upright camera and an upright person)."""
    sh_mid = 0.5 * (pose_world[L_SHOULDER] + pose_world[R_SHOULDER])
    hip_mid = 0.5 * (pose_world[L_HIP] + pose_world[R_HIP])
    up = _unit(sh_mid - hip_mid)
    if visibility is not None:
        hip_vis = float(min(visibility[L_HIP], visibility[R_HIP]))
        w = clamp((hip_vis - 0.3) / 0.4, 0.0, 1.0)   # 1 = trust hips, 0 = trust camera
        up = _unit(w * up + (1 - w) * np.array([0.0, -1.0, 0.0]))
    left = pose_world[L_SHOULDER] - pose_world[R_SHOULDER]
    left = _unit(left - np.dot(left, up) * up)
    forward = cross(left, up)
    return np.vstack([forward, left, up])


# ---------------------------------------------------------------------------
class Retargeter:
    """Stateful landmark -> joint-angle converter (remembers values for blind spots)."""

    def __init__(self, limits: dict[str, tuple[float, float]] | None = None, calibration=None,
                 sides: tuple[str, ...] = ("right", "left"), head: bool = True, hands: bool = True):
        self.limits = limits or {}
        self.calibration = calibration   # armsim.calibration.Calibration or None
        self.sides, self.head, self.hands = sides, head, hands
        self.prev = {s: {"shoulder_flex": 0.0, "shoulder_rot": 0.0} for s in ("right", "left")}
        self.raw_hand: dict[str, float] = {}   # hand values BEFORE calibration (used to calibrate)
        self.raw_head: dict[str, float] = {}   # head angles BEFORE the neutral offset

    def _clip(self, name: str, value: float) -> float:
        lo, hi = self.limits.get(name, (-math.inf, math.inf))
        return float(min(max(value, lo), hi))

    # -- arm -----------------------------------------------------------------
    def arm_angles(self, side: str, pose_world: np.ndarray, T: np.ndarray) -> dict[str, float]:
        """T is the (side-mirrored) torso frame. Returns UNprefixed names."""
        sh, el, wr = ARM_IDS[side]
        return self.arm_from_bones(side, T @ (pose_world[el] - pose_world[sh]), T @ (pose_world[wr] - pose_world[el]))

    def arm_from_bones(self, side: str, upper_bone: np.ndarray, fore_bone: np.ndarray) -> dict[str, float]:
        """Joint angles from the directions of the two arm bones (torso frame, as a right arm)."""
        p, prev = PREFIX[side], self.prev[side]
        d = _unit(upper_bone)
        abd = math.asin(clamp(-d[1], -1.0, 1.0))
        flex = math.atan2(d[0], -d[2])
        if flex < -math.pi / 2:          # arm up and slightly back: keep it continuous (e.g. 200 deg not -160)
            flex += 2 * math.pi
        # Blend toward the previous flex as we approach the sideways blind spot.
        w = clamp((math.cos(abd) - 0.15) / 0.25, 0.0, 1.0)
        flex = w * flex + (1 - w) * prev["shoulder_flex"]
        flex, abd = self._clip(p + "shoulder_flex", flex), self._clip(p + "shoulder_abd", abd)

        upper = rot_y(-flex) @ rot_x(-abd)               # frame of the upper arm before shoulder_rot
        f = upper.T @ _unit(fore_bone)
        elbow = math.atan2(math.hypot(f[0], f[1]), -f[2])
        rot = math.atan2(f[1], f[0])
        w = clamp((math.sin(elbow) - 0.2) / 0.3, 0.0, 1.0)   # straight elbow -> rotation unknown
        rot = w * rot + (1 - w) * prev["shoulder_rot"]
        elbow, rot = self._clip(p + "elbow", elbow), self._clip(p + "shoulder_rot", rot)

        prev["shoulder_flex"], prev["shoulder_rot"] = flex, rot
        return {"shoulder_flex": flex, "shoulder_abd": abd, "shoulder_rot": rot, "elbow": elbow}

    # -- wrist -----------------------------------------------------------------
    @staticmethod
    def hand_frame(hand_world: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Columns = robot hand axes (x: toward index side, y: palm normal, z: back up the arm)."""
        knuckles_mid = 0.5 * (hand_world[INDEX[0]] + hand_world[PINKY[0]])
        down = _unit(T @ (knuckles_mid - hand_world[WRIST]))          # finger direction
        across = T @ (hand_world[INDEX[0]] - hand_world[PINKY[0]])
        across = _unit(across - np.dot(across, down) * down)
        palm = cross(-down, across)
        return np.column_stack([across, palm, -down])

    @staticmethod
    def _forearm_to_hand(arm: dict[str, float], H: np.ndarray) -> np.ndarray:
        forearm = (rot_y(-arm["shoulder_flex"]) @ rot_x(-arm["shoulder_abd"])
                   @ rot_z(arm["shoulder_rot"]) @ rot_y(-arm["elbow"]))
        return forearm.T @ H

    def wrist_angles(self, side: str, arm: dict[str, float], H: np.ndarray) -> dict[str, float]:
        """May also adjust arm["shoulder_rot"] (see the twist hand-off below)."""
        p = PREFIX[side]
        M = self._forearm_to_hand(arm, H)
        forearm_rot = math.atan2(-M[0, 1], M[1, 1])
        # Twist hand-off: with a (nearly) straight elbow, shoulder_rot and forearm_rot spin
        # about the same line. If the forearm would pass its limit, give the excess to the shoulder.
        overflow = forearm_rot - self._clip(p + "forearm_rot", forearm_rot)
        if overflow and arm["elbow"] < 0.35:
            arm["shoulder_rot"] = self._clip(p + "shoulder_rot", arm["shoulder_rot"] + overflow)
            self.prev[side]["shoulder_rot"] = arm["shoulder_rot"]
            M = self._forearm_to_hand(arm, H)
            forearm_rot = math.atan2(-M[0, 1], M[1, 1])
        wrist_flex = math.asin(clamp(M[2, 1], -1.0, 1.0))
        wrist_dev = -math.atan2(-M[2, 0], M[2, 2])
        return {
            "forearm_rot": self._clip(p + "forearm_rot", forearm_rot),
            "wrist_flex": self._clip(p + "wrist_flex", wrist_flex),
            "wrist_dev": self._clip(p + "wrist_dev", wrist_dev),
        }

    # -- fingers ---------------------------------------------------------------
    def finger_angles(self, side: str, hand_world: np.ndarray, T: np.ndarray, H: np.ndarray) -> dict[str, float]:
        """Returns PREFIXED names (fingers are calibrated per side)."""
        p, h = PREFIX[side], hand_world
        to_palm = H.T @ T                                   # camera axes -> palm frame
        raw = {}
        for name, (mcp, pip, dip, tip) in FINGER_LANDMARKS.items():
            seg1, seg2, seg3 = h[pip] - h[mcp], h[dip] - h[pip], h[tip] - h[dip]
            s = _unit(to_palm @ seg1)                       # first segment seen from the palm
            knuckle = math.asin(clamp(s[1], -1.0, 1.0))   # bend toward the palm (+y)
            raw[p + name] = (knuckle + angle_between(seg1, seg2) + angle_between(seg2, seg3)) / FINGER_COUPLING_SUM
            if name in SPREAD_FINGERS:
                spread = math.atan2(s[0], -s[2])           # sideways, toward the thumb (+x)
                fade = clamp((math.cos(knuckle) - 0.3) / 0.4, 0.0, 1.0)
                raw[p + name + "_spread"] = spread * fade
        # Thumb: landmarks 1 (CMC), 2 (MCP), 3 (IP), 4 (tip)
        t1, t2, t3 = h[2] - h[1], h[3] - h[2], h[4] - h[3]
        raw[p + "thumb"] = (angle_between(t1, t2) + angle_between(t2, t3)) / THUMB_COUPLING_SUM
        palm_width = np.linalg.norm(h[INDEX[0]] - h[PINKY[0]]) + 1e-9
        reach = np.linalg.norm(h[4] - h[PINKY[0]]) / palm_width     # ~2+ open, ~1 thumb across palm
        raw[p + "thumb_opp"] = float(np.interp(reach, [1.0, 2.0], [1.2, 0.0]))

        self.raw_hand.update(raw)
        out = {}
        for name, value in raw.items():
            if self.calibration is not None and not name.endswith("_spread"):
                # your open hand -> 0, your fist -> robot's max
                value = self.calibration.remap(name, value, self.limits.get(name, (0.0, 1.57))[1])
            out[name] = self._clip(name, value)
        return out

    # -- head ------------------------------------------------------------------
    def head_angles(self, pose_world: np.ndarray, T: np.ndarray) -> dict[str, float]:
        ear_mid = 0.5 * (pose_world[L_EAR] + pose_world[R_EAR])
        left = _unit(T @ (pose_world[L_EAR] - pose_world[R_EAR]))
        fwd = T @ (pose_world[NOSE] - ear_mid)
        fwd = _unit(fwd - np.dot(fwd, left) * left)
        up = cross(fwd, left)
        M = np.column_stack([fwd, left, up])               # head frame in the torso frame
        raw = {
            "neck_yaw": math.atan2(M[1, 0], M[0, 0]),
            "neck_pitch": math.asin(clamp(-M[2, 0], -1.0, 1.0)),
            "neck_roll": math.atan2(M[2, 1], M[2, 2]),
        }
        self.raw_head = dict(raw)
        neutral = DEFAULT_HEAD_NEUTRAL
        if self.calibration is not None and getattr(self.calibration, "head_neutral", None):
            neutral = self.calibration.head_neutral
        return {k: self._clip(k, v - neutral.get(k, 0.0)) for k, v in raw.items()}

    # -- everything --------------------------------------------------------------
    def __call__(self, res: TrackingResult) -> dict[str, float]:
        """Joint targets (prefixed actuator names) for whatever is visible this frame."""
        self.raw_hand, self.raw_head = {}, {}     # only what is visible THIS frame
        if res.pose_world is None:
            return {}
        T = torso_frame(res.pose_world, res.pose_visibility)
        targets: dict[str, float] = {}
        for side in self.sides:
            if not res.arm_visible(side):
                continue
            Ts = T if side == "right" else MIRROR @ T     # left arm: mirror, then right-arm math
            arm = self.arm_angles(side, res.pose_world, Ts)
            hand = res.hand(side) if self.hands else None
            if hand is not None:
                H = self.hand_frame(hand.world, Ts)
                arm.update(self.wrist_angles(side, arm, H))
                targets.update(self.finger_angles(side, hand.world, Ts, H))
            targets.update({PREFIX[side] + k: v for k, v in arm.items()})
        if self.head and res.head_visible:
            targets.update(self.head_angles(res.pose_world, T))
        return targets
