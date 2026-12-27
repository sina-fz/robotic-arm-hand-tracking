"""Spatial copying - put the robot's hands WHERE yours are, not just bend its joints like yours.

retarget.py copies joint angles. That looks right for gestures, but small angle errors add up
along the arm and the robot's body isn't shaped like yours, so your hand on your head became its
hand in the air. Here the hand POSITION comes first and the arm is solved to reach it.

What one webcam can and can't measure (checked on ~500 HaGRID pictures, see PLAN.md Phase 8)
  * sideways and up/down: good, straight from the picture. The face gives the scale: it is
    about 14 cm wide on everybody, so its size in pixels says how far away you are.
  * toward/away from the camera: poor. MediaPipe's body model says "26 cm in front of the
    shoulders" for nearly every raised hand, even a finger ON the lips. How big the hand looks
    is a real measurement, but only good to ~12% of the distance (8 cm at a desk).
So depth is only used for coarse decisions, and contact is worked out from the picture.

Step by step, for each hand
  1. MEASURE  palm position relative to your shoulders, in metres (BodyView).
  2. FREE     map it to the robot: same place relative to the shoulders, and stretched
              downward/forward so its table fits inside what YOUR camera can see (ReachMap).
  3. TOUCH    if your hand covers or borders your head and isn't clearly in front of it, slide
              the robot's hand to the same spot on ITS head until the first finger or the palm
              touches the surface. Blends in and out smoothly, no mode switch.
  4. SOLVE    two-bone arm: shoulder and wrist fixed, your elbow decides which way the robot's
              elbow points. Then retarget.py's own formulas turn that into joint angles.

Everything is done in the "side frame": x forward, y toward the body's midline is +, z up, as if
every arm were the right one. The left arm is the same math on mirrored input.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from armsim.filters import OneEuro
from armsim.retarget import FINGER_LANDMARKS, MIRROR, PREFIX, Retargeter, _unit, clamp, rot_x, rot_y, rot_z, torso_frame
from armsim.tracking import ARM_IDS, L_EAR, L_SHOULDER, R_EAR, R_SHOULDER, HandData, TrackingResult, cross

# -- you ---------------------------------------------------------------------------------
CAMERA_FOV = math.radians(68)      # typical laptop webcam, side to side. Only affects distances, not directions
FACE_WIDTH = 0.140                 # cheek to cheek (face landmarks 234-454)
PALM_SIZE = 0.079                  # mean of wrist-index, wrist-middle, wrist-pinky, index-pinky knuckles
PALM_POINTS = [0, 5, 9, 13, 17]
FACE_AHEAD = 0.05                  # cheeks are this far in front of the shoulder joints
YOUR_HEAD = np.array([0.095, 0.078, 0.115])     # half depth, half width, half height
YOUR_SHOULDER = 0.16               # half the shoulder width
USUAL_REACH = 0.24                 # where a raised hand usually is, in front of the shoulders
CLOSE_ENOUGH, FAR_OFF = 0.08, 0.14  # a hand over your face counts as touching if it seems closer than this
HIDDEN = 0.35                      # metres of depth error it takes to believe a finger is behind the middle of the head
CARRY = 1.0                        # seconds to keep using the last seen hand while only the wrist is tracked (no limit on the head)
TOUCH_EASE = 0.08                  # seconds to ease onto / off the head
LEAN_OK = math.radians(15)
BEHIND = -0.05                     # a palm can be this far behind the shoulders (hand at the back of the head)
DEPTH_TRUST = 0.7                  # how much to believe the size of the hand over USUAL_REACH

# -- the robot (models/build_model.py, right arm) --------------------------------------------
UPPER, FORE = 0.30, 0.27
SHOULDER = np.array([0.0, -0.22, 1.42])
NECK = np.array([0.0, 0.0, 1.50])
HEAD_CENTRE = np.array([0.0, 0.0, 0.138])       # above the neck joint
ROBOT_HEAD = np.array([0.093, 0.081, 0.105])
PALM = np.array([0.0, 0.0155, -0.055])          # middle of the palm pad, in the hand's frame
SKIN = 0.008                                    # finger thickness kept outside the head
ROBOT_HALF = ROBOT_HEAD + SKIN
TABLE_TOP, TABLE_EDGE_X = 1.04, 0.20
FINGER_BASE = {"index": (0.03, -0.095, (0.042, 0.026, 0.020)), "middle": (0.01, -0.097, (0.046, 0.029, 0.021)),
               "ring": (-0.01, -0.095, (0.043, 0.027, 0.020)), "pinky": (-0.03, -0.090, (0.033, 0.020, 0.018))}
TIPS = ("thumb", "index", "middle", "ring", "pinky")
TIP_LANDMARKS = (4, 8, 12, 16, 20)
# Joint angles where the robot's thumb and index pads meet.
PINCH = {"index": 1.05, "index_spread": 0.35, "thumb": 0.50, "thumb_opp": 0.94}

# How open and closed fingers look to MediaPipe (medians over ~200 pictures of open palms, fists and
# half-hidden closed fingers): (curl open, curl closed, tip-to-wrist open, tip-to-wrist closed)
FINGER_RANGE = {"index": (0.33, 1.10, 1.95, 1.10), "middle": (0.27, 1.20, 2.08, 1.02),
                "ring": (0.24, 1.15, 1.95, 0.90), "pinky": (0.25, 1.12, 1.66, 0.88)}
THUMB_RANGE = {"thumb": (0.35, 0.85, 1.0), "thumb_opp": (0.15, 1.0, 1.2)}   # raw open, raw closed, robot closed


SWINGS = np.radians([-100, -80, -60, -40, -20, 0, 20, 40, 60, 80, 100])     # elbow positions to try


SHORTEST = math.sqrt(UPPER ** 2 + FORE ** 2 - 2 * UPPER * FORE * math.cos(math.pi - 2.48))   # elbow fully bent


def _turn(axis: int, t: np.ndarray) -> np.ndarray:
    """rot_x / rot_y / rot_z for a whole array of angles: (n, 3, 3)."""
    R = np.zeros((len(t), 3, 3))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    R[:, axis, axis] = 1.0
    R[:, i, i] = R[:, j, j] = np.cos(t)
    R[:, j, i] = np.sin(t)
    R[:, i, j] = -R[:, j, i]
    return R


def hand_size(w: np.ndarray) -> float:
    """Average of four palm bones: doesn't change when fingers bend."""
    d = w[[0, 0, 0, 5]] - w[[5, 9, 17, 17]]
    return float(np.sqrt((d * d).sum(1)).mean()) + 1e-9


def ramp(x: float, a: float, b: float) -> float:
    """Smooth 0 -> 1 as x goes from a to b (a > b gives a falling ramp)."""
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


class Slow:
    """Low-pass with a fixed time constant, for things that hardly change (distance, camera view)."""

    def __init__(self, seconds: float):
        self.tau, self.x, self.t = seconds, None, None

    def __call__(self, x: float, t: float) -> float:
        if self.x is None:
            self.x = x
        else:
            self.x += (1 - math.exp(-max(t - self.t, 0.0) / self.tau)) * (x - self.x)
        self.t = t
        return self.x


def body_frame(res: TrackingResult) -> np.ndarray:
    """torso_frame, but only half of any lean beyond 15 degrees counts. In real pictures the body model
    often leans 30-50 degrees while the face shows about half of that, and believing all of it puts a
    raised hand behind the shoulders."""
    T = torso_frame(res.pose_world, res.pose_visibility)
    up, camera_up = T[2], np.array([0.0, -1.0, 0.0])
    lean = math.acos(clamp(float(up @ camera_up), -1.0, 1.0))
    if lean <= LEAN_OK:
        return T
    side = _unit(up - (up @ camera_up) * camera_up)
    lean = LEAN_OK + 0.5 * (lean - LEAN_OK)
    up = math.cos(lean) * camera_up + math.sin(lean) * side
    left = _unit(T[1] - (T[1] @ up) * up)
    return np.array([cross(left, up), left, up])


# ---------------------------------------------------------------------------
# 1. measure
# ---------------------------------------------------------------------------
@dataclass
class Touch:
    amount: float             # 0 = hand is free, 1 = on the head
    stop: float               # palm's distance in front of the head's middle when it touches
    where: np.ndarray         # palm + 5 fingertips: in front (+1), behind (-1) or beside (0) the head
    weights: np.ndarray       # which of them does the touching
    spots: np.ndarray         # (6, 2) the same places on the robot's head: left, up (metres)


@dataclass
class HandView:
    palm: np.ndarray          # palm centre from the middle of the shoulders: ahead, left, up (metres)
    tips: np.ndarray | None   # (5, 3) fingertips from the palm centre, same axes
    on_head: np.ndarray       # (6, 2) palm + fingertips over the head: left, up in half-heads (inside = < 1)
    in_view: bool             # False if the palm is (nearly) out of the picture


class BodyView:
    """Turns one TrackingResult into metres. Keeps slow averages of scale and camera view."""

    def __init__(self):
        self.scale, self.bottom = Slow(0.6), Slow(2.0)
        self.depth = {s: OneEuro(0.8, 3.0) for s in ("right", "left")}
        self.distance: float | None = None     # camera to your shoulders
        self.lowest = -0.3                     # lowest palm height the camera can still see, from the shoulders
        self.shoulder_row = self.row_per_metre = 0.5       # to draw a height into the picture
        self.hands: dict[str, HandView] = {}
        # the last face seen, compared with the body model: scale, head's middle from the ears, half its size (metres)
        self.face_was = (1.0, np.array([0.0, -0.01]), YOUR_HEAD[1:])

    def update(self, res: TrackingResult, t: float, found: dict[str, HandData] | None = None) -> bool:
        """`found`: the hands to use, if not simply the ones in `res`."""
        found = res.hands if found is None else found
        p, vis = res.pose_image, res.pose_visibility
        if p is None or min(vis[L_SHOULDER], vis[R_SHOULDER]) < 0.5:
            self.hands = {}
            return False
        hands = {}          # swapped in at the end: the webcam window reads self.hands from another thread
        W, H = res.width, res.height
        f = 0.5 * W / math.tan(CAMERA_FOV / 2)
        px = p[:, :2] * [W, H]
        # metres per pixel at the face
        # Second opinion for when a hand hides the face: shoulders + ears, with the body model's size for them.
        face = res.face_image
        ids = [L_SHOULDER, R_SHOULDER, L_EAR, R_EAR]
        a, b = px[ids] - px[ids].mean(0), (res.pose_world[ids] - res.pose_world[ids].mean(0))[:, :2]
        m_body = np.linalg.norm(b) / (np.linalg.norm(a) + 1e-9)
        ears = 0.5 * (px[L_EAR] + px[R_EAR])
        m = m_body * self.face_was[0]
        if face is not None:
            m = FACE_WIDTH / (np.linalg.norm((face[234] - face[454]) * [W, H, W]) + 1e-9)
        m = math.exp(self.scale(math.log(m), t))
        z_face = f * m
        z_body = z_face + FACE_AHEAD
        self.distance = z_body
        mid = 0.5 * (px[L_SHOULDER] + px[R_SHOULDER])
        shoulders = np.array([(mid[0] - W / 2) * z_body / f, (mid[1] - H / 2) * z_body / f, z_body])
        reach_z = z_body - USUAL_REACH
        self.lowest = self.bottom(shoulders[1] - 0.5 * H * reach_z / f, t)

        self.shoulder_row = shoulders[1] * f / reach_z / H + 0.5
        self.row_per_metre = f / reach_z / H

        # your head in the picture: centre and half sizes in pixels
        if face is not None:
            fpx = face[:, :2] * [W, H]
            top, chin = fpx[10, 1] - 0.045 / m, fpx[152, 1]
            head, half = np.array([0.5 * (fpx[234, 0] + fpx[454, 0]), 0.5 * (top + chin)]), np.array([YOUR_HEAD[1] / m, 0.5 * (chin - top)])
            self.face_was = (m / m_body, (head - ears) * m, half * m)
        else:
            head, half = ears + self.face_was[1] / m, self.face_was[2] / m
        half = np.maximum(half, 1.0)

        T = body_frame(res)
        for side in ("right", "left"):
            wrist = ARM_IDS[side][2]
            hand = found.get(side)
            if hand is not None:
                ip = hand.image[:, :2] * [W, H]
                w = hand.world
                w = w * (PALM_SIZE / hand_size(w))        # bones don't change length, MediaPipe's do
                ahead = z_body - self._distance_of(ip[PALM_POINTS], w[PALM_POINTS], W, H, f)
                ahead = USUAL_REACH + DEPTH_TRUST * (ahead - USUAL_REACH)
                # middle of the knuckles and wrist -> middle of the palm's skin
                down = _unit(0.5 * (w[5] + w[17]) - w[0])
                normal = _unit(cross(-down, w[5] - w[17])) * (1 if side == "right" else -1)
                shift = 0.0145 * normal - 0.020 * down
                centre = ip[PALM_POINTS].mean(0) + shift[:2] * f / max(z_body - ahead, 0.12)
                spots = ip[list(TIP_LANDMARKS)]
                tips = (w[list(TIP_LANDMARKS)] - w[PALM_POINTS].mean(0) - shift) @ T.T
            elif vis[wrist] > 0.5:
                ahead = -(res.pose_world[wrist] - 0.5 * (res.pose_world[L_SHOULDER] + res.pose_world[R_SHOULDER]))[2]
                index, pinky = (20, 18) if side == "right" else (19, 17)
                centre = 0.5 * px[wrist] + 0.25 * (px[index] + px[pinky])
                spots, tips = np.repeat(centre[None], 5, 0), None
            else:
                continue
            ahead = self.depth[side](clamp(ahead, 0.02, 0.60), t)
            z = max(z_body - ahead, 0.12)
            cam = np.array([(centre[0] - W / 2) * z / f, (centre[1] - H / 2) * z / f, z]) - shoulders
            over = (np.vstack([centre, spots]) - head) / half * [1, -1]
            edge = 0.01
            inside = edge < centre[0] / W < 1 - edge and edge < centre[1] / H < 1 - edge
            palm = T @ cam
            palm[0] = max(palm[0], BEHIND)
            hands[side] = HandView(palm, tips, over, bool(inside))
        self.hands = hands
        return True

    def row_of(self, height: float) -> float:
        """Where in the picture (0 = top, 1 = bottom) a hand at this height above your shoulders is."""
        return self.shoulder_row - height * self.row_per_metre

    @staticmethod
    def _distance_of(ip: np.ndarray, w: np.ndarray, W: int, H: int, f: float) -> float:
        """How far away must these points (known size and orientation) be to look like this? Least squares."""
        A, b = np.zeros((2 * len(ip), 3)), np.zeros(2 * len(ip))
        for k, c in enumerate((W / 2, H / 2)):
            a = (ip[:, k] - c) / f
            A[k::2, k], A[k::2, 2] = 1.0, -a
            b[k::2] = a * w[:, 2] - w[:, k]
        t = np.linalg.solve(A.T @ A, A.T @ b)
        return float(t[2] + w[:, 2].mean())


# ---------------------------------------------------------------------------
# 2. your space -> robot space (side frame, from the middle of the shoulders)
# ---------------------------------------------------------------------------
class ReachMap:
    """Your space -> the robot's. At face height it is 1:1, so touching your head stays exact. Below
    that it stretches just enough that the lowest place your camera can see is the robot's table.
    (Sitting at a laptop, the picture ends around your shoulders: without this the table would be
    far outside it.) Sit back or tilt the screen forward and the stretch goes away by itself."""

    TABLE = -0.325         # palm height over the table for grabbing, from the robot's shoulders
    JOIN = 0.20            # 1:1 above this height (between chin and nose)
    MARGIN = 0.085         # keep the whole hand in the picture, not just the palm
    MAX_STRETCH = 2.6      # more would feel twitchy

    def __init__(self):
        self.stretch, self.table_in_view = 1.0, True

    def fit(self, lowest: float) -> None:
        room = self.JOIN - (lowest + self.MARGIN)          # how much height you have to work with
        need = (self.JOIN - self.TABLE) / max(room, 1e-3)
        self.stretch = clamp(need, 1.0, self.MAX_STRETCH)
        self.table_in_view = need < 2.5

    def table_height(self) -> float:
        """How high YOUR hand is when the robot's hand is at the table."""
        return self.JOIN + (self.TABLE - self.JOIN) / self.stretch

    def __call__(self, p: np.ndarray) -> np.ndarray:
        x, y, z = p
        up = z if z > self.JOIN else self.JOIN + (z - self.JOIN) * self.stretch
        low = ramp(up, -0.08, self.TABLE)
        ahead = x * (1.04 + 0.61 * low)          # a hand at the usual reach is over the row of objects
        # the robot is wider: stretch the part between the shoulders, so hands that meet still meet
        inner = min(max(y, -YOUR_SHOULDER), YOUR_SHOULDER)
        return np.array([ahead, inner * (-SHOULDER[1] / YOUR_SHOULDER) + (y - inner) * 1.04, up])


# ---------------------------------------------------------------------------
# robot geometry (right arm / side frame)
# ---------------------------------------------------------------------------
def hand_rotation(a: dict[str, float]) -> np.ndarray:
    return (rot_y(-a["shoulder_flex"]) @ rot_x(-a["shoulder_abd"]) @ rot_z(a["shoulder_rot"]) @ rot_y(-a["elbow"])
            @ rot_z(a.get("forearm_rot", 0.0)) @ rot_x(a.get("wrist_flex", 0.0)) @ rot_y(-a.get("wrist_dev", 0.0)))


def wrist_position(a: dict[str, float]) -> np.ndarray:
    upper = rot_y(-a["shoulder_flex"]) @ rot_x(-a["shoulder_abd"]) @ rot_z(a["shoulder_rot"])
    return SHOULDER + upper @ np.array([0, 0, -UPPER]) + upper @ rot_y(-a["elbow"]) @ np.array([0, 0, -FORE])


def robot_tips(q: dict[str, float]) -> np.ndarray:
    """(5, 3) fingertips in the hand's frame for unprefixed finger angles."""
    # every finger bends in one plane, so it is enough to add up its segments there
    c, aside, down, bend = q.get("thumb", 0.0), 0.0, 0.01, 0.0
    for g, length in ((1.0, 0.04), (0.9, 0.03), (0.7, 0.019)):
        bend += c * g
        aside += length * math.sin(bend)
        down += length * math.cos(bend)
    out = [np.array([0.04, 0.008, -0.02]) + rot_y(-0.785) @ rot_x(q.get("thumb_opp", 0.0)) @ np.array([-aside, 0.0, -down])]
    for name in TIPS[1:]:
        x, z, lengths = FINGER_BASE[name]
        c, s, palmward, down, bend = q.get(name, 0.0), q.get(name + "_spread", 0.0), 0.0, 0.0, 0.0
        for g, length in zip((1.0, 1.0, 0.8), lengths):
            bend += c * g
            palmward += length * math.sin(bend)
            down += length * math.cos(bend)
        out.append((x + down * math.sin(s), palmward, z - down * math.cos(s)))
    return np.array(out)


def surface(over: np.ndarray, half_depth: float) -> np.ndarray:
    """How far the head's surface is in front of its middle, at these spots (0 = beside the head)."""
    return half_depth * np.sqrt(np.maximum(1 - (over * over).sum(1), 0.0))


def contact(points: np.ndarray, over: np.ndarray, half_depth: float, about: float):
    """Where along the line of sight does a hand touch the head?

    points: (n, 3) hand points from the palm, over: (n, 2) where they are over the head in half-heads,
    about: roughly how far the palm seems to be in front of the head's middle. A point over the head
    can be in front of it or hidden behind it (the thumb, with your palm on your ear), so every
    possible touch is tried and the closest to `about` wins. Behind the middle of the face is very
    unlikely (the tracker couldn't see it there), and so is the palm; a fingertip near the outline is
    normal: see HIDDEN.
    Returns the palm's distance, which side each point is on (+1 front, -1 behind, 0 beside the
    head) and how much each point is 'the one that touches' (sum 1)."""
    x, s = points[:, 0], surface(over / 0.8, half_depth)        # 0.8: near the outline it counts as beside
    on = s > 0
    if on.any():
        tries = np.concatenate([s[on] - x[on], -s[on] - x[on]])
        at = tries[:, None] + x[None, on]
        fits = (np.abs(at) >= s[on] - 1e-6).all(1)
        unlikely = 0.02 + HIDDEN * (s[on] / half_depth) ** 2
        if on[0]:
            unlikely[0] = HIDDEN                                # points[0] is the palm itself
        hidden = ((at < 0) * unlikely).sum(1)
        cost = np.abs(tries - about) + hidden + np.where(fits, 0.0, np.inf)
        stop = float(tries[np.argmin(cost)])
    else:
        r = np.sqrt((over ** 2).sum(1))                         # beside or above the head: some finger or
        near = r < max(r.min() + 0.05, 1.15)                    # the palm is about level with its middle
        tries = np.clip(about + x[near], -0.02, 0.05) - x[near]
        stop = float(tries[np.argmin(np.abs(tries - about))])
    where = np.where(on, np.sign(stop + x), 0.0)
    slack = np.where(on, np.abs(np.abs(stop + x) - s), 0.4 * np.abs(stop + x))
    beside = np.maximum(np.sqrt((over * over).sum(1)) - 1, 0) * 0.09
    w = np.exp(-beside / 0.02 - slack / 0.012)
    return stop, where, w / (w.sum() + 1e-12)


# ---------------------------------------------------------------------------
class SpatialRetargeter(Retargeter):
    """Drop-in replacement for Retargeter that copies positions."""

    def __init__(self, *args, table: bool = True, **kw):
        super().__init__(*args, **kw)
        self.view, self.map, self.table = BodyView(), ReachMap(), table
        self.touch = {"right": 0.0, "left": 0.0}            # 0 = free, 1 = hand on the head
        self.last: dict[str, dict[str, float]] = {s: {} for s in ("right", "left")}
        self.swing = {"right": 0.0, "left": 0.0}
        self.pull: dict[str, np.ndarray | None] = {"right": None, "left": None}   # shift toward the head
        self.new_pull, self.ease, self.before = np.zeros(3), 1.0, None
        self.neck = {"neck_yaw": 0.0, "neck_pitch": 0.0, "neck_roll": 0.0}
        self.seen: dict[str, tuple] = {}    # last tracked hand: time, HandData, wrist in the picture
        self.fingers: dict[str, dict[str, float]] = {"right": {}, "left": {}}
        self.now: float | None = None       # set this to replay recordings at their own speed

    # -- fingers -------------------------------------------------------------
    def finger_angles(self, side, hand_world, T, H):
        out, p, h = super().finger_angles(side, hand_world, T, H), PREFIX[side], hand_world
        size = hand_size(h)
        cal = self.calibration.finger_open if self.calibration is not None else {}
        closed = {}
        for name, (c0, c1, d0, d1) in FINGER_RANGE.items():
            top = self.limits.get(p + name, (0.0, 1.57))[1]
            if p + name not in cal:      # not calibrated: use how open and closed hands usually look
                by_curl = (self.raw_hand[p + name] - c0) / (c1 - c0)
                by_tip = (d0 - math.dist(h[FINGER_LANDMARKS[name][3]], h[0]) / size) / (d0 - d1)
                out[p + name] = top * clamp(0.5 * (clamp(by_curl, 0, 1.1) + clamp(by_tip, 0, 1.1)), 0, 1)
            closed[name] = out[p + name] / top
        for name, (r0, r1, top) in THUMB_RANGE.items():
            if p + name not in cal:
                out[p + name] = self._clip(p + name, (self.raw_hand[p + name] - r0) / (r1 - r0) * top)
        # pinch: thumb and index tips together, index bent but not a fist -> make the robot's tips meet
        gap = math.dist(h[4], h[8]) / size
        w = ramp(gap, 0.85, 0.50) * ramp(closed["index"], 0.12, 0.30) * ramp(closed["index"], 0.95, 0.80)
        for name, q in PINCH.items():
            out[p + name] = self._clip(p + name, (1 - w) * out.get(p + name, 0.0) + w * q)
        return out

    # -- arm -----------------------------------------------------------------
    def choose_elbow(self, side: str, wrist: np.ndarray, hint: np.ndarray, H: np.ndarray) -> float:
        """How far to swing the elbow around the shoulder-wrist line, away from where yours points,
        so that the wrist doesn't hit its limits and the hand can keep its direction.
        Same formulas as retarget.py, for all SWINGS at once (one by one took 30 ms)."""
        p = PREFIX[side]
        lim = {k: self.limits.get(p + k, (-9.0, 9.0)) for k in
               ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow", "forearm_rot", "wrist_flex", "wrist_dev")}
        elbow, r, axis = self._elbows(wrist, hint, SWINGS)
        d = elbow / UPPER
        flex = np.arctan2(d[:, 0], -d[:, 2])
        flex = np.clip(np.where(flex < -math.pi / 2, flex + 2 * math.pi, flex), *lim["shoulder_flex"])
        abd = np.clip(np.arcsin(np.clip(-d[:, 1], -1, 1)), *lim["shoulder_abd"])
        upper = _turn(1, -flex) @ _turn(0, -abd)
        fore = np.einsum("nji,nj->ni", upper, (r * axis - elbow) / FORE)
        bend = np.clip(np.arctan2(np.hypot(fore[:, 0], fore[:, 1]), -fore[:, 2]), *lim["elbow"])
        rot = np.clip(np.arctan2(fore[:, 1], fore[:, 0]), *lim["shoulder_rot"])
        upper = upper @ _turn(2, rot)
        lower = upper @ _turn(1, -bend)
        M = np.einsum("nji,jk->nik", lower, H)
        twist = np.clip(np.arctan2(-M[:, 0, 1], M[:, 1, 1]), *lim["forearm_rot"])
        nod = np.clip(np.arcsin(np.clip(M[:, 2, 1], -1, 1)), *lim["wrist_flex"])
        tilt = np.clip(-np.arctan2(-M[:, 2, 0], M[:, 2, 2]), *lim["wrist_dev"])
        hand = lower @ _turn(2, twist) @ _turn(0, nod) @ _turn(1, -tilt)
        turned = np.arccos(np.clip((np.einsum("nij,ij->n", hand, H) - 1) / 2, -1, 1))
        miss = np.linalg.norm(-UPPER * upper[:, :, 2] - FORE * lower[:, :, 2] - r * axis, axis=1)
        cost = 0.35 * SWINGS ** 2 + 0.25 * (SWINGS - self.swing[side]) ** 2 + turned ** 2 + (miss / 0.05) ** 2
        w = np.exp(-(cost - cost.min()) / 0.05)         # average of the good ones: no sudden switches
        return float((w * SWINGS).sum() / w.sum())

    @staticmethod
    def _elbows(wrist: np.ndarray, hint: np.ndarray, swings) -> tuple[np.ndarray, float, np.ndarray]:
        """Elbow positions from the shoulder for a wrist position: (n, 3), plus the reach and its direction."""
        to = wrist - SHOULDER
        far = math.sqrt(to @ to)
        axis = to / (far + 1e-9)
        r = min(max(far, SHORTEST), 0.998 * (UPPER + FORE))
        along = (UPPER ** 2 - FORE ** 2 + r * r) / (2 * r)
        out = hint - (hint @ axis) * axis
        if out @ out < 1e-6:
            out = np.array([-1.0, 0, 0]) + axis[0] * axis
        out = out / math.sqrt(out @ out)
        swings = np.atleast_1d(swings)[:, None]
        round_ = np.cos(swings) * out + np.sin(swings) * cross(axis, out)
        return along * axis + math.sqrt(max(UPPER ** 2 - along ** 2, 0.0)) * round_, r, axis

    def solve_arm(self, side: str, wrist: np.ndarray, hint: np.ndarray, swing: float = 0.0) -> dict[str, float]:
        """Joint angles that put the wrist at `wrist`, elbow pointing toward `hint`, swung by `swing`."""
        elbow, r, axis = self._elbows(wrist, hint, swing)
        return self.arm_from_bones(side, elbow[0], r * axis - elbow[0])

    def __call__(self, res: TrackingResult) -> dict[str, float]:
        self.raw_hand, self.raw_head = {}, {}
        t = time.perf_counter() if self.now is None else self.now
        if res.pose_world is None:
            return {}
        found = self._carry(res, t)
        if not self.view.update(res, t, found):
            return {}
        self.map.fit(self.view.lowest if self.table else -1.0)
        self.ease = 1.0 if self.before is None else 1 - math.exp(-max(t - self.before, 0.0) / TOUCH_EASE)
        self.before = t
        T = body_frame(res)
        targets: dict[str, float] = {}
        if self.head and res.head_visible:
            self.neck = self.head_angles(res.pose_world, T)
            targets.update(self.neck)
        self._share_depth()
        for side in self.sides:
            targets.update(self._side(side, res, T, found.get(side)))
        return targets

    def _carry(self, res: TrackingResult, t: float) -> dict[str, HandData]:
        """The hand model often loses a hand for a frame or two while the body model still has the wrist.
        Then the last hand moves along with the wrist, so nothing jumps and nothing freezes. A hand on the
        head is carried for as long as the wrist is seen: the head often hides part of it for seconds."""
        found = dict(res.hands)
        for side in ("right", "left"):
            i = ARM_IDS[side][2]
            wrist = res.pose_image[i, :2]
            if side in found:
                self.seen[side] = (t, found[side], wrist.copy())
            elif side in self.seen and res.pose_visibility[i] > 0.5 and (t - self.seen[side][0] < CARRY or self.touch[side] > 0.5):
                _, hand, was = self.seen[side]
                image = hand.image.copy()
                image[:, :2] += wrist - was
                found[side] = HandData(image=image, world=hand.world)
        return found

    def _share_depth(self) -> None:
        """Hands that meet in the picture are at the same depth."""
        a, b = self.view.hands.get("right"), self.view.hands.get("left")
        if a is not None and b is not None:
            w = ramp(float(np.linalg.norm(a.palm[1:] - b.palm[1:])), 0.26, 0.13)
            mean = 0.5 * (a.palm[0] + b.palm[0])
            a.palm[0], b.palm[0] = (x + w * (mean - x) for x in (a.palm[0], b.palm[0]))

    def _side(self, side: str, res: TrackingResult, T: np.ndarray, hand: HandData | None) -> dict[str, float]:
        p, Ts = PREFIX[side], T if side == "right" else MIRROR @ T
        hand = hand if self.hands else None
        H, out, q = None, {}, self.fingers[side]
        if hand is not None:            # fingers only need the hand, not the arm
            H = self.hand_frame(hand.world, Ts)
            out = self.finger_angles(side, hand.world, Ts, H)
            q = self.fingers[side] = {k[2:]: v for k, v in out.items()}
        seen = self.view.hands.get(side)
        if seen is None or not seen.in_view:
            self.touch[side], self.pull[side] = 0.0, None
            return out                  # arm holds its last pose
        flip = 1.0 if side == "right" else -1.0
        mirror = np.array([1.0, flip, 1.0])
        sh, el, _ = ARM_IDS[side]
        hint = _unit(Ts @ (res.pose_world[el] - res.pose_world[sh]))
        trust = ramp(float(res.pose_visibility[el]), 0.2, 0.6)
        hint = trust * hint + (1.2 - trust) * np.array([0.25, -0.55, -0.75])   # hidden elbow: down, out, a bit ahead

        last = self.last[side]
        R = H if H is not None else (hand_rotation(last) if last else np.eye(3))
        tips = robot_tips(q)
        free = self.map(seen.palm * mirror) + [0.0, 0.0, SHOULDER[2]]
        touch, centre = self._touching(side, seen, mirror), self._head_centre(flip)
        arm = dict(last)
        if H is not None:
            palm = self._place(side, touch, free, H, tips, centre)
            self.swing[side] = self.choose_elbow(side, palm - H @ PALM, hint, H)
        for _ in range(2):              # wrist limits can turn the hand: re-aim with the hand as it really is
            palm = self._place(side, touch, free, R, tips, centre)
            arm = self.solve_arm(side, palm - R @ PALM, hint, self.swing[side])
            if H is not None:
                arm.update(self.wrist_angles(side, arm, H))
            else:
                arm.update({k: last.get(k, 0.0) for k in ("forearm_rot", "wrist_flex", "wrist_dev")})
            R = hand_rotation(arm)
        self.last[side], self.pull[side] = arm, self.new_pull
        if H is None:
            arm = {k: v for k, v in arm.items() if k in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow")}
        out.update({p + k: v for k, v in arm.items()})
        return out

    # -- where the palm should go --------------------------------------------------
    def _head_centre(self, flip: float) -> np.ndarray:
        n = self.neck
        c = NECK + rot_z(n["neck_yaw"]) @ rot_y(n["neck_pitch"]) @ rot_x(n["neck_roll"]) @ HEAD_CENTRE
        return c * [1.0, flip, 1.0]

    def _touching(self, side: str, seen: HandView, mirror: np.ndarray) -> Touch:
        """Is your hand on your head, and which part of it?"""
        over = seen.on_head * [mirror[1], 1.0]
        yours = np.vstack([np.zeros(3), seen.tips * mirror]) if seen.tips is not None else np.zeros((6, 3))
        # roughly how far the palm is in front of the middle of your head. The usual reach that was mixed
        # in is wrong for a hand at the head: swap it for 'close to the head'.
        about = seen.palm[0] - (1 - DEPTH_TRUST) * (USUAL_REACH - 0.07) - (FACE_AHEAD - 0.02)
        stop, where, weights = contact(yours, over, YOUR_HEAD[0], about)
        r = np.hypot(over[:, 0], over[:, 1])
        beside = max(float(r.min()) - 1, 0.0) * 0.09
        sticky = 0.015 * self.touch[side]                             # harder to let go than to grab: no flicker
        amount = ramp(beside, 0.055 + sticky, 0.015 + sticky) * ramp(about - stop, FAR_OFF + sticky, CLOSE_ENOUGH + sticky)
        self.touch[side] = amount
        grow = np.where(r > 1, (1 + (r - 1) * YOUR_HEAD[1] / ROBOT_HALF[1]) / np.maximum(r, 1e-9), 1.0)
        return Touch(amount, stop, where, weights, over * grow[:, None] * ROBOT_HALF[1:])

    def _place(self, side: str, touch: Touch, free: np.ndarray, R: np.ndarray, tips: np.ndarray, centre: np.ndarray) -> np.ndarray:
        mine = np.vstack([np.zeros(3), (tips - PALM) @ R.T])          # robot: palm + tips from the palm centre
        pull = np.zeros(3)
        if touch.amount > 0:
            # same spot on the robot's head, for the part of the hand that touches
            where, stop = touch.where, touch.stop
            yz = touch.weights @ (touch.spots - mine[:, 1:])
            s = surface((yz + mine[:, 1:]) / ROBOT_HALF[1:], ROBOT_HALF[0])
            front = max((s - mine[:, 0])[where > 0], default=-1.0)    # the palm must be at least this far ahead ...
            behind = min((-s - mine[:, 0])[where < 0], default=1.0)   # ... and at most this far
            ahead = min(max(stop, front), behind) if front <= behind else 0.5 * (front + behind)
            if where.any():                                           # and really touch, not just come close
                ahead = front if stop - front <= behind - stop else behind
            on = self._outside(centre + [ahead, yz[0], yz[1]], mine, centre)
            pull = touch.amount * (on - free)
        # Only the pull toward the head is eased; your own movement goes straight through.
        if self.pull[side] is not None:
            pull = self.pull[side] + self.ease * (pull - self.pull[side])
        self.new_pull = pull
        palm = self._outside(free + pull, mine, centre)
        # -- never through the table
        if self.table and palm[0] > TABLE_EDGE_X - 0.05:
            palm = palm + [0, 0, max(float((TABLE_TOP + 0.012 - (palm + mine)[:, 2]).max()), 0.0)]
        return palm

    @staticmethod
    def _outside(palm: np.ndarray, mine: np.ndarray, centre: np.ndarray) -> np.ndarray:
        """Move the hand straight out of the head if any part of it is inside."""
        for _ in range(3):
            rel = palm + mine - centre
            k = rel / ROBOT_HALF
            k = (k * k).sum(1)
            i = int(k.argmin())
            if k[i] >= 1:
                break
            palm = palm + rel[i] * (1 / max(math.sqrt(k[i]), 0.05) - 1)
        return palm


# ---------------------------------------------------------------------------
# measuring the simulated robot (for the checks and diagnose.py)
# ---------------------------------------------------------------------------
def hand_in_room(data, p: str = "r_") -> np.ndarray:
    """(6, 3): palm centre + 5 fingertips of the simulated robot. `data` is a MuJoCo MjData."""
    def at(body, off):
        b = data.body(p + body)
        return b.xpos + b.xmat.reshape(3, 3) @ np.asarray(off, float)
    side = 1 if p == "r_" else -1
    return np.array([at("hand", PALM * [1, side, 1]), at("thumb_3", (0, 0, -0.019))]
                    + [at(f + "_3", (0, 0, -FINGER_BASE[f][2][2])) for f in TIPS[1:]])


def head_gap(data, points: np.ndarray) -> np.ndarray:
    """Distance from points to the surface of the simulated robot's head (negative = inside)."""
    b = data.body("head")
    rel = (points - b.xpos) @ b.xmat.reshape(3, 3) - HEAD_CENTRE
    return np.linalg.norm(rel, axis=1) * (1 - 1 / np.linalg.norm(rel / ROBOT_HEAD, axis=1))
