"""Track the user's body, BOTH arms and hands, and head from a webcam with MediaPipe.

Two interchangeable backends (pick with ArmTracker(backend=...)):

  * "holistic" (default) - ONE MediaPipe HolisticLandmarker model gives 33 body points,
    21 points for EACH hand and 478 face points. The hands are found inside regions
    predicted from the body, so "left hand" / "right hand" are always the correct
    anatomical sides. Measured on a laptop CPU: ~46 ms/frame at full 1280x720.
  * "split" - the original Phase 2 setup: PoseLandmarker + HandLandmarker (2 hands),
    each hand assigned to the side whose pose wrist is closest. ~68 ms/frame.

Important choices
  * The frame is fed to MediaPipe UN-mirrored, so 3D geometry keeps its real-world
    handedness. The window is mirrored only for display.
  * We keep image landmarks (0..1, for drawing) and WORLD landmarks (metres, for the
    angle math). Pose world: origin between the hips. Hand world: origin at the hand.
    Both use camera axes: +x image-right, +y down, +z away from the camera.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

ASSETS = Path(__file__).resolve().parent.parent / "assets"
SIDES = ("right", "left")

# Pose landmark indices (MediaPipe BlazePose topology)
NOSE = 0
L_EYE, R_EYE = 2, 5
L_EAR, R_EAR = 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
ARM_IDS = {  # side -> (shoulder, elbow, wrist)
    "right": (R_SHOULDER, R_ELBOW, R_WRIST),
    "left": (L_SHOULDER, L_ELBOW, L_WRIST),
}

# Hand landmark indices
WRIST = 0
THUMB = (1, 2, 3, 4)
INDEX = (5, 6, 7, 8)
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


@dataclass
class HandData:
    image: np.ndarray        # (21, 3)  0..1 image coords of the un-mirrored frame
    world: np.ndarray        # (21, 3)  metres, centred on the hand, camera axes


@dataclass
class TrackingResult:
    """Everything one webcam frame tells us. Missing parts are None / absent."""
    timestamp_ms: int
    pose_image: np.ndarray | None = None       # (33, 3)
    pose_world: np.ndarray | None = None       # (33, 3)
    pose_visibility: np.ndarray | None = None  # (33,)
    hands: dict[str, HandData] = field(default_factory=dict)   # "right"/"left" -> HandData
    face_image: np.ndarray | None = None       # (478, 3) when the backend provides it
    width: int = 1280                          # picture size in pixels (image coords are 0..1)
    height: int = 720

    def arm_visible(self, side: str = "right") -> bool:
        if self.pose_visibility is None:
            return False
        return bool(np.all(self.pose_visibility[list(ARM_IDS[side])] > 0.5))

    def hand(self, side: str = "right") -> HandData | None:
        return self.hands.get(side)

    @property
    def head_visible(self) -> bool:
        if self.pose_visibility is None:
            return False
        return bool(np.all(self.pose_visibility[[NOSE, L_EAR, R_EAR]] > 0.5))

    # -- backward-compatible shortcuts for the right side (Phase 2-4 code) -----
    @property
    def has_arm(self) -> bool:
        return self.arm_visible("right")

    @property
    def has_hand(self) -> bool:
        return "right" in self.hands

    @property
    def hand_world(self) -> np.ndarray | None:
        h = self.hands.get("right")
        return None if h is None else h.world

    @property
    def hand_image(self) -> np.ndarray | None:
        h = self.hands.get("right")
        return None if h is None else h.image


def _to_array(landmarks, with_visibility: bool = False):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)
    if not with_visibility:
        return pts
    vis = np.array([(lm.visibility if lm.visibility is not None else 1.0) for lm in landmarks])
    return pts, vis


def _model(name: str) -> str:
    p = ASSETS / name
    if not p.exists():
        raise FileNotFoundError(f"{name} missing - run: python scripts/download_models.py")
    return str(p)


class ArmTracker:
    """Runs MediaPipe on webcam frames (VIDEO mode, synchronous)."""

    def __init__(self, backend: str = "holistic", pose_model: str = "full", process_width: int | None = None):
        self.backend = backend
        # Holistic cost is the same at 640 or 1280 px wide (measured), so it gets the full frame
        # for the sharpest hands. The split backend gets shrunk to 640 px (keeps the full view).
        self.process_width = process_width if process_width is not None else (0 if backend == "holistic" else 640)
        self._last_ts = -1
        if backend == "holistic":
            self.holistic = vision.HolisticLandmarker.create_from_options(vision.HolisticLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=_model("holistic_landmarker.task")),
                running_mode=vision.RunningMode.VIDEO,
            ))
        elif backend == "split":
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=_model(f"pose_landmarker_{pose_model}.task")),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
            ))
            self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=_model("hand_landmarker.task")),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
            ))
        else:
            raise ValueError(f"unknown backend {backend!r} (use 'holistic' or 'split')")

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> TrackingResult:
        if timestamp_ms is None:
            timestamp_ms = int(time.perf_counter() * 1000)
        timestamp_ms = max(timestamp_ms, self._last_ts + 1)  # VIDEO mode needs strictly increasing time
        self._last_ts = timestamp_ms

        h, w = frame_bgr.shape[:2]
        if self.process_width and w > self.process_width:
            frame_bgr = cv2.resize(frame_bgr, (self.process_width, round(h * self.process_width / w)),
                                   interpolation=cv2.INTER_AREA)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        out = TrackingResult(timestamp_ms=timestamp_ms, width=w, height=h)
        if self.backend == "holistic":
            self._process_holistic(image, timestamp_ms, out)
        else:
            self._process_split(image, timestamp_ms, out)
        return out

    def _process_holistic(self, image, ts: int, out: TrackingResult) -> None:
        r = self.holistic.detect_for_video(image, ts)
        if r.pose_landmarks:
            out.pose_image, out.pose_visibility = _to_array(r.pose_landmarks, with_visibility=True)
            out.pose_world = _to_array(r.pose_world_landmarks)
        # Holistic labels hands anatomically (checked: "right" sits on pose landmark 16 = your right wrist).
        for side, img, world in (("right", r.right_hand_landmarks, r.right_hand_world_landmarks),
                                 ("left", r.left_hand_landmarks, r.left_hand_world_landmarks)):
            if img and world:
                out.hands[side] = HandData(_to_array(img), _to_array(world))
        if r.face_landmarks:
            out.face_image = _to_array(r.face_landmarks)

    def _process_split(self, image, ts: int, out: TrackingResult) -> None:
        pose_res = self.pose.detect_for_video(image, ts)
        if pose_res.pose_landmarks:
            out.pose_image, out.pose_visibility = _to_array(pose_res.pose_landmarks[0], with_visibility=True)
            out.pose_world = _to_array(pose_res.pose_world_landmarks[0])
        hand_res = self.hands.detect_for_video(image, ts)
        for i, lm in enumerate(hand_res.hand_landmarks):
            side = self._side_of_hand(lm, hand_res.handedness[i][0].category_name, out)
            if side and side not in out.hands:
                out.hands[side] = HandData(_to_array(lm), _to_array(hand_res.hand_world_landmarks[i]))

    @staticmethod
    def _side_of_hand(lm, label: str, out: TrackingResult) -> str | None:
        if out.pose_image is not None:
            w = np.array([lm[0].x, lm[0].y])
            d = {s: np.linalg.norm(w - out.pose_image[ARM_IDS[s][2], :2]) for s in SIDES}
            side = min(d, key=d.get)
            return side if d[side] < 0.15 else None
        # No body: MediaPipe labels assume a mirrored selfie image, so on our un-mirrored frame they swap.
        return {"Left": "right", "Right": "left"}.get(label)

    def close(self) -> None:
        for name in ("holistic", "pose", "hands"):
            task = getattr(self, name, None)
            if task is not None and hasattr(task, "close"):
                task.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------
def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a x b for two 3-vectors. np.cross does the same but is ~10x slower (it handles any shape)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def angle_between(u: np.ndarray, v: np.ndarray) -> float:
    """Angle in radians between two vectors."""
    # atan2(|u x v|, u.v) is exact for small angles, unlike arccos.
    return math.atan2(math.hypot(*cross(u, v)), float(np.dot(u, v)))


def elbow_angle(pose_world: np.ndarray, side: str = "right") -> float:
    """Elbow bend in radians: 0 = straight arm."""
    s, e, w = ARM_IDS[side]
    return angle_between(pose_world[e] - pose_world[s], pose_world[w] - pose_world[e])


def finger_curl(hand_world: np.ndarray, finger: tuple[int, int, int, int]) -> float:
    """Sum of bend angles along a finger (radians). ~0 = straight, larger = curled."""
    pts = [hand_world[WRIST]] + [hand_world[i] for i in finger]
    total = 0.0
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        total += angle_between(b - a, c - b)
    return total
