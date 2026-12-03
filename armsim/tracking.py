"""Phase 2: track the user's RIGHT arm and hand from a webcam with MediaPipe.

Two MediaPipe Tasks models run on every frame:
  * PoseLandmarker  -> 33 body points; we use right shoulder (12), elbow (14), wrist (16)
                       plus left shoulder / hips (11, 23, 24) to build a torso frame later.
  * HandLandmarker  -> 21 points per hand (wrist, 4 per finger).

Important choices
  * The frame is fed to MediaPipe UN-mirrored, so 3D geometry keeps its real-world
    handedness (a mirrored image would turn your right arm into a left arm in 3D).
    The window is mirrored only for display, so it feels like a mirror.
  * Which detected hand is "your right hand"? We pick the hand whose wrist is closest
    to the pose model's right wrist. That is robust even when the handedness label
    is confused (MediaPipe assumes selfie-mirrored input for its labels).
  * We keep both image landmarks (0..1, for drawing) and WORLD landmarks (metres,
    for the angle math in Phase 3).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

ASSETS = Path(__file__).resolve().parent.parent / "assets"

# Pose landmark indices (MediaPipe BlazePose topology)
L_SHOULDER, R_SHOULDER = 11, 12
R_ELBOW, R_WRIST = 14, 16
L_HIP, R_HIP = 23, 24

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
class TrackingResult:
    """Everything one webcam frame tells us about the right arm and hand.

    Arrays are None when that part was not detected.
    image coords: (x, y) in 0..1 of the un-mirrored frame, z relative depth.
    world coords: metres. Pose world is centred between the hips; hand world is
                  centred on the hand. Both use camera-aligned axes:
                  +x = image right, +y = down, +z = away from camera.
    """
    timestamp_ms: int
    pose_image: np.ndarray | None = None      # (33, 3)
    pose_world: np.ndarray | None = None      # (33, 3)
    pose_visibility: np.ndarray | None = None  # (33,)
    hand_image: np.ndarray | None = None      # (21, 3)
    hand_world: np.ndarray | None = None      # (21, 3)
    hand_score: float = 0.0
    hand_label: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def has_arm(self) -> bool:
        if self.pose_visibility is None:
            return False
        return bool(np.all(self.pose_visibility[[R_SHOULDER, R_ELBOW, R_WRIST]] > 0.5))

    @property
    def has_hand(self) -> bool:
        return self.hand_world is not None


def _to_array(landmarks, with_visibility: bool = False):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)
    if not with_visibility:
        return pts
    vis = np.array([(lm.visibility if lm.visibility is not None else 1.0) for lm in landmarks])
    return pts, vis


class ArmTracker:
    """Runs pose + hand landmarkers on webcam frames (VIDEO mode, synchronous)."""

    def __init__(self, pose_model: str = "full", max_hands: int = 2, process_width: int = 640):
        # Frames wider than this are shrunk (keeping the whole field of view) before tracking.
        # Landmarks come back as 0..1 fractions, so they still line up with the full-size frame.
        self.process_width = process_width
        pose_path = ASSETS / f"pose_landmarker_{pose_model}.task"
        hand_path = ASSETS / "hand_landmarker.task"
        for p in (pose_path, hand_path):
            if not p.exists():
                raise FileNotFoundError(f"{p.name} missing - run: python scripts/download_models.py")

        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(pose_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
        )
        # Track up to 2 hands so we can choose the right one even when the left is visible too.
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(hand_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
            )
        )
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> TrackingResult:
        if timestamp_ms is None:
            timestamp_ms = int(time.perf_counter() * 1000)
        timestamp_ms = max(timestamp_ms, self._last_ts + 1)  # VIDEO mode needs strictly increasing time
        self._last_ts = timestamp_ms

        h, w = frame_bgr.shape[:2]
        if self.process_width and w > self.process_width:
            scale = self.process_width / w
            frame_bgr = cv2.resize(frame_bgr, (self.process_width, round(h * scale)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        out = TrackingResult(timestamp_ms=timestamp_ms)

        pose_res = self.pose.detect_for_video(image, timestamp_ms)
        if pose_res.pose_landmarks:
            out.pose_image, out.pose_visibility = _to_array(pose_res.pose_landmarks[0], with_visibility=True)
            out.pose_world = _to_array(pose_res.pose_world_landmarks[0])

        hand_res = self.hands.detect_for_video(image, timestamp_ms)
        idx = self._pick_right_hand(hand_res, out)
        if idx is not None:
            out.hand_image = _to_array(hand_res.hand_landmarks[idx])
            out.hand_world = _to_array(hand_res.hand_world_landmarks[idx])
            cat = hand_res.handedness[idx][0]
            out.hand_score, out.hand_label = float(cat.score), cat.category_name
        return out

    @staticmethod
    def _pick_right_hand(hand_res, out: TrackingResult) -> int | None:
        if not hand_res.hand_landmarks:
            return None
        if out.pose_image is not None:
            # Closest hand wrist to the pose's right wrist (image space).
            target = out.pose_image[R_WRIST, :2]
            dists = [np.linalg.norm(np.array([h[0].x, h[0].y]) - target) for h in hand_res.hand_landmarks]
            best = int(np.argmin(dists))
            return best if dists[best] < 0.15 else None
        # No body detected: fall back to the label. On an un-mirrored frame MediaPipe
        # reports the user's right hand as "Left".
        for i, h in enumerate(hand_res.handedness):
            if h[0].category_name == "Left":
                return i
        return None

    def close(self) -> None:
        self.pose.close()
        self.hands.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# Small geometry helpers (also used by Phase 3)
# ---------------------------------------------------------------------------
def angle_between(u: np.ndarray, v: np.ndarray) -> float:
    """Angle in radians between two vectors."""
    # atan2(|u x v|, u.v) is exact for small angles, unlike arccos.
    return float(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v)))


def elbow_angle(pose_world: np.ndarray) -> float:
    """Elbow bend in radians: 0 = straight arm (matches the sim's `elbow` joint)."""
    upper = pose_world[R_ELBOW] - pose_world[R_SHOULDER]
    fore = pose_world[R_WRIST] - pose_world[R_ELBOW]
    return angle_between(upper, fore)


def finger_curl(hand_world: np.ndarray, finger: tuple[int, int, int, int]) -> float:
    """Sum of bend angles along a finger (radians). ~0 = straight, larger = curled."""
    pts = [hand_world[WRIST]] + [hand_world[i] for i in finger]
    total = 0.0
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        total += angle_between(b - a, c - b)
    return total
