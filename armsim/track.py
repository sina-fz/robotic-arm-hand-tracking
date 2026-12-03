"""Phase 2 demo: webcam window showing your tracked right arm + hand.

    python -m armsim.track                # default camera 0
    python -m armsim.track --camera 1     # another camera
    python -m armsim.track --lite         # faster pose model for slow laptops

Keys:  q / Esc = quit    m = toggle mirror view
"""
from __future__ import annotations

import argparse
import math
import os
import time

os.environ.setdefault("GLOG_minloglevel", "2")  # hide MediaPipe's C++ info/warning spam

import cv2
import numpy as np

from armsim.tracking import (
    HAND_CONNECTIONS, INDEX, L_HIP, L_SHOULDER, MIDDLE, PINKY, R_ELBOW, R_HIP,
    R_SHOULDER, R_WRIST, RING, THUMB, ArmTracker, TrackingResult, elbow_angle, finger_curl,
)

ARM_COLOR = (255, 160, 30)    # BGR: blue-ish
HAND_COLOR = (80, 220, 80)
BODY_COLOR = (150, 150, 150)
FINGERS = {"thumb": THUMB, "index": INDEX, "middle": MIDDLE, "ring": RING, "pinky": PINKY}


def _px(pt: np.ndarray, w: int, h: int) -> tuple[int, int]:
    return int(pt[0] * w), int(pt[1] * h)


def draw_tracking(frame: np.ndarray, res: TrackingResult) -> None:
    """Draw skeleton on the UN-mirrored frame (in place)."""
    h, w = frame.shape[:2]
    if res.pose_image is not None:
        p = res.pose_image
        for a, b in ((L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, R_HIP)):
            cv2.line(frame, _px(p[a], w, h), _px(p[b], w, h), BODY_COLOR, 2, cv2.LINE_AA)
        if res.has_arm:
            for a, b in ((R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST)):
                cv2.line(frame, _px(p[a], w, h), _px(p[b], w, h), ARM_COLOR, 6, cv2.LINE_AA)
            for i in (R_SHOULDER, R_ELBOW, R_WRIST):
                cv2.circle(frame, _px(p[i], w, h), 9, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, _px(p[i], w, h), 9, ARM_COLOR, 2, cv2.LINE_AA)
    if res.hand_image is not None:
        hp = res.hand_image
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, _px(hp[a], w, h), _px(hp[b], w, h), HAND_COLOR, 2, cv2.LINE_AA)
        for pt in hp:
            cv2.circle(frame, _px(pt, w, h), 4, (255, 255, 255), -1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, res: TrackingResult, fps: float) -> None:
    """Text panel, drawn AFTER mirroring so it reads correctly."""
    lines = [f"FPS {fps:5.1f}"]
    if res.has_arm:
        lines.append(f"RIGHT ARM  tracked   elbow {math.degrees(elbow_angle(res.pose_world)):5.0f} deg")
    else:
        lines.append("RIGHT ARM  -- not visible --")
    if res.has_hand:
        lines.append(f"RIGHT HAND tracked   score {res.hand_score:.2f}")
        for name, idx in FINGERS.items():
            curl = math.degrees(finger_curl(res.hand_world, idx))
            bar = "#" * int(min(curl, 270) / 15)
            lines.append(f"  {name:6s} {curl:4.0f} deg {bar}")
    else:
        lines.append("RIGHT HAND -- not visible --")

    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (360, 22 + 24 * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (18, 34 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow opens fast on Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}. Try --camera 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--lite", action="store_true", help="use the faster, less accurate pose model")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run until quit)")
    ap.add_argument("--headless", action="store_true", help="no window; print stats (for testing)")
    args = ap.parse_args()

    cap = open_camera(args.camera)
    mirror = True
    n, arm_hits, hand_hits = 0, 0, 0
    fps, t_prev = 0.0, time.perf_counter()

    with ArmTracker(pose_model="lite" if args.lite else "full") as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera returned no frame")
                break
            res = tracker.process(frame)
            n += 1
            arm_hits += res.has_arm
            hand_hits += res.has_hand

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now

            if not args.headless:
                draw_tracking(frame, res)
                view = cv2.flip(frame, 1) if mirror else frame
                draw_hud(view, res, fps)
                cv2.imshow("Bionic Arm - tracking (q to quit)", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    mirror = not mirror
            if args.frames and n >= args.frames:
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"frames {n}  arm tracked {arm_hits}  hand tracked {hand_hits}  ~{fps:.1f} FPS")


if __name__ == "__main__":
    main()
