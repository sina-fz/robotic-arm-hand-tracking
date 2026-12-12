"""Webcam window showing your tracked body: both arms, both hands and head.

    python -m armsim.track                    # Holistic backend (default)
    python -m armsim.track --backend split    # original pose + hand models
    python -m armsim.track --camera 1         # another camera

Keys:  q / Esc = quit    m = toggle mirror view
"""
from __future__ import annotations

import argparse
import math
import os
import time

os.environ.setdefault("GLOG_minloglevel", "2")  # hide MediaPipe's C++ info/warning spam

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from armsim.tracking import (  # noqa: E402
    ARM_IDS, HAND_CONNECTIONS, INDEX, L_EAR, L_HIP, L_SHOULDER, MIDDLE, NOSE, PINKY, R_EAR, R_HIP,
    R_SHOULDER, RING, SIDES, THUMB, ArmTracker, TrackingResult, elbow_angle, finger_curl,
)

# BGR colours: right side blue/green, left side orange/pink, so you can tell them apart.
ARM_COLOR = {"right": (255, 160, 30), "left": (40, 140, 255)}
HAND_COLOR = {"right": (80, 220, 80), "left": (200, 90, 255)}
BODY_COLOR = (150, 150, 150)
HEAD_COLOR = (0, 230, 255)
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
        for side in SIDES:
            if res.arm_visible(side):
                s, e, wr = ARM_IDS[side]
                for a, b in ((s, e), (e, wr)):
                    cv2.line(frame, _px(p[a], w, h), _px(p[b], w, h), ARM_COLOR[side], 6, cv2.LINE_AA)
                for i in (s, e, wr):
                    cv2.circle(frame, _px(p[i], w, h), 9, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, _px(p[i], w, h), 9, ARM_COLOR[side], 2, cv2.LINE_AA)
        if res.head_visible:   # ear - nose - ear "head direction" triangle
            for a, b in ((L_EAR, NOSE), (R_EAR, NOSE), (L_EAR, R_EAR)):
                cv2.line(frame, _px(p[a], w, h), _px(p[b], w, h), HEAD_COLOR, 2, cv2.LINE_AA)
    for side, hand in res.hands.items():
        hp = hand.image
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, _px(hp[a], w, h), _px(hp[b], w, h), HAND_COLOR[side], 2, cv2.LINE_AA)
        for pt in hp:
            cv2.circle(frame, _px(pt, w, h), 4, (255, 255, 255), -1, cv2.LINE_AA)


def draw_text_panel(frame: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]], width: int = 360) -> None:
    """Semi-transparent text box in the top-left corner. Scales with frame size."""
    k = frame.shape[0] / 480
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (int(width * k), int((22 + 22 * len(lines)) * k)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (int(18 * k), int((32 + 22 * i) * k)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * k, color, max(1, round(k)), cv2.LINE_AA)


def draw_hud(frame: np.ndarray, res: TrackingResult, fps: float) -> None:
    """Text panel, drawn AFTER mirroring so it reads correctly."""
    white, good, bad = (255, 255, 255), (120, 255, 120), (80, 160, 255)
    lines = [(f"FPS {fps:5.1f}", white)]
    for side in SIDES:
        if res.arm_visible(side):
            lines.append((f"{side.upper():5s} ARM  elbow {math.degrees(elbow_angle(res.pose_world, side)):4.0f} deg", good))
        else:
            lines.append((f"{side.upper():5s} ARM  -- not visible --", bad))
        hand = res.hand(side)
        if hand is not None:
            curls = " ".join(f"{n[0].upper()}{math.degrees(finger_curl(hand.world, idx)):3.0f}" for n, idx in FINGERS.items())
            lines.append((f"      hand {curls}", good))
        else:
            lines.append(("      hand -- not visible --", bad))
    lines.append(("HEAD tracked" if res.head_visible else "HEAD -- not visible --", good if res.head_visible else bad))
    draw_text_panel(frame, lines, width=380)


def open_camera(index: int, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow opens fast on Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}. Try --camera 1")
    # Ask for widescreen: on most webcams 640x480 is a CROPPED 4:3 slice of the sensor,
    # so 1280x720 shows more of the room.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280, help="camera width (default 1280)")
    ap.add_argument("--height", type=int, default=720, help="camera height (default 720)")
    ap.add_argument("--backend", choices=("holistic", "split"), default="holistic")
    ap.add_argument("--lite", action="store_true", help="split backend only: faster, less accurate pose model")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run until quit)")
    ap.add_argument("--headless", action="store_true", help="no window; print stats (for testing)")
    args = ap.parse_args()

    cap = open_camera(args.camera, args.width, args.height)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"camera {args.camera}: {w}x{h}, backend {args.backend}")
    win = "Bionic Arm - tracking (q to quit)"
    if not args.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)  # resizable: drag the corner or maximise
        cv2.resizeWindow(win, w, h)
    mirror = True
    n = 0
    hits = {"right arm": 0, "left arm": 0, "right hand": 0, "left hand": 0, "head": 0}
    fps, t_prev = 0.0, time.perf_counter()

    with ArmTracker(backend=args.backend, pose_model="lite" if args.lite else "full") as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera returned no frame")
                break
            res = tracker.process(frame)
            n += 1
            for side in SIDES:
                hits[f"{side} arm"] += res.arm_visible(side)
                hits[f"{side} hand"] += res.hand(side) is not None
            hits["head"] += res.head_visible

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now

            if not args.headless:
                draw_tracking(frame, res)
                view = cv2.flip(frame, 1) if mirror else frame
                draw_hud(view, res, fps)
                cv2.imshow(win, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    mirror = not mirror
            if args.frames and n >= args.frames:
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"frames {n}  " + "  ".join(f"{k} {v}" for k, v in hits.items()) + f"  ~{fps:.1f} FPS")


if __name__ == "__main__":
    main()
