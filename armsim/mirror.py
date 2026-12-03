"""Phase 4: LIVE MIRRORING - the simulated arm copies your right arm and hand.

    python -m armsim.mirror
    python -m armsim.mirror --lite          # faster pose model
    python -m armsim.mirror --no-hand       # arm only (fingers/wrist stay still)
    python -m armsim.mirror --beta 5        # snappier (less lag, a bit more jitter); default 3

Two windows open: the webcam (with your tracked skeleton) and the MuJoCo 3D view.
Keys in the webcam window:
    c = calibrate (about 11 s: hold still with an open hand, then make a fist)
    p = pause following     m = toggle mirror     q / Esc = quit

How it runs
  * A background thread does camera -> MediaPipe -> retarget -> filter (~15-25 Hz).
  * The main thread runs physics and redraws the 3D view at ~60 Hz, always chasing the
    newest targets, so the robot moves smoothly even though tracking is slower.
  * When tracking is lost, the robot simply holds its last pose.
  * A saved calibration (calibration.json) is loaded automatically at start.
"""
from __future__ import annotations

import argparse
import math
import os
import threading
import time

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

from armsim.calibration import Calibration  # noqa: E402
from armsim.filters import JointFilter  # noqa: E402
from armsim.retarget import Retargeter  # noqa: E402
from armsim.sim import ArmSim  # noqa: E402
from armsim.track import draw_tracking, open_camera  # noqa: E402
from armsim.tracking import ArmTracker, TrackingResult  # noqa: E402

HAND_JOINTS = ("forearm_rot", "wrist_flex", "wrist_dev", "index", "middle", "ring", "pinky", "thumb", "thumb_opp")

# Calibration script: (message, seconds, what to record)
CALIB_STEPS = [
    ("GET READY: arm relaxed at your side, hand OPEN, fingers straight", 3.0, None),
    ("HOLD STILL...  (measuring jitter + open hand)", 2.5, "still"),
    ("GET READY: make a tight FIST (keep it in view)", 3.0, None),
    ("HOLD THE FIST...", 2.0, "fist"),
]


class TrackingWorker(threading.Thread):
    """Camera + MediaPipe + retargeting + filtering, in the background."""

    def __init__(self, args, limits):
        super().__init__(daemon=True)
        self.args = args
        self.retarget = Retargeter(limits)
        self.filter = JointFilter(min_cutoff=args.smooth, beta=args.beta)
        self.lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.result: TrackingResult | None = None
        self.targets: dict[str, float] = {}
        self.fps = 0.0
        self.frame_count = 0
        self.recording: dict[str, list] | None = None
        self.calibrated = False
        self.error: Exception | None = None
        self.running = True

    # -- calibration hooks (called from the main thread) ----------------------
    def apply_calibration(self, cal: Calibration) -> None:
        with self.lock:
            self.retarget.calibration = cal
            self.filter.set_cutoffs(cal.cutoffs())
            self.calibrated = True

    def start_recording(self) -> None:
        with self.lock:
            self.recording = {"targets": [], "hand": []}

    def stop_recording(self) -> dict[str, list]:
        with self.lock:
            rec, self.recording = self.recording or {"targets": [], "hand": []}, None
        return rec

    # -- main loop -------------------------------------------------------------
    def run(self) -> None:
        try:
            cap = open_camera(self.args.camera, self.args.width, self.args.height)
            with ArmTracker(pose_model="lite" if self.args.lite else "full") as tracker:
                t_prev = time.perf_counter()
                while self.running:
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("camera returned no frame")
                    res = tracker.process(frame)
                    with self.lock:
                        raw = self.retarget(res)
                        if self.args.no_hand:
                            raw = {k: v for k, v in raw.items() if k not in HAND_JOINTS}
                        now = time.perf_counter()
                        smooth = self.filter(raw, now) if raw else {}
                        if self.recording is not None:
                            if raw:
                                self.recording["targets"].append(dict(raw))
                            if res.has_hand:
                                self.recording["hand"].append(dict(self.retarget.raw_hand))
                    draw_tracking(frame, res)
                    with self.lock:
                        self.frame, self.result = frame, res
                        self.frame_count += 1
                        self.targets.update(smooth)    # keep last value for anything not seen this frame
                    self.fps = 0.9 * self.fps + 0.1 / max(now - t_prev, 1e-6)
                    t_prev = now
            cap.release()
        except Exception as e:  # surface camera/model errors to the main thread
            self.error = e

    def snapshot(self):
        with self.lock:
            return self.frame_count, self.frame, self.result, dict(self.targets)


class Calibrator:
    """Walks through CALIB_STEPS with on-screen prompts, then builds a Calibration."""

    def __init__(self, worker: TrackingWorker):
        self.worker = worker
        self.step = -1
        self.step_start = 0.0
        self.data: dict[str, dict[str, list]] = {}
        self.message = ""

    @property
    def active(self) -> bool:
        return self.step >= 0

    def start(self) -> None:
        self.step, self.step_start, self.data = 0, time.perf_counter(), {}
        self._begin_step()

    def _begin_step(self) -> None:
        if CALIB_STEPS[self.step][2]:
            self.worker.start_recording()

    def update(self) -> str | None:
        """Advance the script. Returns the text to show, or None when not calibrating."""
        if not self.active:
            return None
        text, duration, record = CALIB_STEPS[self.step]
        left = duration - (time.perf_counter() - self.step_start)
        if left > 0:
            return f"{text}  {left:3.1f}s"
        if record:
            self.data[record] = self.worker.stop_recording()
        self.step += 1
        self.step_start = time.perf_counter()
        if self.step < len(CALIB_STEPS):
            self._begin_step()
            return CALIB_STEPS[self.step][0]
        self.step = -1
        self._finish()
        return None

    def _finish(self) -> None:
        still, fist = self.data.get("still", {}), self.data.get("fist", {})
        if len(still.get("targets", [])) < 10:
            self.message = "Calibration failed: arm not visible. Press c to retry."
            return
        cal = Calibration.from_samples(still["targets"], still.get("hand", []), fist.get("hand", []))
        cal.save()
        self.worker.apply_calibration(cal)
        hand_note = "" if cal.finger_open else " (hand not seen - fingers not calibrated)"
        self.message = "Calibrated and saved" + hand_note
        print("\nCalibration saved to calibration.json\n" + cal.summary())


def draw_hud(view: np.ndarray, res: TrackingResult | None, targets: dict[str, float], fps: float,
             paused: bool, calibrated: bool, note: str) -> None:
    k = view.shape[0] / 480
    arm_ok = bool(res and res.has_arm)
    hand_ok = bool(res and res.has_hand)
    lines = [f"tracking {fps:4.1f} FPS" + ("   [PAUSED - press p]" if paused else "")]
    lines.append("ARM  following" if arm_ok else "ARM  lost - robot holding pose")
    lines.append("HAND following" if hand_ok else "HAND lost - holding")
    lines.append("calibrated" if calibrated else "not calibrated - press c")
    for name in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow", "forearm_rot", "wrist_flex", "index", "thumb"):
        if name in targets:
            lines.append(f"  {name:13s} {math.degrees(targets[name]):6.0f} deg")
    overlay = view.copy()
    cv2.rectangle(overlay, (8, 8), (int(330 * k), int((22 + 22 * len(lines)) * k)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, view, 0.5, 0, view)
    good, bad, white = (120, 255, 120), (80, 160, 255), (255, 255, 255)
    status = {1: arm_ok, 2: hand_ok, 3: calibrated}
    for i, text in enumerate(lines):
        color = (good if status[i] else bad) if i in status else white
        cv2.putText(view, text, (int(18 * k), int((32 + 22 * i) * k)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * k, color, max(1, round(k)), cv2.LINE_AA)
    if note:
        draw_banner(view, note)


def draw_banner(view: np.ndarray, text: str) -> None:
    """Big centred message (calibration prompts)."""
    h, w = view.shape[:2]
    scale = 0.9 * h / 720
    thick = max(2, round(2 * h / 720))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = max(10, (w - tw) // 2), h - int(0.12 * h)
    cv2.rectangle(view, (x - 20, y - th - 20), (x + tw + 20, y + 20), (0, 0, 0), -1)
    cv2.putText(view, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 230, 255), thick, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--lite", action="store_true", help="faster, less accurate pose model")
    ap.add_argument("--no-hand", action="store_true", help="follow the arm only")
    ap.add_argument("--smooth", type=float, default=0.5,
                    help="filter cutoff (Hz) while still, before calibration: lower = steadier when still")
    ap.add_argument("--beta", type=float, default=3.0,
                    help="how much the filter loosens when you move: higher = less lag, a bit more jitter")
    ap.add_argument("--no-calib", action="store_true", help="ignore a saved calibration.json")
    ap.add_argument("--seconds", type=float, default=0, help="quit after N seconds (0 = run until q)")
    args = ap.parse_args()

    arm = ArmSim()
    limits = {n: (arm.ctrl_low[i], arm.ctrl_high[i]) for i, n in enumerate(arm.actuator_names)}
    worker = TrackingWorker(args, limits)
    saved = None if args.no_calib else Calibration.load()
    if saved:
        worker.apply_calibration(saved)
        print("Loaded calibration.json (press c to redo)")
    worker.start()
    calibrator = Calibrator(worker)

    win = "Bionic Arm - you (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 800, 450)
    mirror, paused = True, False
    last_frame_id = None
    note_until, note = 0.0, ""
    start = time.perf_counter()

    with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
        # Over-the-shoulder view from behind: the robot's right arm is on the right of the screen,
        # just like your right arm in the mirrored webcam view.
        viewer.cam.lookat[:] = [0.15, -0.2, 1.15]
        viewer.cam.distance = 1.6
        viewer.cam.azimuth = 25
        viewer.cam.elevation = -15

        sim_start = time.perf_counter()
        while viewer.is_running() and worker.is_alive():
            frame_id, frame, res, targets = worker.snapshot()
            if not paused and targets:
                arm.set_targets(targets)

            # physics: catch sim time up with wall-clock time
            now = time.perf_counter() - sim_start
            while arm.data.time < now:
                arm.step()
            viewer.sync()

            prompt = calibrator.update()
            if calibrator.message:
                note, note_until, calibrator.message = calibrator.message, time.perf_counter() + 3.0, ""
            banner = prompt or (note if time.perf_counter() < note_until else "")

            if frame is not None and frame_id != last_frame_id:
                last_frame_id = frame_id
                view = cv2.flip(frame, 1) if mirror else frame.copy()
                draw_hud(view, res, targets, worker.fps, paused, worker.calibrated, banner)
                cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mirror = not mirror
            if key == ord("p"):
                paused = not paused
            if key == ord("c") and not calibrator.active:
                calibrator.start()
            if args.seconds and time.perf_counter() - start > args.seconds:
                break
            time.sleep(1 / 120)

    worker.running = False
    worker.join(timeout=2)
    cv2.destroyAllWindows()
    if worker.error:
        raise SystemExit(f"tracking stopped: {worker.error}")


if __name__ == "__main__":
    main()
