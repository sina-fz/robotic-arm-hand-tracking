"""LIVE MIRRORING - the simulated robot copies your arms, hands and head.

    python -m armsim.mirror                     # both arms + hands + head (Holistic tracker)
    python -m armsim.mirror --arms right        # only the right arm (like Phases 1-5)
    python -m armsim.mirror --no-head           # keep the head still
    python -m armsim.mirror --no-hand           # arms only (wrists/fingers stay still)
    python -m armsim.mirror --backend split     # the original pose + hand models
    python -m armsim.mirror --beta 5            # snappier (less lag, a bit more jitter); default 3
    python -m armsim.mirror --copy angles       # old way: copy joint angles only (no touching, no reach help)
    python -m armsim.mirror --look studio       # nicer picture, but fewer frames per second

Two windows open: the webcam (with your tracked skeleton) and the MuJoCo 3D view,
where the robot stands at a table with blocks, a ball, a can and a bin. Its hands
really touch them: close your hand around one to pick it up.
Keys in the webcam window:
    c = calibrate (about 11 s: hold still with open hands, then make fists)
    r = put the objects back       v = switch camera (table / body / front)
    g = grasp help on / off (on: things stay in your closed hand, off: friction only)
    p = pause following     m = toggle mirror     q / Esc = quit

How it runs
  * A background thread does camera -> MediaPipe -> retarget -> filter (~20 Hz).
  * The main thread runs physics and redraws the 3D view at ~60 Hz, always chasing the
    newest targets, so the robot moves smoothly even though tracking is slower.
  * When tracking of a part is lost, that part simply holds its last pose.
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
import numpy as np  # noqa: E402

from armsim.assist import GraspAssist  # noqa: E402
from armsim.calibration import Calibration  # noqa: E402
from armsim.filters import JointFilter  # noqa: E402
from armsim.retarget import Retargeter  # noqa: E402
from armsim.sim import SCENE_PATH, ArmSim  # noqa: E402
from armsim.space import SpatialRetargeter  # noqa: E402
from armsim.studio import CAMERAS, open_viewer, set_camera  # noqa: E402
from armsim.track import draw_text_panel, draw_tracking, open_camera  # noqa: E402
from armsim.tracking import SIDES, ArmTracker, TrackingResult  # noqa: E402

# Calibration script: (message, seconds, what to record)
CALIB_STEPS = [
    ("GET READY: hands up in view, OPEN, fingers straight, look at the screen", 3.0, None),
    ("HOLD STILL...  (measuring jitter, open hands, head)", 2.5, "still"),
    ("GET READY: make tight FISTS (keep hands in view)", 3.0, None),
    ("HOLD THE FISTS...", 2.0, "fist"),
]


class TrackingWorker(threading.Thread):
    """Camera + MediaPipe + retargeting + filtering, in the background."""

    def __init__(self, args, limits):
        super().__init__(daemon=True)
        self.args = args
        sides = SIDES if args.arms == "both" else (args.arms,)
        kind = SpatialRetargeter if args.copy == "space" else Retargeter
        self.retarget = kind(limits, sides=sides, head=not args.no_head, hands=not args.no_hand)
        self.space = self.retarget if args.copy == "space" else None      # what the HUD shows about distance and reach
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
            self.recording = {"targets": [], "hand": [], "head": []}

    def stop_recording(self) -> dict[str, list]:
        with self.lock:
            rec, self.recording = self.recording or {"targets": [], "hand": [], "head": []}, None
        return rec

    # -- main loop -------------------------------------------------------------
    def run(self) -> None:
        try:
            cap = open_camera(self.args.camera, self.args.width, self.args.height)
            with ArmTracker(backend=self.args.backend, pose_model="lite" if self.args.lite else "full") as tracker:
                t_prev = time.perf_counter()
                while self.running:
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("camera returned no frame")
                    res = tracker.process(frame)
                    with self.lock:
                        raw = self.retarget(res)
                        now = time.perf_counter()
                        smooth = self.filter(raw, now) if raw else {}
                        if self.recording is not None:
                            if raw:
                                self.recording["targets"].append(dict(raw))
                            if self.retarget.raw_hand:
                                self.recording["hand"].append(dict(self.retarget.raw_hand))
                            if self.retarget.raw_head:
                                self.recording["head"].append(dict(self.retarget.raw_head))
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
            self.message = "Calibration failed: you were not visible. Press c to retry."
            return
        cal = Calibration.from_samples(still["targets"], still.get("hand", []), fist.get("hand", []),
                                       still.get("head", []))
        cal.save()
        self.worker.apply_calibration(cal)
        hands = sorted({n[:2] for n in cal.finger_open})
        hand_note = {0: " (no hands seen - fingers not calibrated)", 1: " (only one hand calibrated)"}.get(len(hands), "")
        self.message = "Calibrated and saved" + hand_note
        print("\nCalibration saved to calibration.json\n" + cal.summary())


def draw_table_line(view: np.ndarray, space: SpatialRetargeter) -> None:
    """Thin line in the webcam picture: hands down here = robot's hands at its table."""
    row = space.view.row_of(space.map.table_height())
    if space.view.distance and 0.3 < row < 1.0:
        h, w = view.shape[:2]
        y = int(row * h)
        cv2.line(view, (int(0.12 * w), y), (int(0.88 * w), y), (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(view, "table", (int(0.885 * w), y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * h / 720, (200, 200, 200), 1, cv2.LINE_AA)


def draw_hud(view: np.ndarray, res: TrackingResult | None, targets: dict[str, float], fps: float,
             paused: bool, calibrated: bool, note: str, space: SpatialRetargeter | None = None, help_on: bool = False) -> None:
    white, good, bad = (255, 255, 255), (120, 255, 120), (80, 160, 255)
    lines = [(f"tracking {fps:4.1f} FPS" + ("   [PAUSED - press p]" if paused else ""), white)]
    for side in SIDES:
        p = side[0] + "_"
        hand_ok = bool(res and res.hand(side) is not None)
        if space is None:
            arm_ok = bool(res and res.arm_visible(side))
        else:
            seen = space.view.hands.get(side)
            arm_ok = seen is not None and seen.in_view
        state = ("following" if arm_ok else "lost - holding") + (" + hand" if hand_ok else "")
        if arm_ok and space is not None and space.touch[side] > 0.5:
            state = "touching the head"
        lines.append((f"{side.upper():5s} {state}", good if arm_ok else bad))
        if p + "elbow" in targets:
            lines.append((f"   elbow {math.degrees(targets[p + 'elbow']):4.0f}  index {math.degrees(targets.get(p + 'index', 0)):4.0f}"
                          f"  thumb {math.degrees(targets.get(p + 'thumb', 0)):4.0f} deg", white))
    head_ok = bool(res and res.head_visible)
    lines.append(("HEAD  following" if head_ok else "HEAD  lost - holding", good if head_ok else bad))
    if "neck_yaw" in targets:
        lines.append((f"   yaw {math.degrees(targets['neck_yaw']):4.0f}  pitch {math.degrees(targets['neck_pitch']):4.0f}"
                      f"  roll {math.degrees(targets['neck_roll']):4.0f} deg", white))
    if space is not None and space.view.distance:
        far = f"you: about {100 * space.view.distance:.0f} cm away"
        lines.append((far, good) if space.map.table_in_view else (far + " - sit back a bit", bad))
        draw_table_line(view, space)
    lines.append(("calibrated" if calibrated else "not calibrated - press c", good if calibrated else bad))
    lines.append((f"g grasp help {'ON' if help_on else 'OFF'}   r reset   v camera", white))
    draw_text_panel(view, lines, width=360)
    if note:
        draw_banner(view, note)


def draw_banner(view: np.ndarray, text: str) -> None:
    """Big centred message (calibration prompts)."""
    h, w = view.shape[:2]
    scale = 0.8 * h / 720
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
    ap.add_argument("--backend", choices=("holistic", "split"), default="holistic")
    ap.add_argument("--lite", action="store_true", help="split backend only: faster, less accurate pose model")
    ap.add_argument("--arms", choices=("both", "right", "left"), default="both")
    ap.add_argument("--no-hand", action="store_true", help="follow the arms only")
    ap.add_argument("--no-head", action="store_true", help="keep the head still")
    ap.add_argument("--smooth", type=float, default=0.5,
                    help="filter cutoff (Hz) while still, before calibration: lower = steadier when still")
    ap.add_argument("--beta", type=float, default=3.0,
                    help="how much the filter loosens when you move: higher = less lag, a bit more jitter")
    ap.add_argument("--no-calib", action="store_true", help="ignore a saved calibration.json")
    ap.add_argument("--copy", choices=("space", "angles"), default="space",
                    help="space = put the hands where yours are (default), angles = old way, joint angles only")
    ap.add_argument("--no-help", action="store_true", help="start with the grasp help off (friction only)")
    ap.add_argument("--look", choices=("classic", "studio"), default="classic", help="studio = nicer but slower 3D picture")
    ap.add_argument("--seconds", type=float, default=0, help="quit after N seconds (0 = run until q)")
    args = ap.parse_args()

    arm = ArmSim(SCENE_PATH, ready=True)  # start with hands above the table, not under it
    limits = {n: (arm.ctrl_low[i], arm.ctrl_high[i]) for i, n in enumerate(arm.actuator_names)}
    worker = TrackingWorker(args, limits)
    saved = None if args.no_calib else Calibration.load()
    if saved:
        worker.apply_calibration(saved)
        print("Loaded calibration.json (press c to redo)")
    worker.start()
    assist = GraspAssist(arm, on=not args.no_help)
    calibrator = Calibrator(worker)

    win = "Bionic Arm - you (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 800, 450)
    mirror, paused = True, False
    last_frame_id = None
    note_until, note = 0.0, ""
    start = time.perf_counter()

    camera = "table"
    with open_viewer(arm, args.look, camera) as viewer:
        sim_start = time.perf_counter()
        while viewer.is_running() and worker.is_alive():
            frame_id, frame, res, targets = worker.snapshot()
            if not paused and targets:
                arm.set_targets(targets)
            assist.update()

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
                draw_hud(view, res, targets, worker.fps, paused, worker.calibrated, banner, worker.space, assist.on)
                cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            typed = viewer.keys()             # the studio window takes the same keys
            if key == 255 and typed:
                key = ord(typed[-1]) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mirror = not mirror
            if key == ord("p"):
                paused = not paused
            if key == ord("c") and not calibrator.active:
                calibrator.start()
            if key == ord("r"):
                with viewer.lock():
                    assist.drop()
                    arm.reset_objects()
            if key == ord("g"):
                assist.toggle()
            if key == ord("v"):
                names = list(CAMERAS)
                camera = names[(names.index(camera) + 1) % len(names)]
                with viewer.lock():
                    set_camera(viewer.cam, camera)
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
