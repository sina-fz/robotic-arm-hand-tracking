"""35-second guided check of how well the robot copies YOUR hands, with numbers.

    python scripts/diagnose.py             # follow the prompts in the webcam window
    python scripts/diagnose.py --report recordings/diag_XXXX.json   # re-print an old run

Steps (prompts appear on screen):
  1. hold still, both hands up and open      -> jitter, how much the robot hand wobbles (cm)
  2. open/close your RIGHT hand repeatedly   -> how closed the robot fist gets
  3. pinch right thumb to index and hold     -> how far apart the robot's fingertips end up
  4. right index finger on your nose         -> does the robot touch its own face?
  5. right palm on top of your head          -> same, for the top of the head
  6. reach for the table line, palm down     -> can you reach the robot's table inside the picture?

The robot is then replayed offline on the recorded targets (same physics as the app),
so "robot wobble" and "pinch gap" are what you would actually see. The raw recording
(tracked points only, no pictures) is saved to recordings/ (git-ignored) so it can be analysed
again later.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from armsim.calibration import Calibration  # noqa: E402
from armsim.filters import JointFilter  # noqa: E402
from armsim.mirror import draw_banner, draw_table_line  # noqa: E402
from armsim.sim import MODEL_PATH, ArmSim  # noqa: E402
from armsim.space import SpatialRetargeter, hand_in_room, head_gap  # noqa: E402
from armsim.track import draw_tracking, open_camera  # noqa: E402
from armsim.tracking import ARM_IDS, SIDES, ArmTracker  # noqa: E402

PHASES = [  # (prompt, seconds, tag)
    ("GET READY: sit like when you play, both hands up and OPEN", 4.0, None),
    ("HOLD STILL - hands open", 4.0, "still"),
    ("RIGHT hand: tight FIST, open, FIST, open... keep going", 6.0, "fists"),
    ("PINCH: right thumb tip on index tip - hold it", 4.0, "pinch"),
    ("NOSE: put your right INDEX finger on your nose - hold it", 4.0, "nose"),
    ("HEAD: put your right PALM on top of your head - hold it", 4.0, "head"),
    ("REACH: right palm DOWN, move down to the table line and around", 6.0, "reach"),
]
FINGERS = ("index", "middle", "ring", "pinky")
FACE_POINTS = (10, 13, 14, 152, 234, 454)      # the ones armsim/space.py uses
GRIP_NEEDED = 1.2   # scripts/audit: finger curl the robot needs to hold the block / ball (max 1.57)


def record(args) -> dict:
    limits_sim = ArmSim(MODEL_PATH)
    limits = {n: (limits_sim.ctrl_low[i], limits_sim.ctrl_high[i]) for i, n in enumerate(limits_sim.actuator_names)}
    cal = Calibration.load()
    retarget = SpatialRetargeter(limits, calibration=cal)
    filt = JointFilter()
    if cal:
        filt.set_cutoffs(cal.cutoffs())
    cap = open_camera(args.camera, 1280, 720)
    frames = []
    win = "diagnose (q = abort)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)
    with ArmTracker(backend=args.backend) as tracker:
        start = time.perf_counter()
        phase_i, phase_start = 0, start
        while phase_i < len(PHASES):
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("camera returned no frame")
            t_cam = time.perf_counter()
            res = tracker.process(frame)
            t_done = time.perf_counter()
            raw = retarget(res)
            smooth = filt(raw, t_done) if raw else {}
            text, dur, tag = PHASES[phase_i]
            h, w = frame.shape[:2]
            row = {"t": t_done - start, "phase": tag, "infer_ms": 1000 * (t_done - t_cam),
                   "raw": raw, "smooth": smooth, "raw_hand": dict(retarget.raw_hand),
                   "hand": {s: res.hand(s) is not None for s in SIDES},
                   "arm": {s: res.arm_visible(s) for s in SIDES}, "vis": {}, "hand_px": {}}
            if res.pose_visibility is not None:
                row["vis"] = {s: [float(res.pose_visibility[i]) for i in ARM_IDS[s]] for s in SIDES}
            for s in SIDES:
                hd = res.hand(s)
                if hd is not None:   # wrist -> middle knuckle, in pixels: how big your hand is on camera
                    row["hand_px"][s] = float(np.hypot((hd.image[9, 0] - hd.image[0, 0]) * w, (hd.image[9, 1] - hd.image[0, 1]) * h))
            row["space"] = {"distance": retarget.view.distance, "stretch": retarget.map.stretch, "touch": dict(retarget.touch),
                            "in_view": {s: s in retarget.view.hands and retarget.view.hands[s].in_view for s in SIDES}}
            r4 = lambda a: None if a is None else np.round(a, 4).tolist()  # noqa: E731
            row["points"] = {"size": [w, h], "pose": r4(res.pose_image), "pose_world": r4(res.pose_world), "vis_all": r4(res.pose_visibility),
                             "hands": {s: [r4(hd.image), r4(hd.world)] for s, hd in res.hands.items()},
                             "face": None if res.face_image is None else {i: r4(res.face_image[i]) for i in FACE_POINTS}}
            frames.append(row)
            draw_tracking(frame, res)
            view = cv2.flip(frame, 1)
            if tag == "reach":
                draw_table_line(view, retarget)
            left = dur - (t_done - phase_start)
            draw_banner(view, f"{text}  {max(left, 0):3.1f}s")
            cv2.imshow(win, view)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                raise SystemExit("aborted")
            if left <= 0:
                phase_i, phase_start = phase_i + 1, t_done
    cap.release()
    cv2.destroyAllWindows()
    data = {"backend": args.backend, "calibrated": cal is not None, "frames": frames}
    out = ROOT / "recordings"
    out.mkdir(exist_ok=True)
    path = out / time.strftime("diag_%Y%m%d_%H%M%S.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    print(f"saved {path.relative_to(ROOT)}")
    return data


def replay(frames: list[dict]) -> list[dict]:
    """Drive the simulated robot with the recorded (smoothed) targets in real time; return
    the right palm position and thumb-index tip gap at every frame."""
    arm = ArmSim(MODEL_PATH, ready=True)
    m, d = arm.model, arm.data

    def tip(body):
        gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(body).id]
        return d.geom_xpos[gids[-1]]
    out, t0 = [], frames[0]["t"] if frames else 0
    targets: dict[str, float] = {}
    for f in frames:
        targets.update(f["smooth"])
        arm.set_targets(targets)
        while d.time < f["t"] - t0:
            arm.step()
        out.append({"palm": d.geom("r_palm").xpos.copy(),
                    "pinch_gap": float(np.linalg.norm(tip("r_thumb_3") - tip("r_index_3"))),
                    "head_gap": head_gap(d, hand_in_room(d))})
    return out


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def report(data: dict) -> None:
    F = data["frames"]
    sim = replay(F)
    by = lambda tag: [i for i, f in enumerate(F) if f["phase"] == tag]  # noqa: E731
    deg = math.degrees
    print("\n" + "=" * 70)
    print(f"DIAGNOSIS  (backend {data['backend']}, calibrated: {'yes' if data['calibrated'] else 'NO'})")
    print("=" * 70)

    t = np.array([f["t"] for f in F])
    print("\n[speed]")
    print(f"  tracking rate {1 / np.median(np.diff(t)):.1f} updates/s, MediaPipe {np.median([f['infer_ms'] for f in F]):.0f} ms/frame")

    print("\n[detection]  per step: right hand seen / right arm seen / hand seen but elbow or wrist not")
    for tag in ("still", "fists", "pinch", "nose", "head", "reach"):
        idx = by(tag)
        if not idx:
            continue
        hand = np.mean([F[i]["hand"]["right"] for i in idx])
        armv = np.mean([F[i]["arm"]["right"] for i in idx])
        frozen = np.mean([F[i]["hand"]["right"] and not F[i]["arm"]["right"] for i in idx])
        print(f"  {tag:6s} hand {100 * hand:3.0f}%   arm {100 * armv:3.0f}%   hand only {100 * frozen:3.0f}%")
    reach = by("reach")
    vis = np.array([F[i]["vis"]["right"] for i in reach if F[i]["vis"]])
    if len(vis):
        print(f"  reach: median visibility shoulder/elbow/wrist = {np.median(vis[:, 0]):.2f} / {np.median(vis[:, 1]):.2f} / "
              f"{np.median(vis[:, 2]):.2f}  (arm counts as seen only if all > 0.5)")
    px = [F[i]["hand_px"]["right"] for i in range(len(F)) if "right" in F[i]["hand_px"]]
    print(f"  right hand size on camera: {pct(px, 50):.0f} px wrist->middle knuckle")

    print("\n[holding still]  how much the robot moves while you don't")
    still = by("still")
    if still:
        for grp, names in (("shoulder+elbow", ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow")),
                           ("wrist", ("forearm_rot", "wrist_flex", "wrist_dev")), ("fingers", FINGERS)):
            raw_sd = [deg(np.std(v)) for n in names if len(v := [F[i]["raw"]["r_" + n] for i in still if "r_" + n in F[i]["raw"]]) > 5]
            sm_sd = [deg(np.std(v)) for n in names if len(v := [F[i]["smooth"]["r_" + n] for i in still if "r_" + n in F[i]["smooth"]]) > 5]
            if raw_sd:
                print(f"  {grp:15s} jitter raw {np.median(raw_sd):4.1f} deg -> after filter {np.median(sm_sd):4.1f} deg")
        palm = np.array([sim[i]["palm"] for i in still[len(still) // 4:]])   # skip the first moments (settling)
        wob = np.linalg.norm(palm - palm.mean(0), axis=1)
        print(f"  ROBOT PALM WOBBLE: typical {100 * np.median(wob):.1f} cm, max {100 * wob.max():.1f} cm   (blocks are 4 cm)")

    print("\n[fist]  how closed the robot's right hand gets (robot max 1.57; needs ~1.2 to hold a block)")
    fists, opens = by("fists"), still
    for n in FINGERS + ("thumb", "thumb_opp"):
        key = "r_" + n
        raw_open = [F[i]["raw_hand"][key] for i in opens if key in F[i]["raw_hand"]]
        raw_fist = [F[i]["raw_hand"][key] for i in fists if key in F[i]["raw_hand"]]
        tgt_fist = [F[i]["raw"][key] for i in fists if key in F[i]["raw"]]
        if raw_fist:
            flag = "" if n.startswith("thumb") else ("  OK" if pct(tgt_fist, 90) >= GRIP_NEEDED else "  <-- too weak to hold")
            print(f"  {n:9s} raw open {pct(raw_open, 50):4.2f}  raw fist {pct(raw_fist, 90):4.2f}  -> robot target at fist {pct(tgt_fist, 90):4.2f}{flag}")

    print("\n[pinch]  gap between the robot's thumb tip and index tip (pads touch at ~1.7 cm centre-to-centre)")
    pinch = by("pinch")
    if pinch:
        gaps = [sim[i]["pinch_gap"] for i in pinch[len(pinch) // 3:]]
        tg = lambda k: pct([F[i]["raw"].get(k, np.nan) for i in pinch], 50)  # noqa: E731
        print(f"  robot gap {100 * np.median(gaps):.1f} cm   (best the robot hand can do: ~0.5 cm)")
        print(f"  your pinch mapped to: index {tg('r_index'):.2f}  thumb {tg('r_thumb'):.2f}  opp {tg('r_thumb_opp'):.2f}  "
              f"index_spread {tg('r_index_spread'):.2f}")
        print("  (the robot touches at index 1.05, thumb 0.50, opp 0.94, index_spread 0.35)")

    print("\n[touch]  distance from the robot's hand to its own head while you touch yours (0-1.5 cm = touching)")
    for tag, i0, what in (("nose", 2, "index fingertip"), ("head", 0, "palm")):
        idx = by(tag)[len(by(tag)) // 2:]
        if idx:
            part, any_ = [100 * sim[i]["head_gap"][i0] for i in idx], [100 * sim[i]["head_gap"].min() for i in idx]
            felt = np.mean([F[i]["space"]["touch"]["right"] > 0.5 for i in idx if "space" in F[i]] or [np.nan])
            print(f"  {tag:5s} {what} {np.median(part):5.1f} cm, closest part {np.median(any_):5.1f} cm, recognised as touching {100 * felt:.0f}% of the time")

    print("\n[reach]  palm down at the table line")
    sp = [F[i]["space"] for i in reach if F[i].get("space") and F[i]["space"]["distance"]]
    if sp:
        print(f"  you sit {100 * np.median([s['distance'] for s in sp]):.0f} cm from the camera, reach is stretched x{np.median([s['stretch'] for s in sp]):.1f} "
              f"(2.5 or more: sit back or tilt the screen forward)")
        print(f"  right hand inside the picture {100 * np.mean([s['in_view']['right'] for s in sp]):.0f}% of the time, "
              f"robot's palm got down to {100 * min(sim[i]['palm'][2] for i in reach):.0f} cm (table top 104, blocks up to 108)")
    if reach:
        fr = [F[i]["raw"]["r_forearm_rot"] for i in reach if "r_forearm_rot" in F[i]["raw"]]
        if fr:
            print(f"  forearm twist median {deg(np.median(fr)):.0f} deg; at its +-90 deg limit in {100 * np.mean(np.abs(fr) > 1.55):.0f}% of frames")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=("holistic", "split"), default="holistic")
    ap.add_argument("--report", help="re-print the report for a saved recording")
    args = ap.parse_args()
    data = json.loads(Path(args.report).read_text(encoding="utf-8")) if args.report else record(args)
    report(data)


if __name__ == "__main__":
    main()
