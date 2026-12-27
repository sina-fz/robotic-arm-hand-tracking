"""Can a person at a laptop pick things up with the robot? The whole chain, without a camera.

    python scripts/check_pick.py

A made-up person (scripts/check_space.py) sits 75 cm from the webcam, watches the robot and steers its
hand to each object like you would: a bit late, not exactly, and with a hand that looks up to 12% too big
or small. Then they close the hand, lift, and open it. Runs landmarks -> space.py -> filter -> physics,
with and without the grasp help (armsim/assist.py).
"""
from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

DT = 0.08                 # the tracker gives about 12 updates per second
VIEW = dict(distance=0.75, camera_up=0.0, tilt=math.radians(6))


def attempt(job: tuple) -> dict:
    """One try. miss = how far beside the object (metres) the person closes the hand on purpose."""
    name, help_on, bias, seed, miss = job
    import check_space as C
    from armsim import space as S
    from armsim.assist import GraspAssist
    from armsim.filters import JointFilter
    from armsim.sim import SCENE_PATH, ArmSim

    fist = {"index": 1.45, "middle": 1.45, "ring": 1.45, "pinky": 1.45, "thumb": 0.8, "thumb_opp": 1.0}
    rng, person = np.random.default_rng(seed), C.PEOPLE["average"]
    arm = ArmSim(SCENE_PATH, ready=True)
    limits = {n: (arm.ctrl_low[i], arm.ctrl_high[i]) for i, n in enumerate(arm.actuator_names)}
    copy, smooth, helper = S.SpatialRetargeter(limits), JointFilter(), GraspAssist(arm, on=help_on)
    d = arm.data
    side = "right" if d.body(name).xpos[1] <= 0 else "left"
    flip, p = np.array([1, 1 if side == "right" else -1, 1]), side[0] + "_"
    z0 = d.body(name).xpos[2]
    top = z0 - S.TABLE_TOP                                        # half its height
    hand, closed, late, t = np.array([0.26, -0.12, 0.08]), 0.0, [], 0.0
    out = {"name": name, "help": help_on, "miss": miss, "lifted": 0.0, "unseen": 0}
    while t < 10.5:
        t += DT
        q = {k: C.OPEN[k] + closed * (v - C.OPEN[k]) for k, v in fist.items()}
        g = person._hand(hand, (0, 0, 1), (1, 0.1, 0), q)
        goals = (g, None) if side == "right" else (None, g)
        frame = person.landmarks(*goals, rng=rng, size_noise=0.02, size_bias=bias, **VIEW)
        out["unseen"] += not frame.hands
        copy.now = t
        raw = copy(frame)
        arm.set_targets(smooth(raw, t) if raw else {})
        while d.time < t:
            helper.update()
            arm.step(0.02)
        late.append((S.hand_in_room(d, p)[0] * flip, d.body(name).xpos * flip))
        palm, thing = late[max(len(late) - 4, 0)]                  # people react a quarter of a second late
        if t < 6:                                                 # over it, then down, correcting by eye
            goal = thing + [0, miss, top + (0.02 if t > 3 else 0.08)]
            err = goal - palm + rng.normal(0, 0.004, 3)
            step = 0.22 * err / [1.5, 1.3, copy.map.stretch]
            img = person.landmarks(*goals, always=True, **VIEW).hands[side].image
            if img[:, 1].max() > 0.97:                            # at the bottom edge of the picture: not lower
                step[2] = max(step[2], 0.005)
            if (img[:, 0].min() < 0.03 or img[:, 0].max() > 0.97) and step[1] < 0:      # nor further out
                step[1] = 0.0
            hand = np.clip(hand + step, [0.05, -0.5, -0.6], [0.55, 0.25, 0.4])
        elif t < 7:
            closed = min((t - 6) / 0.4, 1.0)
        elif t < 8.5:
            hand = hand + [0, 0, 0.05 * DT]
        elif t < 8.6:
            out["lifted"] = 100 * (d.body(name).xpos[2] - z0)
        else:
            closed = max(1 - (t - 8.6) / 0.4, 0.0)
    out["after"] = 100 * (d.body(name).xpos[2] - z0)
    return out


def main() -> int:
    from models.build_model import OBJECT_NAMES
    jobs = [(n, True, b, i, 0.0) for i, b in enumerate((0.88, 1.0, 1.12)) for n in OBJECT_NAMES]
    jobs += [(n, True, 1.0, 0, 0.14) for n in ("block_blue", "ball")] + [(n, False, 1.0, 1, 0.0) for n in OBJECT_NAMES]
    with ProcessPoolExecutor(max_workers=4) as pool:
        done = list(pool.map(attempt, jobs))
    bad = 0
    print("Picking things up with the grasp help on (3 tries each):")
    for n in OBJECT_NAMES:
        r = [x for x in done if x["name"] == n and x["help"] and not x["miss"]]
        ok = sum(x["lifted"] > 4 for x in r)
        let_go = sum(x["lifted"] > 4 and x["after"] < x["lifted"] - 3 for x in r)
        bad += ok < 3 or let_go < ok
        print(f"  {'PASS' if ok == 3 and let_go == ok else 'FAIL'}  {n:12s} picked up {ok}/3 (lifted {min(x['lifted'] for x in r):.0f}-{max(x['lifted'] for x in r):.0f} cm), "
              f"let go {let_go}/{ok}, hand out of the picture in {sum(x['unseen'] for x in r)} frames")
    far = [x for x in done if x["miss"]]
    bad += any(x["lifted"] > 1 for x in far)
    print(f"  {'PASS' if all(x['lifted'] <= 1 for x in far) else 'FAIL'}  closing the hand 14 cm beside an object doesn't grab it")
    off = [x for x in done if not x["help"]]
    print(f"For comparison, help off (friction only): {sum(x['lifted'] > 4 for x in off)}/{len(off)} picked up")
    print("\nAll pick-up checks passed." if not bad else f"\n{bad} pick-up checks FAILED.")
    return 1 if bad else 0


if __name__ == "__main__":
    start = time.time()
    code = main()
    print(f"({time.time() - start:.0f} s)")
    sys.exit(code)
