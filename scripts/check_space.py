"""Does the robot's hand end up where the person's hand is? (no camera needed)

    python scripts/check_space.py            # all checks
    python scripts/check_space.py --old      # also show the old joint-angle copying, to compare

A made-up person, shaped differently from the robot, sits in front of a made-up webcam. The
landmarks get the faults we measured on real pictures: the body model puts every raised hand
~26 cm in front of the shoulders whatever it really does, and hand sizes are noisy.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from armsim import ArmSim  # noqa: E402
from armsim import space as S  # noqa: E402
from armsim.retarget import Retargeter  # noqa: E402
from armsim.sim import SCENE_PATH  # noqa: E402
from armsim.tracking import (  # noqa: E402
    L_EAR, L_ELBOW, L_HIP, L_SHOULDER, L_WRIST, NOSE, R_EAR, R_ELBOW, R_HIP, R_SHOULDER, R_WRIST,
    HandData, TrackingResult,
)

unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)  # noqa: E731
TO_CAM = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float)     # ahead, left, up -> right, down, away
OPEN = {f: 0.05 for f in ("index", "middle", "ring", "pinky", "thumb")} | {"thumb_opp": 0.2}
POINT = {"index": 0.0, "middle": 1.4, "ring": 1.4, "pinky": 1.4, "thumb": 0.7, "thumb_opp": 1.0}
W, H = 1280, 720


def hand_points(q: dict[str, float]) -> np.ndarray:
    """21 landmarks in the hand's frame (robot-shaped hand; the person's is a scaled copy)."""
    pts = [np.zeros(3)]
    o = S.rot_y(-0.785) @ S.rot_x(q["thumb_opp"])
    p, R = np.array([0.04, 0.008, -0.02]) + o @ np.array([0, 0, -0.01]), o
    pts.append(p)
    for g, n in ((1.0, 0.04), (0.9, 0.03), (0.7, 0.024)):
        R = R @ S.rot_y(q["thumb"] * g)
        p = p + R @ np.array([0, 0, -n])
        pts.append(p)
    for f in ("index", "middle", "ring", "pinky"):
        x, z, lengths = S.FINGER_BASE[f]
        p, R = np.array([x, 0, z]), np.eye(3)
        pts.append(p)
        for g, n in zip((1, 1, 0.8), lengths):
            R = R @ S.rot_x(q[f] * g)
            p = p + R @ np.array([0, 0, -n])
            pts.append(p)
    return np.array(pts)


class Person:
    """Shoulder-centred frame: x ahead, y left, z up. The right hand is described; the left mirrors it."""

    def __init__(self, shoulder=0.165, upper=0.285, fore=0.25, hand=0.94, head_up=0.235, size=1.0):
        self.shoulder, self.upper, self.fore, self.hand = shoulder * size, upper * size, fore * size, hand * size
        self.head = np.array([0.03, 0.0, head_up * size])
        self.half = S.YOUR_HEAD * size

    def palm_on(self, spot, fingers):
        """Flat hand on the head at direction `spot`. Returns palm position, hand axes, finger angles."""
        n = unit(spot)
        s = self.head + n * self.half / np.linalg.norm(n)     # near enough to the surface point
        k = np.linalg.norm((s - self.head) / self.half)
        s = self.head + (s - self.head) / k
        return self._hand(s, unit((s - self.head) / self.half ** 2), fingers, OPEN)

    @staticmethod
    def _hand(palm, normal, fingers, q):
        y = -np.asarray(normal, float)                         # the palm looks into the surface
        down = np.asarray(fingers, float)
        down = unit(down - np.dot(down, y) * y)
        R = np.column_stack([np.cross(y, -down), y, -down])
        return np.asarray(palm, float), R, q

    def fingertip_on(self, spot, direction):
        s = self.head + unit(spot) * self.half
        s = self.head + (s - self.head) / np.linalg.norm((s - self.head) / self.half)
        down, side = unit(direction), np.array([0, 1.0, 0])
        y = unit(np.cross(np.cross(down, side), down))
        R = np.column_stack([np.cross(y, -down), y, -down])
        tip = R @ (hand_points(POINT)[8] - S.PALM) * self.hand
        return s - tip, R, POINT

    def landmarks(self, right, left=None, distance=0.75, camera_up=0.2, tilt=0.0, rng=None, size_noise=0.0, size_bias=1.0, always=False) -> TrackingResult:
        """`distance` = webcam to shoulders; `camera_up` = webcam above the shoulders (metres)."""
        pose = np.zeros((33, 3))
        vis = np.ones(33)
        world_hands, ahead = {}, {}
        for sign, goal, (sh, el, wr, idx, pky) in ((1, right, (R_SHOULDER, R_ELBOW, R_WRIST, 20, 18)),
                                                  (-1, left, (L_SHOULDER, L_ELBOW, L_WRIST, 19, 17))):
            mir = np.array([1, sign, 1])
            s0 = np.array([0, -self.shoulder, 0])
            if goal is None:      # arm hanging down, out of the picture
                pose[sh], pose[el], pose[wr] = s0 * mir, (s0 + [0, 0, -self.upper]) * mir, (s0 + [0, 0, -self.upper - self.fore]) * mir
                pose[idx] = pose[pky] = pose[wr]
                vis[[el, wr]] = 0.1
                continue
            palm, R, q = goal
            pts = (hand_points(q) - S.PALM) @ R.T * self.hand + palm
            wrist = pts[0]
            to = wrist - s0
            r = min(np.linalg.norm(to), 0.999 * (self.upper + self.fore))
            ax = unit(to)
            a = (self.upper ** 2 - self.fore ** 2 + r * r) / (2 * r)
            out = np.array([0.3, -0.6, -0.7])
            elbow = s0 + a * ax + math.sqrt(max(self.upper ** 2 - a * a, 0)) * unit(out - np.dot(out, ax) * ax)
            pose[sh], pose[el], pose[wr] = s0 * mir, elbow * mir, wrist * mir
            pose[idx], pose[pky] = pts[5] * mir, pts[17] * mir
            name = "right" if sign == 1 else "left"
            world_hands[name], ahead[name] = pts * mir, wrist[0]
        k = self.half / S.YOUR_HEAD
        pose[NOSE] = self.head + [0.115 * k[0], 0, -0.02]
        pose[L_EAR], pose[R_EAR] = self.head + [0.0, 0.075, 0], self.head + [0.0, -0.075, 0]
        pose[L_HIP], pose[R_HIP] = [0, 0.1, -0.5], [0, -0.1, -0.5]
        vis[[L_HIP, R_HIP]] = 0.1
        face = np.zeros((478, 3))
        for i, c in {234: (0.02, -0.07, 0), 454: (0.02, 0.07, 0), 10: (0.075, 0, 0.07), 152: (0.075, 0, -0.115), 13: (0.09, 0, -0.06), 14: (0.09, 0, -0.065)}.items():
            face[i] = self.head + np.array(c) * k

        cam_at = np.array([distance, 0.0, camera_up])
        Rc = S.rot_x(-tilt) @ TO_CAM                          # + = webcam looks up
        f = 0.5 * W / math.tan(S.CAMERA_FOV / 2)

        def shoot(p):
            c = (np.atleast_2d(p) - cam_at) @ Rc.T
            z = np.maximum(c[:, 2], 0.05)
            return np.column_stack([(c[:, 0] * f / z + W / 2) / W, (c[:, 1] * f / z + H / 2) / H, c[:, 2] * f / z.mean() / W]), c

        hands = {}
        for name, pts in world_hands.items():
            img, c = shoot(pts)
            if not always and ((img[:, 1] > 1.0).mean() > 0.3 or (np.abs(img[:, 0] - 0.5) > 0.5).mean() > 0.3 or (img[:, 1] < 0).mean() > 0.3):
                vis[R_WRIST if name == "right" else L_WRIST] = 0.3     # out of the picture: not tracked
                continue
            # The depth fault: the hand looks a bit too big or small in the picture for where it is.
            # (Scaling the 3D hand instead would test nothing, space.py brings that to a fixed size.)
            g = size_bias * (1.0 + (rng.normal(0, size_noise) if rng is not None else 0.0))
            touching = img[8] if (right if name == "right" else left)[2] is POINT else img[[0, 5, 9, 13, 17]].mean(0)
            img = touching + (img - touching) * [g, g, 1]
            hands[name] = HandData(image=img, world=c - c.mean(0))
        img, _ = shoot(pose)
        world = pose.copy()
        for name, wr, el in (("right", R_WRIST, R_ELBOW), ("left", L_WRIST, L_ELBOW)):
            if name in ahead:
                world[wr, 0] = 0.26 + 0.1 * (ahead[name] - 0.26)       # what the body model really does
        hip = world[[L_HIP, R_HIP]].mean(0)
        return TrackingResult(0, img, (world - hip) @ Rc.T, vis, hands, shoot(face)[0], W, H)


# ---------------------------------------------------------------------------
class Robot:
    """Joint targets -> where the robot's right or left hand really is (MuJoCo), held still."""

    def __init__(self):
        self.arm = ArmSim(SCENE_PATH)
        self.m, self.d = self.arm.model, self.arm.data
        self.limits = {n: (self.arm.ctrl_low[i], self.arm.ctrl_high[i]) for i, n in enumerate(self.arm.actuator_names)}

    def pose(self, q: dict[str, float]) -> None:
        import mujoco
        for n, v in q.items():
            v = float(np.clip(v, *self.limits[n]))
            b = n[2:]
            if b in ("index", "middle", "ring", "pinky"):
                for s, g in (("_1", 1.0), ("_2", 1.0), ("_3", 0.8)):
                    self.d.joint(n + s).qpos = v * g
            elif b == "thumb":
                for s, g in (("_1", 1.0), ("_2", 0.9), ("_3", 0.7)):
                    self.d.joint(n + s).qpos = v * g
            else:
                self.d.joint(n).qpos = v
        mujoco.mj_kinematics(self.m, self.d)

    def hand(self, p="r_") -> np.ndarray:
        return S.hand_in_room(self.d, p)

    def over_head(self, pts) -> np.ndarray:
        b = self.d.body("head")
        return (pts - b.xpos) @ b.xmat.reshape(3, 3) - S.HEAD_CENTRE


def run(ret, person, robot, goals, frames=12, seed=0, **kw):
    """Hold a pose for a few frames (so filters settle), return the robot's hand points for it."""
    rng = np.random.default_rng(seed)
    q = {}
    for i in range(frames):
        ret.now = getattr(ret, "clock", 0.0) + 0.05
        ret.clock = ret.now
        q.update(ret(person.landmarks(*goals, rng=rng, **kw)))
    robot.pose(q)
    return q


PEOPLE = {"average": Person(), "tall, long arms": Person(0.18, 0.31, 0.275, 1.0, 0.25, 1.05), "small": Person(0.15, 0.255, 0.225, 0.88, 0.215, 0.96)}


def touches(p: Person):
    return {
        "side of the head": p.palm_on((0.1, -1, 0.1), (0, 0, 1)),
        "cheek": p.palm_on((0.75, -0.65, -0.35), (0, 0, 1)),
        "forehead": p.palm_on((1, -0.1, 0.6), (0, 1, 0.2)),
        "top of the head": p.palm_on((0.15, -0.1, 1), (0.1, 1, 0)),
        "finger on the nose": p.fingertip_on((1, 0, -0.15), (-0.6, 0.35, 0.75)),
        "finger on the lips": p.fingertip_on((1, 0, -0.5), (-0.3, 0.35, 0.9)),
        "finger on the temple": p.fingertip_on((0.35, -1, 0.3), (-0.3, 0.75, 0.6)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", action="store_true")
    args = ap.parse_args()
    robot, bad = Robot(), 0

    def new(**kw):
        return S.SpatialRetargeter(robot.limits, **kw)

    def report(ok, text):
        nonlocal bad
        bad += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")

    print("1. Touching the head: gap between the robot's hand and its own head, and how far off the spot")
    spots: dict[str, list] = {}
    hidden = set()
    for person in PEOPLE.values():
        for dist in (0.55, 0.75, 1.0):
            for name, goal in touches(person).items():
                for side in ("right", "left"):
                    goals = (goal, None) if side == "right" else (None, goal)
                    for mode in ("new", "old") if args.old else ("new",):
                        robot.pose({n: 0.0 for n in robot.limits})
                        if not person.landmarks(*goals, distance=dist, camera_up=0.2).hands:
                            hidden.add((name, dist))        # too close: that hand is outside the picture
                            continue
                        run(new() if mode == "new" else Retargeter(robot.limits), person, robot, goals, distance=dist, camera_up=0.2, size_noise=0.06)
                        hand = robot.hand(side[0] + "_")
                        rel, g = robot.over_head(hand), S.head_gap(robot.d, hand)
                        i = 2 if name.startswith("finger") else 0           # the part that should touch
                        palm, R, q = goal
                        pts = palm if i == 0 else palm + R @ (hand_points(q)[8] - S.PALM) * person.hand
                        want = (pts - person.head) / person.half * S.ROBOT_HEAD * [1, 1 if side == "right" else -1, 1]
                        spots.setdefault((name, mode), []).append((100 * g.min(), 100 * np.linalg.norm(rel[i] - want)))
    for name in touches(Person()):
        for mode in ("new", "old") if args.old else ("new",):
            a = np.array(spots[name, mode])
            text = f"{name:22s} {mode}  gap {np.median(a[:, 0]):5.1f} cm (worst {a[:, 0].max():5.1f}, deepest {a[:, 0].min():5.1f})   off the spot {np.median(a[:, 1]):5.1f} cm (worst {a[:, 1].max():5.1f})"
            if mode == "new":
                # beside and above the head only depth says WHERE along the head: that's the camera's weak spot
                near = 7 if name in ("side of the head", "top of the head") else 3
                report(np.median(a[:, 0]) < 1.5 and a[:, 0].max() < 3 and a[:, 0].min() > -1.0 and np.median(a[:, 1]) < near, text)
            else:
                print("        " + text)
    print("        (hand outside the picture, so not tested: " + (", ".join(f"{n} at {100 * d:.0f} cm" for n, d in sorted(hidden)) or "none") + ")")

    print("   ... and with your hand looking up to 24% too small or too big ALL the time (1 picture in 20 is that bad)")
    person = PEOPLE["average"]
    for name in ("finger on the lips", "finger on the nose", "cheek", "forehead"):
        i, ahead, gaps = 2 if name.startswith("finger") else 0, [], []
        for dist in (0.75, 1.0):
            for bias in (0.76, 0.88, 1.0, 1.12):
                run(new(), person, robot, (touches(person)[name], None), distance=dist, camera_up=0.2, size_bias=bias)
                hand = robot.hand()
                ahead.append(100 * robot.over_head(hand)[i][0])
                if bias <= 1:              # looks bigger = seems closer to the camera: not touching is a fair guess then
                    gaps.append(100 * S.head_gap(robot.d, hand).min())
        report(min(ahead) > 1 and max(gaps) < 1.5, f"{name:22s} touches (gap {max(gaps):.1f} cm at most) and never ends up behind the head (at least {min(ahead):.1f} cm in front of its middle)")

    print("2. The table: can you reach everything on it with your hand still in the picture?")
    from models.build_model import BIN, OBJECTS
    spots2 = [(o[0], o[3], S.TABLE_TOP + 0.06) for o in OBJECTS] + [("bin", (BIN["x"], BIN["y"]), S.TABLE_TOP + 0.13)]
    p = PEOPLE["average"]
    # (what, webcam to shoulders, webcam above shoulders, tilted up by degrees, must everything be reachable?)
    for what, dist, cam_up, tilt, must in (("laptop, close", 0.60, 0.0, 6, False), ("laptop, arm's length", 0.75, 0.0, 6, True),
                                           ("sitting back", 1.0, 0.05, 6, True), ("webcam on a monitor", 0.80, 0.25, -10, True)):
        shown, off, reach, see = 0, [], [], dict(distance=dist, camera_up=cam_up, tilt=math.radians(tilt))
        for name, (x, y), z in spots2:
            side = "right" if y <= 0 else "left"
            goal = np.array([x, y if side == "right" else -y, z])
            r = new()
            hand, best = np.array([0.24, -0.12, 0.10]), (9.0, None, False)
            for _ in range(22):                             # the person watches the robot and corrects
                g = p._hand(hand, (0, 0, 1), (1, 0.1, 0), OPEN)
                goals = (g, None) if side == "right" else (None, g)
                img = p.landmarks(*goals, always=True, **see).hands[side].image[:, :2]
                inside = bool((img > 0).all() and (img < 1).all())
                if not inside:                              # went out of the picture: back toward its middle
                    c = img.mean(0) - 0.5
                    hand = hand + [-0.02, 0.03 * np.sign(c[0]) * (abs(c[0]) > 0.25) * (-1 if side == "right" else 1), 0.03 * np.sign(c[1])]
                    continue
                run(r, p, robot, goals, frames=4, **see)
                err = goal - robot.hand(side[0] + "_")[0] * [1, 1 if side == "right" else -1, 1]
                if np.linalg.norm(err) < best[0]:
                    best = (float(np.linalg.norm(err)), hand.copy(), inside)
                if best[0] < 0.015:
                    break
                hand = np.clip(hand + 0.6 * err / [1.5, 1.3, max(r.map.stretch, 1)], [0.05, -0.5, -0.6], [0.5, 0.2, 0.4])
            shown += best[0] < 0.03
            off.append(100 * best[0])
            if best[1] is not None:
                reach.append(100 * best[1][0])
        text = (f"{what:22s} {100 * dist:3.0f} cm: {shown}/{len(spots2)} things reachable without leaving the picture (closest {max(off):.1f} cm, "
                f"your hand {min(reach, default=0):.0f}-{max(reach, default=0):.0f} cm ahead, stretch x{r.map.stretch:.1f}{'' if r.map.table_in_view else ', says: sit back'})")
        if must:
            report(shown == len(spots2), text)
        else:                                               # too close is fine as long as the app says so
            report(shown == len(spots2) or not r.map.table_in_view, text)

    print("3. Smooth: slow sweep table -> chest -> cheek -> top of the head -> out -> table")
    a = [p._hand((0.30, -0.12, 0.02), (0, 0, 1), (1, 0.1, 0), OPEN), p._hand((0.22, -0.05, 0.06), (1, 0, 0), (0, 0.6, 0.8), OPEN),
         touches(p)["cheek"], touches(p)["top of the head"], p._hand((0.35, -0.35, 0.1), (-1, 0, 0), (0, 0, 1), OPEN)]
    a.append(a[0])
    for noise, limit in ((0.0, 30), (0.04, 45)):
        r, rng, prev, jump, moved, n = new(), np.random.default_rng(1), None, {}, [], 0
        for g0, g1 in zip(a, a[1:]):
            for u in np.linspace(0, 1, 30, endpoint=False):
                R = g0[1] + u * (g1[1] - g0[1])
                U, _, V = np.linalg.svd(R)
                g = (g0[0] + u * (g1[0] - g0[0]), U @ V, OPEN)
                n += 1
                r.now = n * 0.05
                q = r(p.landmarks(g, None, distance=0.95, camera_up=0.12, rng=rng, size_noise=noise))
                assert "r_elbow" in q, f"hand left the picture at frame {n}"
                if prev:
                    for k in q:
                        if k[2:] in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow"):
                            jump[k] = max(jump.get(k, 0), abs(math.degrees(q[k] - prev.get(k, q[k]))))
                robot.pose(q)
                h = robot.hand()[0]
                moved.append(h)
                prev = {**(prev or {}), **q}
        step = 100 * np.linalg.norm(np.diff(moved, axis=0), axis=1)
        worst = max(jump, key=jump.get)
        report(jump[worst] < limit and step.max() < 15, f"hand size noise {100 * noise:.0f}%: biggest step in one frame {jump[worst]:.0f} deg ({worst[2:]}), hand {step.max():.1f} cm (usual {np.median(step):.1f} cm)")

    print("4. Hands together: palms that meet in front of you")
    for what, limit, spots4 in (("at chest height", 2.5, ((0.25, -0.03), (0.3, 0.0), (0.33, -0.05))),
                                ("right under the chin (may count as touching it)", 6, ((0.25, 0.08), (0.3, 0.12), (0.2, 0.05)))):
        gaps = []
        for x, z in spots4:
            g = p._hand((x, -0.002, z), (0, -1, 0), (0.5, 0, 0.85), OPEN)
            run(new(), p, robot, (g, g), distance=0.9, camera_up=0.0, tilt=math.radians(4), size_noise=0.04)
            gaps.append(100 * np.linalg.norm(robot.hand("r_")[0] - robot.hand("l_")[0]))
        report(max(gaps) < limit, f"{what}: robot's palms {max(gaps):.1f} cm apart at most")

    print("5. Hand hidden or gone: the arm must hold, not swing away")
    r = new()
    g = touches(p)["cheek"]
    before = run(r, p, robot, (g, None), distance=0.75, camera_up=0.2)
    gone = p.landmarks(g, None, distance=0.75, camera_up=0.2)
    gone.hands = {}
    gone.pose_visibility[R_WRIST] = 0.2
    r.now = r.clock + 0.05
    report(not any(k.startswith("r_") for k in r(gone)), "no new arm targets when the hand is lost")
    for what, part, lost in (("hand lost every 3rd frame", "hands", lambda i: i % 3 == 0), ("hand lost for 2 s", "hands", lambda i: 15 <= i < 40),
                             ("face hidden for 2 s", "face_image", lambda i: 15 <= i < 40)):
        r, moved, gaps, rng = new(), [], [], np.random.default_rng(0)
        for i in range(50):                             # finger on the lips, wrist still seen
            frame = p.landmarks(touches(p)["finger on the lips"], None, distance=0.75, camera_up=0.2, rng=rng, size_noise=0.03)
            if lost(i):
                setattr(frame, part, {} if part == "hands" else None)
            r.now = i * 0.08
            robot.pose(r(frame))
            moved.append(robot.hand()[0])
            gaps.append(100 * S.head_gap(robot.d, robot.hand()).min())
        step = 100 * np.linalg.norm(np.diff(moved[9:], axis=0), axis=1).max()
        report(step < 2 and max(gaps[9:]) < 2, f"{what}, wrist still seen: finger stays on the lips (jumps {step:.1f} cm, gap {max(gaps[9:]):.1f} cm at most)")

    r = new()
    lost_elbow = p.landmarks(g, None, distance=0.75, camera_up=0.2)
    lost_elbow.pose_visibility[R_ELBOW] = 0.05
    r.now = 0.1
    q = r(lost_elbow)
    report("r_elbow" in q and "r_index" in q, "elbow out of the picture: arm and fingers still follow")
    del before
    return finish(bad)


def finish(bad: int) -> int:
    print("\nAll space checks passed." if not bad else f"\n{bad} space checks FAILED.")
    return 1 if bad else 0


if __name__ == "__main__":
    start = time.time()
    code = main()
    print(f"({time.time() - start:.0f} s)")
    sys.exit(code)
