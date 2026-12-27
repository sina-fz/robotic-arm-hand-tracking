"""Grasp help: close your hand near an object and it stays in the robot's hand until you open yours.

One webcam can't tell the depth of your hand better than about 8 cm, and you can't feel the block, so
holding things with friction alone (scripts/check_grasp.py shows the robot hand CAN do it) is very hard
to steer. With the help on, a soft invisible link (a MuJoCo "weld") ties the object to the palm while
your hand is closed. It is still a simulation of a grasp, not a real one: the app always shows whether
the help is on, and g switches it off.
"""
from __future__ import annotations

import mujoco
import numpy as np

from armsim.space import PALM, hand_in_room

CLOSED, OPENED = 0.45, 0.25      # how far your fingers must close to grab / open to let go (1 = fist)
REACH = 0.045                    # the hand may miss the object's surface by this much
DRAW_IN = 0.25                   # seconds to pull it into the palm


class GraspAssist:
    def __init__(self, arm, on: bool = True):
        self.arm, self.on = arm, on
        m = arm.model
        names = [m.body(m.jnt_bodyid[j]).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.objects = {n: float(m.geom(n).size[m.geom(n).size > 0].min()) for n in names}      # half thickness
        self.held: dict[str, str | None] = {"r_": None, "l_": None}
        self.ready = {"r_": False, "l_": False}      # must open the hand before it can grab (again)
        self.since = {"r_": 0.0, "l_": 0.0}
        self.start: dict[str, np.ndarray] = {}

    def toggle(self) -> None:
        self.on = not self.on
        self.drop()

    def drop(self) -> None:
        for p in self.held:
            self._let_go(p)

    def closed(self, p: str) -> float:
        """How closed the hand is meant to be (0 open, 1 fist). A pinch counts as closed too."""
        q = self.arm.data.ctrl
        at = lambda n: float(q[self.arm._act_index[p + n]]) / 1.57  # noqa: E731
        fist = (at("index") + at("middle") + at("ring")) / 3
        pinch = min(at("index"), at("thumb") * 2, at("thumb_opp") * 1.2)
        return max(fist, pinch)

    def update(self) -> None:
        """Call once per drawn frame, after setting the targets."""
        if not self.on:
            return
        d = self.arm.data
        for p in ("r_", "l_"):
            grip, name = self.closed(p), self.held[p]
            if name is not None:
                if grip < OPENED:
                    self._let_go(p)
                else:
                    self._draw_in(p, name)
            elif grip < OPENED:
                self.ready[p] = True
            elif grip > CLOSED and self.ready[p]:
                self.ready[p] = False                # one try per closing: no vacuum cleaner
                hand = hand_in_room(d, p)
                R = d.body(p + "hand").xmat.reshape(3, 3)
                m = 1 if p == "r_" else -1
                spots = np.array([hand[0] + R @ [0.0, m * 0.02, -0.02], 0.5 * (hand[1] + hand[2])])   # in the palm, in a pinch
                gap = {n: float(np.linalg.norm(spots - d.body(n).xpos, axis=1).min()) - r
                       for n, r in self.objects.items() if n not in self.held.values()}
                best = min(gap, key=gap.get, default=None)
                if best is not None and gap[best] < REACH:
                    self._grab(p, best)

    # -- the invisible link ------------------------------------------------------
    def _pose_in_hand(self, p: str, name: str) -> tuple[np.ndarray, np.ndarray]:
        d = self.arm.data
        hand, obj = d.body(p + "hand"), d.body(name)
        back, quat = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(back, hand.xquat)
        mujoco.mju_mulQuat(quat, back, obj.xquat)
        return hand.xmat.reshape(3, 3).T @ (obj.xpos - hand.xpos), quat

    def _grab(self, p: str, name: str) -> None:
        pos, quat = self._pose_in_hand(p, name)
        eq = self.arm.model.equality(f"hold_{p}{name}").id
        data = self.arm.model.eq_data[eq]
        data[:3], data[3:6], data[6:10] = 0, pos, quat
        self.arm.data.eq_active[eq] = 1
        self.held[p], self.start[p], self.since[p] = name, pos, self.arm.data.time

    def _draw_in(self, p: str, name: str) -> None:
        """Slide the object against the palm, so it doesn't float next to the hand."""
        t = min((self.arm.data.time - self.since[p]) / DRAW_IN, 1.0)
        m = 1 if p == "r_" else -1
        goal = np.array([0.0, m * (0.0165 + self.objects[name]), PALM[2] - 0.015])
        u = t * t * (3 - 2 * t)
        self.arm.model.eq_data[self.arm.model.equality(f"hold_{p}{name}").id][3:6] = (1 - u) * self.start[p] + u * goal

    def _let_go(self, p: str) -> None:
        if self.held[p] is not None:
            self.arm.data.eq_active[self.arm.model.equality(f"hold_{p}{self.held[p]}").id] = 0
            self.held[p] = None
        self.ready[p] = False
