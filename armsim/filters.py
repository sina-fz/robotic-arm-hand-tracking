"""Phase 4: smoothing for noisy joint targets.

One Euro filter (Casiez et al., CHI 2012): a low-pass filter whose cutoff rises
with speed.
  * holding still -> heavy smoothing, so no jitter
  * moving fast   -> light smoothing, so little lag
Tuning: lower `min_cutoff` = smoother at rest; higher `beta` = less lag when moving.
Our angles are in radians, so beta must be fairly large (~3) for the "loosen up when
moving" part to kick in. With beta 0.5 the filter added ~50-90 ms of lag.
"""
from __future__ import annotations

import math


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.5, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: float | None = None
        self.dx = 0.0
        self.t: float | None = None

    def __call__(self, x: float, t: float) -> float:
        if self.x is None or self.t is None or t <= self.t:
            self.x, self.t = x, t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        self.dx += _alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += _alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


class JointFilter:
    """One Euro per joint, plus an optional speed limit (rad/s).

    The speed limit is OFF by default: a fast human flick reaches ~15 rad/s, and an 8 rad/s cap
    added ~27 ms of lag on fast moves. Turn it on (set it to the servo's real top speed) when
    driving physical hardware.
    """

    def __init__(self, min_cutoff: float = 0.5, beta: float = 3.0, max_speed: float | None = None,
                 per_joint_cutoff: dict[str, float] | None = None):
        self.params = (min_cutoff, beta)
        self.per_joint_cutoff = per_joint_cutoff or {}
        self.max_speed = max_speed
        self.filters: dict[str, OneEuro] = {}
        self.last: dict[str, float] = {}
        self.last_t: float | None = None

    def __call__(self, targets: dict[str, float], t: float) -> dict[str, float]:
        dt = 0.0 if self.last_t is None else max(t - self.last_t, 0.0)
        out = {}
        for name, value in targets.items():
            f = self.filters.get(name)
            if f is None:
                f = self.filters[name] = OneEuro(self.per_joint_cutoff.get(name, self.params[0]), self.params[1])
            v = f(value, t)
            if self.max_speed and name in self.last and dt > 0:
                step = self.max_speed * dt
                v = min(max(v, self.last[name] - step), self.last[name] + step)
            out[name] = self.last[name] = v
        self.last_t = t
        return out

    def set_cutoffs(self, per_joint_cutoff: dict[str, float]) -> None:
        """Change smoothing per joint (e.g. after calibration) without losing filter state."""
        self.per_joint_cutoff = dict(per_joint_cutoff)
        for name, f in self.filters.items():
            f.min_cutoff = self.per_joint_cutoff.get(name, self.params[0])
