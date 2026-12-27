"""A tiny CAD toolkit (numpy only) for the robot's outer shells.

Four ways to make a part, all returning a Mesh:

  Loft.solid()   smooth body through a list of cross-sections (limbs, chest, head, fingers)
  Loft.panel()   thin cover lying ON a loft, with rounded corners and edges (visor, chest plate)
  lathe()        a profile spun around an axis (joint caps, neck, base)
  rounded_box()  a box with real rounded edges (table, blocks, bin)

Two things make shapes look manufactured instead of "made of primitives":
  * every edge has a small radius, so it catches a highlight
  * normals are smooth across curves but split at sharp creases (Mesh.obj)

Units are metres. Meshes are only for looks: the physics keeps using simple hidden shapes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# mesh container
# ---------------------------------------------------------------------------
@dataclass
class Mesh:
    v: np.ndarray   # (n, 3) points
    f: np.ndarray   # (m, 3) triangles, counter-clockwise seen from outside
    n: np.ndarray | None = None   # (n, 3) exact surface directions where known, else 0 0 0

    def __post_init__(self):
        if self.n is None:
            self.n = np.zeros_like(self.v)

    def __add__(self, other: "Mesh") -> "Mesh":
        return Mesh(np.vstack([self.v, other.v]), np.vstack([self.f, other.f + len(self.v)]), np.vstack([self.n, other.n]))

    def moved(self, x=0.0, y=0.0, z=0.0) -> "Mesh":
        return Mesh(self.v + np.array([x, y, z]), self.f, self.n)

    def turned(self, axis: str, deg: float) -> "Mesh":
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        R = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
             "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
        return Mesh(self.v @ np.array(R).T, self.f, self.n @ np.array(R).T)

    def volume(self) -> float:
        a, b, c = (self.v[self.f[:, i]] for i in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)

    def obj(self, crease_deg: float = 38.0) -> str:
        """Wavefront text with per-corner normals: smooth, except across creases.
        Where a part knows its exact surface direction, that is used instead of the average of
        the triangles (long thin triangles would show up as faint scratches)."""
        # merge points that coincide (seams, cap centres), drop triangles that collapse
        key = np.round(self.v, 6)
        pts, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        exact = np.zeros_like(pts)
        known = np.einsum("ij,ij->i", self.n, self.n) > 0.5
        exact[inv[known]] = self.n[known]
        f = inv[self.f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        a, b, c = pts[f[:, 0]], pts[f[:, 1]], pts[f[:, 2]]
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n, axis=1)
        keep = area > 1e-12
        f, n, area = f[keep], n[keep], area[keep]
        unit = n / area[:, None]
        # pair up all triangles that share a point, average those within the crease angle
        corner_v, corner_f = f.reshape(-1), np.repeat(np.arange(len(f)), 3)
        order = np.argsort(corner_v, kind="stable")
        starts = np.searchsorted(corner_v[order], np.arange(len(pts) + 1))
        count = np.diff(starts)[corner_v]
        me = np.repeat(np.arange(len(corner_v)), count)
        step = np.arange(len(me)) - np.repeat(np.cumsum(count) - count, count)
        other = corner_f[order[starts[corner_v[me]] + step]]
        ok = np.einsum("ij,ij->i", unit[corner_f[me]], unit[other]) > math.cos(math.radians(crease_deg))
        acc = np.zeros((len(corner_v), 3))
        np.add.at(acc, me[ok], n[other[ok]])
        acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-20
        use = np.einsum("ij,ij->i", unit[corner_f], exact[corner_v]) > math.cos(math.radians(crease_deg))
        acc[use] = exact[corner_v[use]]
        vn, vn_i = np.unique(np.round(acc, 3), axis=0, return_inverse=True)
        fn = vn_i.reshape(-1, 3)
        out = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in pts]
        out += [f"vn {x:.3f} {y:.3f} {z:.3f}" for x, y, z in vn]
        out += [f"f {i + 1}//{p + 1} {j + 1}//{q + 1} {k + 1}//{r + 1}" for (i, j, k), (p, q, r) in zip(f, fn)]
        return "\n".join(out) + "\n"


def _grid_faces(rows: int, cols: int) -> np.ndarray:
    """Triangles joining `rows` rings of `cols` points (each ring closes on itself)."""
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(cols), indexing="ij")
    a, b = i * cols + j, i * cols + (j + 1) % cols
    c, d = a + cols, b + cols
    return np.stack([np.stack([a, b, d], -1), np.stack([a, d, c], -1)], 2).reshape(-1, 3)


def _outward(m: Mesh) -> Mesh:
    return m if m.volume() > 0 else Mesh(m.v, m.f[:, ::-1], m.n)


def _pchip(x: np.ndarray, y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Smooth curve through points that never overshoots them (monotone cubic)."""
    h, d = np.diff(x), np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    m[0], m[-1] = d[0], d[-1]
    if len(x) > 2:
        w1, w2 = (2 * h[1:] + h[:-1])[:, None], (h[1:] + 2 * h[:-1])[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            hm = (w1 + w2) / (w1 / d[:-1] + w2 / d[1:])
        m[1:-1] = np.where(d[:-1] * d[1:] > 0, hm, 0.0)
    k = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(h) - 1)
    s = ((t - x[k]) / h[k])[:, None]
    hk = h[k][:, None]
    return ((1 + 2 * s) * (1 - s) ** 2 * y[k] + s * (1 - s) ** 2 * hk * m[k]
            + s * s * (3 - 2 * s) * y[k + 1] + s * s * (s - 1) * hk * m[k + 1])


# ---------------------------------------------------------------------------
# lofts
# ---------------------------------------------------------------------------
class Loft:
    """Smooth surface along z through cross-sections.

    Each section is (z, front, back, side+, side-, squareness[, shift_x[, shift_y]]):
      front/back = reach toward +x / -x, side+/side- = reach toward +y / -y,
      squareness = 2 for an ellipse, 3-4 for a soft rectangle.
    Angles are measured from +x (front) toward +y.
    """

    def __init__(self, *sections):
        s = np.array([tuple(r) + (0.0,) * (8 - len(r)) for r in sections], float)
        s = s[np.argsort(s[:, 0])]
        self.z, self.rows = s[:, 0], s[:, 1:]

    @property
    def lo(self) -> float:
        return float(self.z[0])

    @property
    def hi(self) -> float:
        return float(self.z[-1])

    def section(self, z) -> np.ndarray:
        return _pchip(self.z, self.rows, np.clip(np.atleast_1d(np.asarray(z, float)), self.lo, self.hi))

    @staticmethod
    def _ring(sec: np.ndarray, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x, y of the outline at angle th (broadcast over sections)."""
        c, s = np.cos(th), np.sin(th)
        a = np.where(c >= 0, sec[..., 0], sec[..., 1])
        b = np.where(s >= 0, sec[..., 2], sec[..., 3])
        n = sec[..., 4]
        a, b = np.maximum(a, 1e-6), np.maximum(b, 1e-6)
        r = (np.abs(c / a) ** n + np.abs(s / b) ** n) ** (-1.0 / n)
        return sec[..., 5] + r * c, sec[..., 6] + r * s

    def at(self, th, z) -> np.ndarray:
        th, z = np.broadcast_arrays(np.asarray(th, float), np.asarray(z, float))
        sec = self.section(z.reshape(-1))
        x, y = self._ring(sec, th.reshape(-1))
        return np.column_stack([x, y, z.reshape(-1)]).reshape(z.shape + (3,))

    def normal(self, th, z) -> np.ndarray:
        e = 1e-4
        z = np.clip(z, self.lo + e, self.hi - e)
        n = np.cross(self.at(th + e, z) - self.at(th - e, z), self.at(th, z + e) - self.at(th, z - e))
        return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-20)

    def solid(self, bottom=("edge", 0.004), top=("edge", 0.004), around=56, along=26, inset=0.0) -> Mesh:
        """Closed body. Each end is ("edge", radius) = flat with a rounded rim,
        or ("dome", height) = closes in a smooth dome. `inset` shrinks the whole body."""
        th = np.linspace(0, 2 * math.pi, around, endpoint=False)
        rings = []

        def end(kind, size, z, sign):
            sec = self.section(z)[0].copy()
            out = []
            steps = (3 if size < 0.0065 else 5) if kind == "edge" else (6 if size < 0.012 else 12)
            for ph in np.linspace(0, math.pi / 2, steps + 1)[1:]:
                r = sec.copy()
                if kind == "edge":
                    r[:4] = np.maximum(sec[:4] - inset - size * (1 - math.cos(ph)), 1e-5)
                else:
                    r[:4] = np.maximum((sec[:4] - inset) * math.cos(ph), 1e-5)
                x, y = self._ring(r, th)
                out.append(np.column_stack([x, y, np.full(around, z + sign * size * math.sin(ph))]))
            last = out[-1]
            out.append(np.tile([sec[5], sec[6], last[0, 2]], (around, 1)))   # close to the centre
            return out

        lo, hi = self.lo, self.hi
        b, t = bottom, top
        z0, z1 = (lo + b[1] if b[0] == "edge" else lo), (hi - t[1] if t[0] == "edge" else hi)
        rings += end(b[0], b[1], z0, -1)[::-1]
        for z in np.linspace(z0, z1, along):
            r = self.section(z)[0].copy()
            r[:4] = np.maximum(r[:4] - inset, 1e-5)
            x, y = self._ring(r, th)
            rings.append(np.column_stack([x, y, np.full(around, z)]))
        rings += end(t[0], t[1], z1, +1)
        return _outward(Mesh(np.vstack(rings), _grid_faces(len(rings), around)))

    def panel(self, angles, zs, thick=0.002, corner=0.012, edge=0.0015, around=72, rings=10, sink=0.003) -> Mesh:
        """A cover plate on the surface between two angles (deg) and two heights."""
        th0, th1 = np.radians(angles[0]), np.radians(angles[1])
        thc, zc = 0.5 * (th0 + th1), 0.5 * (zs[0] + zs[1])
        # real size of the patch, so the corner radius is round and not stretched
        arc = self.at(np.linspace(th0, th1, 40), zc)
        W = 0.5 * float(np.linalg.norm(np.diff(arc, axis=0), axis=1).sum())
        H = 0.5 * abs(zs[1] - zs[0])
        # walk around the rounded rectangle: points on the 4 corners AND along the 4 straight
        # edges (without those, long edges cut straight through the curved surface)
        k = max(3, around // 16)
        across, up = (max(2, round((around - 4 * k) / 2 * q / (W + H))) for q in (W, H))
        around = 4 * k + 2 * (across + up)
        quarter = (np.arange(k) + 0.5) / k * math.pi / 2
        ph, slide = [], []
        for i, edge_n in enumerate((across, up, across, up)):
            ph += [quarter + i * math.pi / 2, np.full(edge_n, (i + 1) * math.pi / 2)]
            slide += [np.ones(k), 1 - 2 * np.arange(edge_n) / max(edge_n - 1, 1)]
        ph, slide = np.concatenate(ph), np.concatenate(slide)
        corner_x = np.concatenate([np.concatenate([np.full(k, sx), sx * np.ones(n)]) for sx, n in zip((1, -1, -1, 1), (across, up, across, up))])
        corner_y = np.concatenate([np.concatenate([np.full(k, sy), sy * np.ones(n)]) for sy, n in zip((1, 1, -1, -1), (across, up, across, up))])
        on_x = np.concatenate([np.concatenate([np.zeros(k), np.full(n, float(i % 2 == 0))]) for i, n in enumerate((across, up, across, up))]) > 0
        on_y = np.concatenate([np.concatenate([np.zeros(k), np.full(n, float(i % 2 == 1))]) for i, n in enumerate((across, up, across, up))]) > 0
        fx, fy = np.where(on_x, corner_x * slide, corner_x), np.where(on_y, corner_y * slide, corner_y)

        def outline(d):   # rounded rectangle, moved inward by d
            c = max(min(corner, W, H) - d, 1e-4)
            w, h = max(W - d - c, 0), max(H - d - c, 0)
            return np.column_stack([fx * w + c * np.cos(ph), fy * h + c * np.sin(ph)])

        def place(uv, h):
            th, z = thc + uv[:, 0] / W * 0.5 * (th1 - th0), zc + uv[:, 1]
            facing.append(self.normal(th, z))
            return self.at(th, z) + facing[-1] * h

        facing: list[np.ndarray] = []

        out = [place(outline(0), -sink), place(outline(0), thick - edge)]
        for a in np.linspace(0, math.pi / 2, 5)[1:]:
            out.append(place(outline(edge * (1 - math.cos(a))), thick - edge + edge * math.sin(a)))
        # fill the middle with rings that relax from the outline into an ellipse, packed tighter
        # near the rim; keeping the sharp corners all the way in would show up as wrinkles
        inner = outline(edge)
        turn = np.arctan2(inner[:, 1] / H, inner[:, 0] / W)
        oval = np.column_stack([W * np.cos(turn), H * np.sin(turn)])
        for k in 1 - np.linspace(0, 1, rings + 1)[1:] ** 1.35:
            out.append(place(k * (k ** 1.5 * inner + (1 - k ** 1.5) * oval), thick))
        for i in range(len(out) - rings - 1):
            facing[i] = np.zeros_like(facing[i])     # sides and rounded rim: work it out from the triangles
        m = Mesh(np.vstack(out), _grid_faces(len(out), around), np.vstack(facing))
        # open at the back (hidden inside the part): orient by the outward normal instead of volume
        a, b, c = (m.v[m.f[-around * 4:, i]] for i in range(3))
        flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), np.tile(self.normal(thc, np.array(zc)), (len(a), 1))).sum() < 0
        return Mesh(m.v, m.f[:, ::-1], m.n) if flip else m


# ---------------------------------------------------------------------------
# turned parts and boxes
# ---------------------------------------------------------------------------
def sides_for(radius: float, off_by: float = 0.0001) -> int:
    """How many sides a circle needs to stay within 0.1 mm of round. Small parts get few:
    every triangle costs drawing time, and nobody can see them on a fingertip."""
    return int(np.clip(math.ceil(math.pi / math.acos(1 - off_by / max(radius, 2 * off_by))), 16, 72))


def lathe(profile, around=None, squash=1.0) -> Mesh:
    """Spin [(radius, z), ...] around z. squash < 1 flattens it front-to-back (x)."""
    p = np.array(profile, float)
    around = around or sides_for(p[:, 0].max())
    th = np.linspace(0, 2 * math.pi, around, endpoint=False)
    rings = [np.column_stack([squash * r * np.cos(th), r * np.sin(th), np.full(around, z)]) for r, z in p]
    return _outward(Mesh(np.vstack(rings), _grid_faces(len(rings), around)))


def disc(radius, height, edge=0.0015, dish=0.0, groove=None) -> Mesh:
    """Flat round cap standing on z=0 (joint covers). `dish` hollows the face, `groove` =
    (radius, width, depth) cuts a ring into it."""
    prof = [(0, 0), (radius, 0), (radius, height - edge)]
    prof += [(radius - edge * (1 - math.cos(a)), height - edge + edge * math.sin(a)) for a in np.linspace(0, math.pi / 2, 4)[1:]]
    if groove:
        gr, gw, gd = groove
        prof += [(gr + gw / 2, height), (gr + gw / 2, height - gd), (gr - gw / 2, height - gd), (gr - gw / 2, height)]
        start = gr - gw / 2
    else:
        start = radius - edge
    prof += [(start * k, height - dish * (1 - k * k)) for k in ((0.66, 0.33, 0.0) if dish else (0.0,))]
    return lathe(prof)


def rounded_box(hx, hy, hz, r=0.003, steps=4) -> Mesh:
    """Box with half-sizes hx, hy, hz and edge radius r."""
    def ticks(h):
        a = np.linspace(-math.pi / 4, math.pi / 4, steps + 1)
        t = r * np.tan(a[a >= 0])[::-1] if steps else np.zeros(1)
        return np.concatenate([-(h - r) - t, (h - r) + t[::-1]])
    half = np.array([hx, hy, hz])
    v, f, base = [], [], 0
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        tu, tw = ticks(half[u]), ticks(half[w])
        for sgn in (-1, 1):
            gu, gw = np.meshgrid(tu, tw, indexing="ij")
            p = np.zeros((gu.size, 3))
            p[:, u], p[:, w], p[:, ax] = gu.ravel(), gw.ravel(), sgn * half[ax]
            core = np.clip(p, -(half - r), half - r)
            d = p - core
            p = core + r * d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-20)
            nu, nw = len(tu), len(tw)
            i, j = np.meshgrid(np.arange(nu - 1), np.arange(nw - 1), indexing="ij")
            a = (i * nw + j).ravel()
            q = np.vstack([np.column_stack([a, a + nw, a + nw + 1]), np.column_stack([a, a + nw + 1, a + 1])])
            v.append(p)
            f.append((q if sgn > 0 else q[:, ::-1]) + base)
            base += len(p)
    return _outward(Mesh(np.vstack(v), np.vstack(f)))
