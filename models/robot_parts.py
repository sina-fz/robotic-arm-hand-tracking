"""The robot's industrial design: every visible part, built with shells.py.

Design rules (from looking at how current humanoids are designed, see PLAN.md Phase 7):
  * matte pearl shells over a graphite structure - two tones, no glowing strips
  * the shells stop short of every joint; what moves is dark and recessed
  * every edge is rounded, every seam is a real gap you can see into
  * human proportions, and a calm dark face that doesn't pretend to be a person

LOOK maps a body name to its parts: [(mesh name, material), ...]. Arm parts are drawn for
the RIGHT arm in that body's own frame (limb pointing down -z, +x forward, outside = -y,
palm facing +y); build_model.py mirrors them for the left arm.
None of this affects physics: the parts have no mass and touch nothing.
"""
from __future__ import annotations

import math

import numpy as np

from shells import Loft, Mesh, disc, lathe, rounded_box

PARTS: dict[str, Mesh] = {}
LOOK: dict[str, list[tuple[str, str]]] = {}
# Thin covers lying on a solid part. The part below already casts their shadow; if they cast one
# too, they speckle themselves with it.
NO_SHADOW = {"chest_front", "rib_front", "chest_back", "vents", "pelvis_seam", "face", "lenses", "upper_seam",
             "forearm_inlay", "hand_back", "palm_grip"}


def add(body: str, name: str, mesh: Mesh, material: str) -> None:
    PARTS[name] = mesh
    LOOK.setdefault(body, []).append((name, material))


def cap(radius, height, **kw) -> Mesh:
    """Joint cover facing the outside (-y)."""
    return disc(radius, height, **kw).turned("x", 90)


# ---------------------------------------------------------------------------
# torso (world frame, z = height above the floor)
# ---------------------------------------------------------------------------
CHEST = Loft(
    # z     front  back   side   side   square
    (1.170, 0.082, 0.078, 0.112, 0.112, 2.5),
    (1.215, 0.096, 0.086, 0.126, 0.126, 2.6),
    (1.290, 0.112, 0.096, 0.146, 0.146, 2.7),
    (1.360, 0.114, 0.102, 0.160, 0.160, 2.7),
    (1.415, 0.098, 0.096, 0.158, 0.158, 2.6),
    (1.452, 0.074, 0.082, 0.118, 0.118, 2.4),
    (1.478, 0.056, 0.064, 0.074, 0.074, 2.2),
)
PELVIS = Loft(
    (0.905, 0.066, 0.066, 0.078, 0.078, 2.4),
    (0.945, 0.086, 0.084, 0.108, 0.108, 2.6),
    (1.000, 0.092, 0.088, 0.120, 0.120, 2.6),
    (1.040, 0.084, 0.080, 0.112, 0.112, 2.5),
)
WAIST = Loft(
    (1.020, 0.074, 0.070, 0.100, 0.100, 2.4),
    (1.105, 0.068, 0.064, 0.090, 0.090, 2.3),
    (1.190, 0.074, 0.070, 0.102, 0.102, 2.4),
)


def ribs(loft: Loft, count: int, depth: float, around=40) -> Mesh:
    """Soft bellows cover: the loft with gentle ripples along z."""
    z = np.linspace(loft.lo, loft.hi, count * 6 + 1)
    amp = depth * (0.5 + 0.5 * np.cos(2 * math.pi * count * (z - loft.lo) / (loft.hi - loft.lo)))
    rows = loft.section(z)
    rows[:, :4] -= amp[:, None]
    return Loft(*[tuple([zz, *r]) for zz, r in zip(z, rows)]).solid(around=around, along=len(z), bottom=("edge", .002), top=("edge", .002))


add("torso", "chest_core", CHEST.solid(around=40, along=12, inset=0.005, bottom=("edge", 0.012), top=("edge", 0.008)), "graphite")
# shells: a chest plate, a separate rib plate below it, and one back plate; the gaps are real
PLATE = dict(edge=0.003, rings=11, around=96, sink=0.006)
add("torso", "chest_front", CHEST.panel((-83, 83), (1.268, 1.466), thick=0.0035, corner=0.034, **PLATE), "shell")
add("torso", "rib_front", CHEST.panel((-83, 83), (1.177, 1.2635), thick=0.0022, corner=0.020, **PLATE), "shell")
add("torso", "chest_back", CHEST.panel((97, 263), (1.177, 1.466), thick=0.003, corner=0.034, **PLATE), "shell")
# cooling slots on the ribs: small, dark, functional
add("torso", "vents", sum((CHEST.panel((a - 7, a + 7), (1.2125, 1.2185), thick=0.0028, corner=0.003, edge=0.0004, rings=1, around=24, sink=0.001)
                           + CHEST.panel((a - 7, a + 7), (1.2275, 1.2335), thick=0.0028, corner=0.003, edge=0.0004, rings=1, around=24, sink=0.001)
                           for a in (-52, 52)), Mesh(np.zeros((0, 3)), np.zeros((0, 3), int))), "graphite")
add("torso", "waist", ribs(WAIST, 9, 0.005), "fabric")
add("torso", "pelvis", PELVIS.solid(around=48, along=12, bottom=("edge", 0.022), top=("edge", 0.010)), "shell")
add("torso", "pelvis_seam", PELVIS.panel((-14, 14), (0.930, 1.022), thick=0.0012, corner=0.012, edge=0.001, sink=0.002, rings=4, around=40), "graphite")
# shoulder motors: fixed to the chest, the arm pods turn around them
add("torso", "shoulder_motor", sum((lathe([(0, -0.030), (0.043, -0.030), (0.043, 0.010), (0.041, 0.012), (0.036, 0.012), (0.036, 0.045), (0, 0.045)])
    .turned("x", 90 * s).moved(y=-0.150 * s, z=1.42) for s in (1, -1)), Mesh(np.zeros((0, 3)), np.zeros((0, 3), int))), "graphite")
# pedestal
add("torso", "column", Loft((0.045, 0.050, 0.050, 0.060, 0.060, 2.6), (0.12, 0.040, 0.040, 0.050, 0.050, 2.5),
                            (0.60, 0.037, 0.037, 0.046, 0.046, 2.4), (0.84, 0.042, 0.042, 0.052, 0.052, 2.4),
                            (0.925, 0.060, 0.060, 0.072, 0.072, 2.4)).solid(around=40, along=20), "graphite")
add("torso", "base", lathe([(0, 0.006), (0.232, 0.006), (0.238, 0.010), (0.240, 0.018), (0.238, 0.026), (0.230, 0.032),
                            (0.150, 0.042), (0.080, 0.050), (0, 0.050)], around=96), "shell")
add("torso", "base_foot", lathe([(0, 0), (0.225, 0), (0.225, 0.008), (0, 0.008)], around=72), "rubber")
# neck: fixed soft collar
add("torso", "collar", lathe([(0, 1.462), (0.058, 1.462), (0.058, 1.474), (0.055, 1.480), (0.050, 1.483), (0.047, 1.489),
                              (0.049, 1.493), (0.045, 1.499), (0.047, 1.503), (0.043, 1.508), (0, 1.508)]), "fabric")

# ---------------------------------------------------------------------------
# head (origin = neck joint, face toward +x)
# ---------------------------------------------------------------------------
HEAD = Loft(
    (0.040, 0.052, 0.046, 0.046, 0.046, 2.3, 0.012),
    (0.066, 0.074, 0.062, 0.062, 0.062, 2.4, 0.010),
    (0.105, 0.087, 0.080, 0.074, 0.074, 2.4, 0.006),
    (0.150, 0.090, 0.092, 0.079, 0.079, 2.4, 0.002),
    (0.185, 0.086, 0.092, 0.077, 0.077, 2.3, 0.000),
)
add("head", "neck", lathe([(0, -0.010), (0.038, -0.010), (0.040, 0.0), (0.038, 0.008), (0.036, 0.013), (0.038, 0.018), (0.036, 0.024),
                           (0.038, 0.030), (0.037, 0.040), (0.037, 0.070), (0, 0.070)]), "fabric")
add("head", "helmet", HEAD.solid(bottom=("edge", 0.016), top=("dome", 0.056), around=64, along=22), "shell")
add("head", "face", HEAD.panel((-64, 64), (0.074, 0.186), thick=0.0014, corner=0.036, edge=0.0012, rings=11, around=80), "visor")
# two camera lenses behind the visor: this robot's job is perception
LENS = disc(0.0085, 0.0022, edge=0.0008, groove=(0.0058, 0.0012, 0.0008)).turned("y", 90)
EYE = HEAD.at(math.radians(18), 0.140) + 0.0010 * HEAD.normal(math.radians(18), np.array(0.140))
add("head", "lenses", LENS.turned("z", 16).moved(*EYE) + LENS.turned("z", -16).moved(EYE[0], -EYE[1], EYE[2]), "lens")
# side sensor caps, flush with the shell
add("head", "ears", disc(0.021, 0.006, dish=0.001).turned("x", 90).moved(-0.006, -0.0745, 0.128)
    + disc(0.021, 0.006, dish=0.001).turned("x", -90).moved(-0.006, 0.0745, 0.128), "graphite")

# ---------------------------------------------------------------------------
# arm
# ---------------------------------------------------------------------------
UPPER = Loft(
    (-0.226, 0.037, 0.039, 0.035, 0.038, 2.3),
    (-0.170, 0.042, 0.042, 0.038, 0.042, 2.3),
    (-0.100, 0.050, 0.049, 0.043, 0.050, 2.2),
    (-0.045, 0.058, 0.057, 0.049, 0.059, 2.1),
    (0.000, 0.061, 0.060, 0.052, 0.062, 2.0),
)
add("upper_arm", "upper_core", Loft((-0.300, 0.028, 0.028, 0.028, 0.028, 2.4), (-0.262, 0.031, 0.031, 0.030, 0.030, 2.4),
                                    (-0.215, 0.033, 0.034, 0.031, 0.034, 2.3)).solid(around=26, along=5), "graphite")
add("upper_arm", "upper_shell", UPPER.solid(bottom=("edge", 0.005), top=("dome", 0.058), around=44, along=14), "shell")
add("upper_arm", "shoulder_cap", cap(0.024, 0.006, dish=0.0012).moved(y=-0.0580), "graphite")
add("upper_arm", "upper_seam", UPPER.panel((-128, -52), (-0.205, -0.100), thick=0.0010, corner=0.014, edge=0.0008, sink=0.002, rings=5, around=44), "shell_dark")
# elbow motor: a drum on the elbow axis with a cover on each side
add("upper_arm", "elbow_drum", lathe([(0, -0.031), (0.0345, -0.031), (0.036, -0.0295), (0.036, 0.0295), (0.0345, 0.031), (0, 0.031)])
    .turned("x", 90).moved(z=-0.30), "graphite")
add("upper_arm", "elbow_caps", cap(0.029, 0.0075, dish=0.0012, groove=(0.020, 0.0012, 0.001)).moved(y=-0.030, z=-0.30)
    + cap(0.029, 0.0075, dish=0.0012, groove=(0.020, 0.0012, 0.001)).turned("z", 180).moved(y=0.030, z=-0.30), "shell")

FOREARM = Loft(
    (-0.226, 0.0265, 0.0265, 0.0235, 0.0250, 2.4),
    (-0.180, 0.0310, 0.0310, 0.0270, 0.0290, 2.4),
    (-0.120, 0.0390, 0.0390, 0.0350, 0.0380, 2.3),
    (-0.075, 0.0425, 0.0425, 0.0385, 0.0415, 2.2),
    (-0.050, 0.0400, 0.0400, 0.0370, 0.0390, 2.1),
)
add("forearm", "forearm_core", Loft((-0.262, 0.0200, 0.0200, 0.0200, 0.0200, 2.0), (-0.215, 0.0225, 0.0225, 0.0205, 0.0205, 2.2),
                                    (-0.060, 0.0290, 0.0290, 0.0290, 0.0290, 2.0), (-0.020, 0.0250, 0.0250, 0.0250, 0.0250, 2.0)).solid(around=26, along=5), "graphite")
add("forearm", "forearm_shell", FOREARM.solid(bottom=("edge", 0.004), top=("edge", 0.016), around=44, along=16), "shell")
add("forearm", "forearm_inlay", FOREARM.panel((52, 128), (-0.200, -0.078), thick=0.0010, corner=0.013, edge=0.0008, sink=0.002, rings=5, around=44), "fabric")
add("forearm", "wrist_ring", lathe([(0.018, -0.2395), (0.0235, -0.2395), (0.0243, -0.2385), (0.0243, -0.2325), (0.0235, -0.2315), (0.018, -0.2315)]), "metal")

# ---------------------------------------------------------------------------
# hand
# ---------------------------------------------------------------------------
PALM = Loft(
    (-0.100, 0.0405, 0.0405, 0.0118, 0.0135, 3.2),
    (-0.075, 0.0425, 0.0420, 0.0128, 0.0160, 3.0),
    (-0.045, 0.0400, 0.0385, 0.0130, 0.0165, 2.8),
    (-0.018, 0.0290, 0.0280, 0.0130, 0.0150, 2.6),
    (-0.004, 0.0235, 0.0235, 0.0130, 0.0140, 2.4),
)
add("hand", "wrist_ball", lathe([(0.0205 * math.sin(a), -0.0205 * math.cos(a)) for a in np.linspace(0, math.pi, 13)]), "graphite")
add("hand", "palm_core", PALM.solid(bottom=("edge", 0.005), top=("edge", 0.004), around=40, along=7, inset=0.0008), "graphite")
add("hand", "hand_back", PALM.panel((-171, -9), (-0.0935, -0.012), thick=0.0014, corner=0.012, edge=0.0014, rings=7, around=56), "shell")
add("hand", "palm_grip", PALM.panel((16, 164), (-0.092, -0.022), thick=0.0024, corner=0.012, edge=0.0014, rings=5, around=48), "rubber")


def phalanx(r: float, tip: bool) -> tuple[Mesh, Mesh]:
    """One finger segment of length 1 (scaled in the XML): graphite/rubber inside, shell on the back."""
    pad = Loft((-1.0, r * .90, r * .90, r * .98, r * .45, 2.5), (-0.5, r * .96, r * .96, r * .98, r * .45, 2.5), (0.0, r * .94, r * .94, r * .90, r * .45, 2.4))
    back = Loft((-1.0, r * .97, r * .97, r * .16, r * 1.02, 2.6), (-0.5, r * 1.03, r * 1.03, r * .18, r * 1.06, 2.6), (0.0, r * 1.00, r * 1.00, r * .16, r * 1.04, 2.6))
    return pad, back


FINGER_R = (0.0092, 0.0086, 0.0080)
THUMB_R = (0.0105, 0.0098, 0.0090)


def segment(name: str, r: float, length: float, tip: bool, thumb: bool) -> None:
    def squeeze(loft: Loft, lo: float, hi: float) -> Loft:
        z = lo + (loft.z + 1.0) * (hi - lo)
        return Loft(*[tuple([a, *b]) for a, b in zip(z, loft.rows)])
    pad, back = phalanx(r, tip)
    end = -length - (0.0030 if tip else -0.0015)
    inner = squeeze(pad, end + (r * 0.8 if tip else 0), 0.0).solid(bottom=("dome", r * 0.8) if tip else ("edge", 0.002), top=("edge", 0.002), around=18, along=2)
    shell_lo = -length + (0.0022 if tip else 0.0040)
    outer = squeeze(back, shell_lo + (r * 0.55 if tip else 0), -0.0012).solid(
        bottom=("dome", r * 0.55) if tip else ("edge", 0.0022), top=("edge", 0.0022), around=20, along=2)
    pin = lathe([(0, -r * .90), (r * .66, -r * .90), (r * .74, -r * .82), (r * .74, r * .82), (r * .66, r * .90), (0, r * .90)], around=16).turned("y", 90)
    inner_all = inner
    if thumb:   # the thumb bends toward -x, so its back faces +x
        inner_all, outer, pin = (m.turned("z", 90) for m in (inner_all, outer, pin))
    PARTS[name + "_in"], PARTS[name + "_out"], PARTS[name + "_pin"] = inner_all, outer, pin


THUMB_LEN = (0.040, 0.030, 0.018)
for i in range(3):
    segment(f"thumb{i + 1}", THUMB_R[i], THUMB_LEN[i], tip=(i == 2), thumb=True)
    LOOK[f"thumb_{i + 1}"] = [(f"thumb{i + 1}_pin", "graphite"), (f"thumb{i + 1}_in", "rubber" if i == 2 else "graphite"), (f"thumb{i + 1}_out", "shell")]
add("thumb_base", "thumb_root", Loft((-0.016, 0.0108, 0.0108, 0.0108, 0.0108, 2.2), (0.0, 0.0128, 0.0128, 0.0125, 0.0125, 2.1),
                                     (0.010, 0.0120, 0.0120, 0.0115, 0.0115, 2.1)).solid(top=("dome", 0.006), around=24, along=5), "graphite")


def finger_parts(name: str, lengths: tuple[float, float, float]) -> None:
    """Parts for one finger (called by build_model.py with its real segment lengths)."""
    for i in range(3):
        segment(f"{name}{i + 1}", FINGER_R[i], lengths[i], tip=(i == 2), thumb=False)
        LOOK[f"{name}_{i + 1}"] = [(f"{name}{i + 1}_pin", "graphite"), (f"{name}{i + 1}_in", "rubber" if i == 2 else "graphite"),
                                   (f"{name}{i + 1}_out", "shell")]


# ---------------------------------------------------------------------------
# workbench and objects (scene only); sizes come from build_model.py
# ---------------------------------------------------------------------------
def bench_parts(half_x: float, half_y: float, top_z: float) -> None:
    """Origin = centre of the tabletop surface."""
    add("table", "bench_top", rounded_box(half_x, half_y, 0.013, 0.004).moved(z=-0.013), "bench")
    add("table", "bench_edge", rounded_box(half_x - 0.012, half_y - 0.012, 0.012, 0.003).moved(z=-0.038), "graphite")
    legs = Mesh(np.zeros((0, 3)), np.zeros((0, 3), int))
    for sy in (-1, 1):
        y = sy * (half_y - 0.075)
        h = 0.5 * (top_z - 0.05 - 0.024)
        legs += rounded_box(0.036, 0.022, h, 0.006).moved(y=y, z=-0.05 - h)                 # post
        legs += rounded_box(half_x + 0.03, 0.028, 0.012, 0.006).moved(y=y, z=-top_z + 0.012)   # foot
        legs += rounded_box(half_x - 0.03, 0.022, 0.012, 0.005).moved(y=y, z=-0.060)           # arm under the top
    add("table", "bench_legs", legs, "graphite")


def tray(half: float, wall: float, height: float) -> Mesh:
    m = rounded_box(half + wall, half + wall, 0.003, 0.0025).moved(z=0.003)
    for dx, dy, sx, sy in ((half, 0, wall, half + wall), (-half, 0, wall, half + wall), (0, half, half + wall, wall), (0, -half, half + wall, wall)):
        m += rounded_box(sx, sy, height / 2, 0.0035).moved(dx, dy, height / 2)
    return m


def can(radius: float, half_h: float) -> Mesh:
    r, h = radius, half_h
    return lathe([(0, -h + .002), (r - .005, -h + .002), (r - .004, -h), (r - .0022, -h), (r, -h + .004), (r, h - .006), (r - .0025, h - .0015),
                  (r - .0030, h), (r - .0045, h), (r - .0055, h - .0028), (0, h - .0028)], around=48)
