"""Generate the robot models:

    python models/build_model.py

  models/bionic_body.xml   robot only (torso, moving head, two bionic arms) - used by the tests
  models/bionic_scene.xml  robot + a table with objects to pick up         - used by the apps

Every body has two layers:
  * simple PHYSICS shapes (capsules, boxes) in hidden group 3: mass, contacts, everything the
    simulation feels
  * detailed LOOKS (meshes designed in robot_parts.py, written to models/meshes/) in group 1:
    mass 0 and no contacts, so changing the design can never change how the robot moves

Why generate the XML instead of writing it by hand? The left arm must be an EXACT
mirror image of the right arm (same joints, same sign conventions, mirrored
geometry). Writing it once and mirroring it in code guarantees that.

Mirroring rule (reflection across the body's midline, y -> -y):
  * positions:          (x, y, z)    -> (x, -y, z)
  * joint axes:         (ax, ay, az) -> (-ax, ay, -az)
    (an axis of rotation is a "pseudo-vector": under a mirror it flips the other way)
  * rotations about y (our only body euler) are unchanged.
With this rule every joint means the same thing on both arms, e.g. "abd +" raises
either arm away from the body, and "finger curl +" closes either hand.

WORLD FRAME: +x forward (the robot faces +x), +y robot's LEFT, +z up.

JOINT CONTRACT (prefix r_ = right arm, l_ = left arm; radians; same meaning on both sides)
  <s>shoulder_flex  + raise arm forward                       (outermost shoulder joint)
  <s>shoulder_abd   + raise arm sideways, away from the body
  <s>shoulder_rot   + internal rotation (bent forearm swings toward the belly)
  <s>elbow          + bend elbow
  <s>forearm_rot    + pronation (palm turns backward when the arm hangs)
  <s>wrist_flex     + bend wrist toward the palm
  <s>wrist_dev      + tilt hand toward the thumb
  <s><finger>       + curl index/middle/ring/pinky (MCP = PIP = q, DIP = 0.8 q: tendon coupling)
  <s><finger>_spread  + spread index/ring/pinky toward the thumb side (middle finger has none)
  <s>thumb_opp      + swing thumb in front of the palm
  <s>thumb          + fold thumb toward the fingers (MCP = 0.9 q, IP = 0.7 q)
  neck_yaw         + turn head to the robot's left
  neck_pitch       + look down
  neck_roll        + tilt head toward the robot's right shoulder
ZERO POSE: arms hang at the sides, palms facing the body, thumbs forward, head level and facing +x.

CONTACTS (who touches whom; MuJoCo collides two geoms if contype1 & conaffinity2 or vice versa)
  hand geoms (palm, fingers, pads)  contype 2  conaffinity 0   -> touch objects, never each other
  objects                           contype 1  conaffinity 3   -> touch hands, each other, the table
  table top, bin, floor             contype 1  conaffinity 1   -> touch objects only (hands pass
                                                                  through, so the arm never gets stuck)
  arms, torso, head                 no contacts
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robot_parts  # noqa: E402
from robot_parts import LOOK, NO_SHADOW, PARTS  # noqa: E402

MESHES = HERE / "meshes"
BODY_OUT = HERE / "bionic_body.xml"
SCENE_OUT = HERE / "bionic_scene.xml"

FINGERS = {  # name: (x position on palm, base z, segment lengths)
    "index": (0.03, -0.095, (0.042, 0.026, 0.020)),
    "middle": (0.01, -0.097, (0.046, 0.029, 0.021)),
    "ring": (-0.01, -0.095, (0.043, 0.027, 0.020)),
    "pinky": (-0.03, -0.090, (0.033, 0.020, 0.018)),
}
SPREAD_FINGERS = ("index", "ring", "pinky")
SEG_RADIUS = (0.0092, 0.0086, 0.0080)   # fingers taper toward the tip

# Table and objects (only in bionic_scene.xml). The table is within reach of both hands.
TABLE = {"x": 0.42, "half_x": 0.20, "half_y": 0.50, "top_z": 1.04}  # ~6 cm under the palm with forearms level
OBJECTS = [  # name, kind, size, position on the table (x, y), rgba
    ("block_red", "box", (0.02, 0.02, 0.02), (0.40, -0.30), "0.80 0.20 0.16 1"),
    ("block_green", "box", (0.02, 0.02, 0.02), (0.40, -0.20), "0.18 0.52 0.34 1"),
    ("block_blue", "box", (0.02, 0.02, 0.02), (0.40, -0.10), "0.16 0.36 0.68 1"),
    ("ball", "sphere", (0.03,), (0.40, 0.16), "0.93 0.62 0.14 1"),
    ("can", "cylinder", (0.025, 0.05), (0.40, 0.28), "0.78 0.79 0.80 1"),
]
OBJECT_NAMES = [o[0] for o in OBJECTS]
# Draw the visible parts that depend on sizes defined in this file.
def design_parts() -> None:
    for name, (_, _, lengths) in FINGERS.items():
        robot_parts.finger_parts(name, lengths)
    robot_parts.bench_parts(TABLE["half_x"], TABLE["half_y"], TABLE["top_z"])
    robot_parts.add("table", "tray", robot_parts.tray(BIN["half"], BIN["wall"], BIN["height"]).moved(BIN["x"] - TABLE["x"], BIN["y"], 0.0005), "tray")
    robot_parts.PARTS["block"] = robot_parts.rounded_box(0.02, 0.02, 0.02, 0.0028)
    robot_parts.PARTS["can"] = robot_parts.can(0.025, 0.05)
    robot_parts.PARTS["ball"] = robot_parts.lathe([(0.03 * robot_parts.math.sin(a), -0.03 * robot_parts.math.cos(a))
                                                   for a in robot_parts.np.linspace(0, robot_parts.math.pi, 33)])
    for name, *_ in OBJECTS:
        LOOK[name] = [("block" if name.startswith("block") else name, name)]


BIN = {"x": 0.52, "y": 0.0, "half": 0.065, "wall": 0.006, "height": 0.05}


class Side:
    """Formats geometry for one arm; the left arm mirrors the right one."""

    def __init__(self, name: str):
        self.name = name
        self.p = "r_" if name == "right" else "l_"
        self.m = 1 if name == "right" else -1   # +1 right (as designed), -1 mirrored

    def pos(self, x, y, z) -> str:
        return f"{x:g} {self.m * y:g} {z:g}"

    def axis(self, ax, ay, az) -> str:
        if self.m == 1:
            return f"{ax:g} {ay:g} {az:g}"
        return f"{-ax:g} {ay:g} {-az:g}"

    def fromto(self, a, b) -> str:
        return f"{self.pos(*a)} {self.pos(*b)}"


NO_CAST = ' castshadow="false"'


def look(body: str, ind: str, s: Side | None = None) -> str:
    """The visible parts of a body. For the left arm the same meshes are used mirrored.
    Written first in each body so the physics shapes keep their order."""
    end = "" if s is None or s.m == 1 else "_left"
    return "".join(f'\n{ind}  <geom class="look" mesh="{mesh}{end}" material="{mat}"{NO_CAST if mesh in NO_SHADOW else ""}/>' for mesh, mat in LOOK.get(body, []))


def mesh_assets(scene: bool) -> str:
    arm = {n for b, parts in LOOK.items() if b not in ("torso", "head", "table") and b not in OBJECT_NAMES for n, _ in parts}
    bench = {n for b in ("table", *OBJECT_NAMES) for n, _ in LOOK.get(b, [])}
    rows = []
    for name in PARTS:
        if name in bench and not scene:
            continue
        rows.append(f'    <mesh name="{name}" file="{name}.obj"/>')
        if name in arm:
            rows.append(f'    <mesh name="{name}_left" file="{name}.obj" scale="1 -1 1"/>')
    return "\n".join(rows)


def finger_xml(s: Side, name: str, ind: str) -> str:
    x, z0, (l1, l2, l3) = FINGERS[name]
    r1, r2, r3 = SEG_RADIUS
    curl = s.axis(1, 0, 0)
    spread = (f'\n{ind}  <joint name="{s.p}{name}_spread" class="spread" axis="{s.axis(0, -1, 0)}"/>'
              if name in SPREAD_FINGERS else "")
    return f"""{ind}<body name="{s.p}{name}_1" pos="{s.pos(x, 0, z0)}" gravcomp="1">{spread}
{ind}  <joint name="{s.p}{name}_1" class="finger" axis="{curl}"/>{look(name + "_1", ind, s)}
{ind}  <geom class="knuckle" size="{r1 + 0.0015:g}"/>
{ind}  <geom class="finger" size="{r1:g}" fromto="{s.fromto((0, 0, 0), (0, 0, -l1))}"/>
{ind}  <body name="{s.p}{name}_2" pos="{s.pos(0, 0, -l1)}" gravcomp="1">
{ind}    <joint name="{s.p}{name}_2" class="finger" axis="{curl}"/>{look(name + "_2", ind + "  ", s)}
{ind}    <geom class="knuckle" size="{r2 + 0.0012:g}"/>
{ind}    <geom class="finger" size="{r2:g}" fromto="{s.fromto((0, 0, 0), (0, 0, -l2))}"/>
{ind}    <body name="{s.p}{name}_3" pos="{s.pos(0, 0, -l2)}" gravcomp="1">
{ind}      <joint name="{s.p}{name}_3" class="finger" axis="{curl}"/>{look(name + "_3", ind + "    ", s)}
{ind}      <geom class="finger" size="{r3:g}" fromto="{s.fromto((0, 0, 0), (0, 0, -l3 + 0.006))}"/>
{ind}      <geom class="pad" size="{r3 + 0.0006:g}" pos="{s.pos(0, 0.001, -l3 + 0.005)}"/>
{ind}    </body>
{ind}  </body>
{ind}</body>"""


def arm_xml(s: Side) -> str:
    p, ind = s.p, "      "
    fingers = "\n".join(finger_xml(s, f, ind + "      ") for f in FINGERS)
    return f"""{ind}<!-- ================= {s.name.upper()} ARM ================= -->
{ind}<body name="{p}upper_arm" pos="{s.pos(0, -0.22, 1.42)}" gravcomp="1">
{ind}  <!-- Order matters: flex (outer) then abd, so the gimbal-lock pose is "arm straight out
{ind}       sideways", not "arm pointing forward" (see PLAN.md, Phase 3). -->
{ind}  <joint name="{p}shoulder_flex" class="arm" axis="{s.axis(0, -1, 0)}" range="-1.0 3.0" damping="20"/>
{ind}  <joint name="{p}shoulder_abd"  class="arm" axis="{s.axis(-1, 0, 0)}" range="-0.5 1.8" damping="20"/>
{ind}  <joint name="{p}shoulder_rot"  class="arm" axis="{s.axis(0, 0, 1)}"  range="-1.57 1.57"/>{look("upper_arm", ind, s)}
{ind}  <geom type="sphere" size="0.052"/>
{ind}  <geom type="capsule" fromto="{s.fromto((0, 0, -0.035), (0, 0, -0.26))}" size="0.041"/>
{ind}  <geom class="ring" fromto="{s.fromto((0, 0, -0.06), (0, 0, -0.07))}" size="0.043"/>
{ind}  <body name="{p}forearm" pos="{s.pos(0, 0, -0.30)}" gravcomp="1">
{ind}    <joint name="{p}elbow" class="arm" axis="{s.axis(0, -1, 0)}" range="0 2.5"/>
{ind}    <joint name="{p}forearm_rot" class="wrist" axis="{s.axis(0, 0, 1)}" range="-1.57 1.57"/>{look("forearm", ind + "  ", s)}
{ind}    <geom type="sphere" size="0.044"/>
{ind}    <geom type="capsule" fromto="{s.fromto((0, 0, -0.035), (0, 0, -0.15))}" size="0.037"/>
{ind}    <geom type="capsule" fromto="{s.fromto((0, 0, -0.15), (0, 0, -0.245))}" size="0.031"/>
{ind}    <geom class="ring" fromto="{s.fromto((0, 0, -0.235), (0, 0, -0.247))}" size="0.033"/>
{ind}    <body name="{p}hand" pos="{s.pos(0, 0, -0.27)}" gravcomp="1">
{ind}      <joint name="{p}wrist_flex" class="wrist" axis="{s.axis(1, 0, 0)}"  range="-1.2 1.2"/>
{ind}      <joint name="{p}wrist_dev"  class="wrist" axis="{s.axis(0, -1, 0)}" range="-0.5 0.4"/>{look("hand", ind + "    ", s)}
{ind}      <geom type="sphere" size="0.027"/>
{ind}      <!-- palm: wide along x (thumb side at +x), thin along y (palm faces the body) -->
{ind}      <geom name="{p}palm" class="palm" type="box" pos="{s.pos(0, 0, -0.05)}" size="0.042 0.014 0.045"/>
{ind}      <geom class="palm_pad" type="box" pos="{s.pos(0, 0.0125, -0.055)}" size="0.036 0.003 0.036"/>
{ind}      <geom type="capsule" fromto="{s.fromto((-0.041, -0.005, -0.091), (0.041, -0.005, -0.091))}" size="0.009"/>
{fingers}
{ind}      <!-- Thumb: base on the +x side of the palm, angled 45 deg forward-down. -->
{ind}      <body name="{p}thumb_base" pos="{s.pos(0.04, 0.008, -0.02)}" euler="0 -0.785 0" gravcomp="1">
{ind}        <joint name="{p}thumb_opp" class="finger" axis="{s.axis(1, 0, 0)}" range="0 1.2" damping="0.17"/>{look("thumb_base", ind + "      ", s)}
{ind}        <geom type="sphere" size="0.013"/>
{ind}        <body name="{p}thumb_1" pos="{s.pos(0, 0, -0.01)}" gravcomp="1">
{ind}          <joint name="{p}thumb_1" class="finger" axis="{s.axis(0, 1, 0)}" range="0 1.0"/>{look("thumb_1", ind + "        ", s)}
{ind}          <geom class="finger" size="0.0105" fromto="{s.fromto((0, 0, 0), (0, 0, -0.04))}"/>
{ind}          <body name="{p}thumb_2" pos="{s.pos(0, 0, -0.04)}" gravcomp="1">
{ind}            <joint name="{p}thumb_2" class="finger" axis="{s.axis(0, 1, 0)}" range="0 1.0"/>{look("thumb_2", ind + "          ", s)}
{ind}            <geom class="knuckle" size="0.0112"/>
{ind}            <geom class="finger" size="0.0098" fromto="{s.fromto((0, 0, 0), (0, 0, -0.03))}"/>
{ind}            <body name="{p}thumb_3" pos="{s.pos(0, 0, -0.03)}" gravcomp="1">
{ind}              <joint name="{p}thumb_3" class="finger" axis="{s.axis(0, 1, 0)}" range="0 1.0"/>{look("thumb_3", ind + "            ", s)}
{ind}              <geom class="finger" size="0.009" fromto="{s.fromto((0, 0, 0), (0, 0, -0.018))}"/>
{ind}              <geom class="pad" size="0.0096" pos="{s.pos(0, 0, -0.019)}"/>
{ind}            </body>
{ind}          </body>
{ind}        </body>
{ind}      </body>
{ind}    </body>
{ind}  </body>
{ind}</body>"""


def equality_xml(s: Side) -> str:
    p = s.p
    rows = []
    for f in FINGERS:
        rows.append(f'    <joint joint1="{p}{f}_2" joint2="{p}{f}_1" polycoef="0 1.0 0 0 0"/>')
        rows.append(f'    <joint joint1="{p}{f}_3" joint2="{p}{f}_1" polycoef="0 0.8 0 0 0"/>')
    rows.append(f'    <joint joint1="{p}thumb_2" joint2="{p}thumb_1" polycoef="0 0.9 0 0 0"/>')
    rows.append(f'    <joint joint1="{p}thumb_3" joint2="{p}thumb_1" polycoef="0 0.7 0 0 0"/>')
    return "\n".join(rows)


def hold_xml() -> str:
    """Links that can tie an object to a hand. All off; armsim/assist.py switches them on."""
    return "\n    <!-- grasp help, see armsim/assist.py -->" + "".join(
        f'\n    <weld name="hold_{p}{o}" body1="{p}hand" body2="{o}" active="false" solref="0.015 1"/>'
        for p in ("r_", "l_") for o in OBJECT_NAMES)


def actuator_xml(s: Side) -> str:
    p = s.p
    rows = [
        f'    <position name="{p}shoulder_flex" joint="{p}shoulder_flex" class="arm"/>',
        f'    <position name="{p}shoulder_abd"  joint="{p}shoulder_abd"  class="arm"/>',
        f'    <position name="{p}shoulder_rot"  joint="{p}shoulder_rot"  class="arm" kp="300"/>',
        f'    <position name="{p}elbow"         joint="{p}elbow"         class="arm" kp="400"/>',
        f'    <position name="{p}forearm_rot"   joint="{p}forearm_rot"   class="wrist"/>',
        f'    <position name="{p}wrist_flex"    joint="{p}wrist_flex"    class="wrist"/>',
        f'    <position name="{p}wrist_dev"     joint="{p}wrist_dev"     class="wrist"/>',
    ]
    rows += [f'    <position name="{p}{f}" joint="{p}{f}_1" class="finger"/>' for f in FINGERS]
    rows += [f'    <position name="{p}{f}_spread" joint="{p}{f}_spread" class="spread"/>' for f in SPREAD_FINGERS]
    rows += [f'    <position name="{p}thumb_opp" joint="{p}thumb_opp" class="finger"/>',
             f'    <position name="{p}thumb"     joint="{p}thumb_1"   class="finger"/>']
    return "\n".join(rows)


def object_materials() -> str:
    return "\n".join(f'    <material name="{n}" rgba="{rgba}" specular="0.25" shininess="0.35" '
                     f'roughness="{0.35 if n == "can" else 0.45}" metallic="{0.9 if n == "can" else 0}"/>' for n, _, _, _, rgba in OBJECTS)


def scene_xml() -> str:
    """Table, bin and free objects. Objects get a <freejoint/> so physics moves them."""
    t = TABLE
    top = t["top_z"]
    ind = "    "
    rows = [f"""{ind}<!-- ================= TABLE + OBJECTS ================= -->
{ind}<body name="table" pos="{t['x']} 0 {top}">{look("table", ind)}
{ind}  <geom name="table_top" class="surface" type="box" pos="0 0 -0.02" size="{t['half_x']} {t['half_y']} 0.02"/>"""]
    for lx in (-1, 1):
        for ly in (-1, 1):
            rows.append(f'{ind}  <geom type="cylinder" fromto="{lx * (t["half_x"] - 0.03):g} {ly * (t["half_y"] - 0.03):g} -0.04 '
                        f'{lx * (t["half_x"] - 0.03):g} {ly * (t["half_y"] - 0.03):g} {-top:g}" size="0.018"/>')
    b = BIN
    bx, by, h, hw, w = b["x"] - t["x"], b["y"], b["height"], b["half"], b["wall"]
    rows.append(f'{ind}  <!-- bin: drop things in here -->')
    rows.append(f'{ind}  <geom class="surface" type="box" pos="{bx:g} {by:g} 0.003" size="{hw:g} {hw:g} 0.003"/>')
    for dx, dy, sx, sy in ((hw, 0, w, hw), (-hw, 0, w, hw), (0, hw, hw, w), (0, -hw, hw, w)):
        rows.append(f'{ind}  <geom class="surface" type="box" pos="{bx + dx:g} {by + dy:g} {h / 2:g}" size="{sx:g} {sy:g} {h / 2:g}"/>')
    rows.append(f"{ind}</body>")
    for name, kind, size, (x, y), rgba in OBJECTS:
        z = top + (size[2] if kind == "box" else size[0] if kind == "sphere" else size[1]) + 0.001
        sz = " ".join(f"{v:g}" for v in size)
        # rolling resistance: without it a ball you only brush rolls off the table at constant speed
        roll = ' condim="6"' if kind == "sphere" else ""
        rows.append(f'{ind}<body name="{name}" pos="{x:g} {y:g} {z:g}">\n{ind}  <freejoint name="{name}"/>{look(name, ind)}\n'
                    f'{ind}  <geom name="{name}" class="object" type="{kind}" size="{sz}" rgba="{rgba}"{roll}/>\n{ind}</body>')
    return "\n".join(rows)


def build(scene: bool = False) -> str:
    right, left = Side("right"), Side("left")
    name = "bionic_scene" if scene else "bionic_body"
    return f"""<!-- GENERATED by models/build_model.py - edit that file, not this one. -->
<!-- Joint contract: see the docstring at the top of models/build_model.py -->
<mujoco model="{name}">
  <compiler angle="radian" autolimits="true" meshdir="meshes"/>
  <!-- elliptic friction cones + high impratio: MuJoCo's recommended settings for stable grasping -->
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>

  <!-- Settings for the studio renderer (Filament); the classic renderer ignores them. -->
  <custom>
    <text name="filament.material.base_color_type" data="srgb"/>
    <text name="filament.cg.output_color_space" data="srgb"/>
    <text name="filament.cg.tone_mapping" data="pbr_neutral"/>
    <text name="filament.shadows.type" data="pcss"/>
    <numeric name="filament.fallback.scene_light_intensity" data="80000"/>
    <numeric name="filament.fallback.environment_light_intensity" data="35000"/>
    <numeric name="filament.cg.temperature" data="-0.16"/>
    <numeric name="filament.cg.contrast" data="1.08"/>
    <numeric name="filament.cg.exposure" data="0.12"/>
  </custom>

  <visual>
    <headlight ambient="0.30 0.30 0.31" diffuse="0.22 0.22 0.22" specular="0.08 0.08 0.08"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map haze="0.25" shadowclip="0.5"/>
    <rgba haze="0.12 0.14 0.18 1"/>
    <global offwidth="1280" offheight="720" azimuth="200" elevation="-15"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.80 0.82 0.84" rgb2="0.56 0.58 0.61" width="512" height="512"/>
    <texture name="floor" type="2d" builtin="flat" rgb1="0.60 0.61 0.62" rgb2="0.60 0.61 0.62" width="1024" height="1024" mark="edge" markrgb="0.53 0.54 0.55"/>
    <material name="floor" texture="floor" texrepeat="1 1" texuniform="true" specular="0.1" shininess="0.2" roughness="0.55" metallic="0"/>
    <!-- robot -->
    <material name="shell"      rgba="0.88 0.88 0.87 1" specular="0.35" shininess="0.35" roughness="0.42" metallic="0"/>
    <material name="shell_dark" rgba="0.70 0.71 0.71 1" specular="0.3"  shininess="0.3"  roughness="0.50" metallic="0"/>
    <material name="graphite"   rgba="0.21 0.22 0.235 1" specular="0.25" shininess="0.3" roughness="0.62" metallic="0"/>
    <material name="fabric"     rgba="0.11 0.115 0.12 1" specular="0.05" shininess="0.05" roughness="0.95" metallic="0"/>
    <material name="rubber"     rgba="0.10 0.10 0.105 1" specular="0.08" shininess="0.1" roughness="0.85" metallic="0"/>
    <material name="metal"      rgba="0.66 0.67 0.69 1" specular="0.8"  shininess="0.7"  roughness="0.30" metallic="1"/>
    <material name="visor"      rgba="0.025 0.027 0.03 1" specular="0.9" shininess="0.95" reflectance="0.1" roughness="0.08" metallic="0"/>
    <material name="lens"       rgba="0.10 0.13 0.17 1" specular="1"    shininess="1"    roughness="0.05" metallic="0.5"/>
    <!-- workbench + objects -->
    <material name="bench"      rgba="0.80 0.79 0.77 1" specular="0.15" shininess="0.2" roughness="0.55" metallic="0"/>
    <material name="tray"       rgba="0.24 0.26 0.28 1" specular="0.2"  shininess="0.3" roughness="0.55" metallic="0"/>
{object_materials()}
{mesh_assets(scene)}
  </asset>

  <default>
    <!-- By default nothing collides; only hand parts and scene objects opt in (see CONTACTS above). -->
    <geom contype="0" conaffinity="0" density="500" group="3"/>
    <default class="look">
      <!-- what you see: no mass, no contacts -->
      <geom type="mesh" group="1" mass="0" contype="0" conaffinity="0"/>
    </default>
    <mesh inertia="shell"/>
    <!-- Stiff motors (fast response) with damping tuned for ~critical damping (no overshoot / shiver)
         on small target steps. Rule: if you scale kp by k, scale damping by sqrt(k).
         GRAVITY COMPENSATION (gravcomp="1" on every moving body) cancels the robot's weight,
         like a real servo controller with a gravity feed-forward term. -->
    <default class="arm">
      <joint damping="11.3" armature="0.05"/>
      <position kp="600" inheritrange="1"/>
    </default>
    <default class="wrist">
      <joint damping="1.77" armature="0.01"/>
      <position kp="60" inheritrange="1"/>
    </default>
    <default class="neck">
      <joint damping="4.5" armature="0.01"/>
      <position kp="100" inheritrange="1"/>
    </default>
    <default class="finger">
      <joint axis="1 0 0" range="0 1.57" damping="0.085" armature="0.001"/>
      <position kp="4" inheritrange="1"/>
      <geom type="capsule" contype="2" conaffinity="0" condim="4" friction="1.2 0.02 0.002"/>
    </default>
    <default class="spread">
      <joint range="-0.35 0.35" damping="0.13" armature="0.001"/>
      <position kp="4" inheritrange="1"/>
    </default>
    <default class="knuckle">
      <geom type="sphere"/>
    </default>
    <default class="pad">
      <!-- rubber fingertip pads: the grippy part -->
      <geom type="sphere"  contype="2" conaffinity="0" condim="4" friction="1.8 0.03 0.003"/>
    </default>
    <default class="palm">
      <geom contype="2" conaffinity="0" condim="4" friction="1.2 0.02 0.002"/>
    </default>
    <default class="palm_pad">
      <geom  contype="2" conaffinity="0" condim="4" friction="1.8 0.03 0.003"/>
    </default>
    <default class="ring">
      <geom type="cylinder"/>
    </default>
    <default class="surface">
      <geom contype="1" conaffinity="1" condim="3" friction="0.9 0.01 0.001"/>
    </default>
    <default class="object">
      <geom contype="1" conaffinity="3" condim="4" friction="1.0 0.02 0.002" density="400"/>
    </default>
  </default>

  <worldbody>
    <!-- One directional light only: the studio renderer supports a single one, and a second would
         silently switch off its shadows. Fill light comes from the headlight / environment map. -->
    <light name="key" pos="1.0 -0.9 3.2" dir="-0.30 0.28 -1" directional="true" castshadow="true" diffuse="0.62 0.61 0.59" specular="0.3 0.3 0.3"/>
    <geom name="floor" type="plane" size="6 6 0.1" group="0" castshadow="false" material="floor" contype="1" conaffinity="1"/>

    <!-- Stand / torso -->
    <body name="torso" pos="0 0 0">{look("torso", "    ")}
      <geom type="cylinder" fromto="0 0 0 0 0 0.02" size="0.22"/>
      <geom type="cylinder" fromto="0 0 0.02 0 0 1.05" size="0.045"/>
      <geom type="ellipsoid" pos="0 0 1.24" size="0.115 0.2 0.25"/>
      <geom type="ellipsoid" pos="0.055 0 1.27" size="0.07 0.13 0.15"/>
      <geom type="box" pos="0.118 0 1.3" size="0.004 0.05 0.012"/>
      <geom type="capsule" fromto="0 -0.17 1.42 0 0.17 1.42" size="0.035"/>

      <!-- Head on a 3-joint neck (yaw, pitch, roll) -->
      <body name="head" pos="0 0 1.50" gravcomp="1">
        <joint name="neck_yaw"   class="neck" axis="0 0 1" range="-1.4 1.4"/>
        <joint name="neck_pitch" class="neck" axis="0 1 0" range="-0.8 0.9"/>
        <joint name="neck_roll"  class="neck" axis="1 0 0" range="-0.6 0.6"/>{look("head", "      ")}
        <geom type="capsule" fromto="0 0 -0.03 0 0 0.05" size="0.033"/>
        <geom type="ellipsoid" pos="0 0 0.13" size="0.1 0.088 0.11"/>
        <!-- visor + eyes show which way the head faces -->
        <geom type="ellipsoid" pos="0.07 0 0.14" size="0.04 0.072 0.03"/>
        <geom type="box" pos="0.105 0 0.14" size="0.004 0.055 0.009"/>
        <geom type="cylinder" fromto="0 -0.088 0.13 0 -0.096 0.13" size="0.022"/>
        <geom type="cylinder" fromto="0 0.088 0.13 0 0.096 0.13" size="0.022"/>
      </body>

{arm_xml(right)}

{arm_xml(left)}
    </body>
{scene_xml() if scene else ""}
  </worldbody>

  <!-- Finger coupling: middle and tip joints follow the base joint (tendon-driven fingers). -->
  <equality>
{equality_xml(right)}
{equality_xml(left)}{hold_xml() if scene else ""}
  </equality>

  <actuator>
    <position name="neck_yaw"   joint="neck_yaw"   class="neck"/>
    <position name="neck_pitch" joint="neck_pitch" class="neck"/>
    <position name="neck_roll"  joint="neck_roll"  class="neck"/>
{actuator_xml(right)}
{actuator_xml(left)}
  </actuator>
</mujoco>
"""


if __name__ == "__main__":
    design_parts()
    MESHES.mkdir(exist_ok=True)
    keep = {f"{n}.obj" for n in PARTS}
    for old in MESHES.glob("*.obj"):
        if old.name not in keep:
            old.unlink()             # a part that is no longer in the design
    for n, mesh in PARTS.items():
        (MESHES / f"{n}.obj").write_text(mesh.obj(), encoding="ascii", newline="\n")
    BODY_OUT.write_text(build(scene=False), encoding="utf-8")
    SCENE_OUT.write_text(build(scene=True), encoding="utf-8")
    print(f"wrote {BODY_OUT}\nwrote {SCENE_OUT}")
