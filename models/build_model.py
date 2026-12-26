"""Generate the robot models:

    python models/build_model.py

  models/bionic_body.xml   robot only (torso, moving head, two bionic arms) - used by the tests
  models/bionic_scene.xml  robot + a table with objects to pick up         - used by the apps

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

from pathlib import Path

HERE = Path(__file__).resolve().parent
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
    ("block_red", "box", (0.02, 0.02, 0.02), (0.40, -0.30), "0.9 0.2 0.2 1"),
    ("block_green", "box", (0.02, 0.02, 0.02), (0.40, -0.20), "0.2 0.8 0.3 1"),
    ("block_blue", "box", (0.02, 0.02, 0.02), (0.40, -0.10), "0.2 0.45 0.95 1"),
    ("ball", "sphere", (0.03,), (0.40, 0.16), "1.0 0.8 0.1 1"),
    ("can", "cylinder", (0.025, 0.05), (0.40, 0.28), "0.85 0.85 0.9 1"),
]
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


def finger_xml(s: Side, name: str, ind: str) -> str:
    x, z0, (l1, l2, l3) = FINGERS[name]
    r1, r2, r3 = SEG_RADIUS
    curl = s.axis(1, 0, 0)
    spread = (f'\n{ind}  <joint name="{s.p}{name}_spread" class="spread" axis="{s.axis(0, -1, 0)}"/>'
              if name in SPREAD_FINGERS else "")
    return f"""{ind}<body name="{s.p}{name}_1" pos="{s.pos(x, 0, z0)}" gravcomp="1">{spread}
{ind}  <joint name="{s.p}{name}_1" class="finger" axis="{curl}"/>
{ind}  <geom class="knuckle" size="{r1 + 0.0015:g}"/>
{ind}  <geom class="finger" size="{r1:g}" fromto="{s.fromto((0, 0, 0), (0, 0, -l1))}"/>
{ind}  <body name="{s.p}{name}_2" pos="{s.pos(0, 0, -l1)}" gravcomp="1">
{ind}    <joint name="{s.p}{name}_2" class="finger" axis="{curl}"/>
{ind}    <geom class="knuckle" size="{r2 + 0.0012:g}"/>
{ind}    <geom class="finger" size="{r2:g}" fromto="{s.fromto((0, 0, 0), (0, 0, -l2))}"/>
{ind}    <body name="{s.p}{name}_3" pos="{s.pos(0, 0, -l2)}" gravcomp="1">
{ind}      <joint name="{s.p}{name}_3" class="finger" axis="{curl}"/>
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
{ind}  <joint name="{p}shoulder_rot"  class="arm" axis="{s.axis(0, 0, 1)}"  range="-1.57 1.57"/>
{ind}  <geom type="sphere" size="0.052" material="carbon"/>
{ind}  <geom type="capsule" fromto="{s.fromto((0, 0, -0.035), (0, 0, -0.26))}" size="0.041"/>
{ind}  <geom class="ring" fromto="{s.fromto((0, 0, -0.06), (0, 0, -0.07))}" size="0.043"/>
{ind}  <body name="{p}forearm" pos="{s.pos(0, 0, -0.30)}" gravcomp="1">
{ind}    <joint name="{p}elbow" class="arm" axis="{s.axis(0, -1, 0)}" range="0 2.5"/>
{ind}    <joint name="{p}forearm_rot" class="wrist" axis="{s.axis(0, 0, 1)}" range="-1.57 1.57"/>
{ind}    <geom type="sphere" size="0.044" material="carbon"/>
{ind}    <geom type="capsule" fromto="{s.fromto((0, 0, -0.035), (0, 0, -0.15))}" size="0.037"/>
{ind}    <geom type="capsule" fromto="{s.fromto((0, 0, -0.15), (0, 0, -0.245))}" size="0.031"/>
{ind}    <geom class="ring" fromto="{s.fromto((0, 0, -0.235), (0, 0, -0.247))}" size="0.033"/>
{ind}    <body name="{p}hand" pos="{s.pos(0, 0, -0.27)}" gravcomp="1">
{ind}      <joint name="{p}wrist_flex" class="wrist" axis="{s.axis(1, 0, 0)}"  range="-1.2 1.2"/>
{ind}      <joint name="{p}wrist_dev"  class="wrist" axis="{s.axis(0, -1, 0)}" range="-0.5 0.4"/>
{ind}      <geom type="sphere" size="0.027" material="carbon"/>
{ind}      <!-- palm: wide along x (thumb side at +x), thin along y (palm faces the body) -->
{ind}      <geom name="{p}palm" class="palm" type="box" pos="{s.pos(0, 0, -0.05)}" size="0.042 0.014 0.045"/>
{ind}      <geom class="palm_pad" type="box" pos="{s.pos(0, 0.0125, -0.055)}" size="0.036 0.003 0.036"/>
{ind}      <geom type="capsule" fromto="{s.fromto((-0.041, -0.005, -0.091), (0.041, -0.005, -0.091))}" size="0.009" material="carbon"/>
{fingers}
{ind}      <!-- Thumb: base on the +x side of the palm, angled 45 deg forward-down. -->
{ind}      <body name="{p}thumb_base" pos="{s.pos(0.04, 0.008, -0.02)}" euler="0 -0.785 0" gravcomp="1">
{ind}        <joint name="{p}thumb_opp" class="finger" axis="{s.axis(1, 0, 0)}" range="0 1.2" damping="0.17"/>
{ind}        <geom type="sphere" size="0.013" material="carbon"/>
{ind}        <body name="{p}thumb_1" pos="{s.pos(0, 0, -0.01)}" gravcomp="1">
{ind}          <joint name="{p}thumb_1" class="finger" axis="{s.axis(0, 1, 0)}" range="0 1.0"/>
{ind}          <geom class="finger" size="0.0105" fromto="{s.fromto((0, 0, 0), (0, 0, -0.04))}"/>
{ind}          <body name="{p}thumb_2" pos="{s.pos(0, 0, -0.04)}" gravcomp="1">
{ind}            <joint name="{p}thumb_2" class="finger" axis="{s.axis(0, 1, 0)}" range="0 1.0"/>
{ind}            <geom class="knuckle" size="0.0112"/>
{ind}            <geom class="finger" size="0.0098" fromto="{s.fromto((0, 0, 0), (0, 0, -0.03))}"/>
{ind}            <body name="{p}thumb_3" pos="{s.pos(0, 0, -0.03)}" gravcomp="1">
{ind}              <joint name="{p}thumb_3" class="finger" axis="{s.axis(0, 1, 0)}" range="0 1.0"/>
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


def scene_xml() -> str:
    """Table, bin and free objects. Objects get a <freejoint/> so physics moves them."""
    t = TABLE
    top = t["top_z"]
    ind = "    "
    rows = [f"""{ind}<!-- ================= TABLE + OBJECTS ================= -->
{ind}<body name="table" pos="{t['x']} 0 {top}">
{ind}  <geom name="table_top" class="surface" type="box" pos="0 0 -0.02" size="{t['half_x']} {t['half_y']} 0.02" material="wood"/>"""]
    for lx in (-1, 1):
        for ly in (-1, 1):
            rows.append(f'{ind}  <geom type="cylinder" fromto="{lx * (t["half_x"] - 0.03):g} {ly * (t["half_y"] - 0.03):g} -0.04 '
                        f'{lx * (t["half_x"] - 0.03):g} {ly * (t["half_y"] - 0.03):g} {-top:g}" size="0.018" material="metal"/>')
    b = BIN
    bx, by, h, hw, w = b["x"] - t["x"], b["y"], b["height"], b["half"], b["wall"]
    rows.append(f'{ind}  <!-- bin: drop things in here -->')
    rows.append(f'{ind}  <geom class="surface" type="box" pos="{bx:g} {by:g} 0.003" size="{hw:g} {hw:g} 0.003" material="bin"/>')
    for dx, dy, sx, sy in ((hw, 0, w, hw), (-hw, 0, w, hw), (0, hw, hw, w), (0, -hw, hw, w)):
        rows.append(f'{ind}  <geom class="surface" type="box" pos="{bx + dx:g} {by + dy:g} {h / 2:g}" size="{sx:g} {sy:g} {h / 2:g}" material="bin"/>')
    rows.append(f"{ind}</body>")
    for name, kind, size, (x, y), rgba in OBJECTS:
        z = top + (size[2] if kind == "box" else size[0] if kind == "sphere" else size[1]) + 0.001
        sz = " ".join(f"{v:g}" for v in size)
        rows.append(f'{ind}<body name="{name}" pos="{x:g} {y:g} {z:g}">\n{ind}  <freejoint name="{name}"/>\n'
                    f'{ind}  <geom name="{name}" class="object" type="{kind}" size="{sz}" rgba="{rgba}"/>\n{ind}</body>')
    return "\n".join(rows)


def build(scene: bool = False) -> str:
    right, left = Side("right"), Side("left")
    name = "bionic_scene" if scene else "bionic_body"
    return f"""<!-- GENERATED by models/build_model.py - edit that file, not this one. -->
<!-- Joint contract: see the docstring at the top of models/build_model.py -->
<mujoco model="{name}">
  <compiler angle="radian" autolimits="true"/>
  <!-- elliptic friction cones + high impratio: MuJoCo's recommended settings for stable grasping -->
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>

  <visual>
    <headlight ambient="0.25 0.25 0.27" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map haze="0.25"/>
    <rgba haze="0.12 0.14 0.18 1"/>
    <global offwidth="1280" offheight="720" azimuth="200" elevation="-15"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.28 0.34 0.44" rgb2="0.04 0.05 0.07" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.17 0.19 0.22" rgb2="0.12 0.135 0.155" width="512" height="512" mark="edge" markrgb="0.25 0.28 0.32"/>
    <material name="floor" texture="grid" texrepeat="10 10" reflectance="0.15"/>
    <material name="shell"  rgba="0.93 0.94 0.96 1" specular="0.7" shininess="0.8" reflectance="0.05"/>
    <material name="carbon" rgba="0.13 0.14 0.16 1" specular="0.5" shininess="0.6"/>
    <material name="accent" rgba="0.1 0.6 1.0 1" emission="0.35" specular="0.8"/>
    <material name="rubber" rgba="0.07 0.07 0.08 1" specular="0.05" shininess="0.1"/>
    <material name="visor"  rgba="0.1 0.75 0.95 1" emission="0.6" specular="0.9"/>
    <material name="wood"   rgba="0.55 0.39 0.26 1" specular="0.15" shininess="0.2"/>
    <material name="metal"  rgba="0.35 0.37 0.4 1" specular="0.8" shininess="0.9"/>
    <material name="bin"    rgba="0.25 0.27 0.3 1" specular="0.3"/>
  </asset>

  <default>
    <!-- By default nothing collides; only hand parts and scene objects opt in (see CONTACTS above). -->
    <geom contype="0" conaffinity="0" density="500" material="shell"/>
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
      <geom type="capsule" material="shell" contype="2" conaffinity="0" condim="4" friction="1.2 0.02 0.002"/>
    </default>
    <default class="spread">
      <joint range="-0.35 0.35" damping="0.13" armature="0.001"/>
      <position kp="4" inheritrange="1"/>
    </default>
    <default class="knuckle">
      <geom type="sphere" material="carbon"/>
    </default>
    <default class="pad">
      <!-- rubber fingertip pads: the grippy part -->
      <geom type="sphere" material="rubber" contype="2" conaffinity="0" condim="4" friction="1.8 0.03 0.003"/>
    </default>
    <default class="palm">
      <geom material="shell" contype="2" conaffinity="0" condim="4" friction="1.2 0.02 0.002"/>
    </default>
    <default class="palm_pad">
      <geom material="rubber" contype="2" conaffinity="0" condim="4" friction="1.8 0.03 0.003"/>
    </default>
    <default class="ring">
      <geom type="cylinder" material="accent"/>
    </default>
    <default class="surface">
      <geom contype="1" conaffinity="1" condim="3" friction="0.9 0.01 0.001"/>
    </default>
    <default class="object">
      <geom contype="1" conaffinity="3" condim="4" friction="1.0 0.02 0.002" density="400"/>
    </default>
  </default>

  <worldbody>
    <light name="key" pos="1.2 -1.0 3.2" dir="-0.35 0.3 -1" directional="true" castshadow="true" diffuse="0.75 0.74 0.72"/>
    <light name="fill" pos="-1.5 1.5 2.5" dir="0.5 -0.5 -1" directional="true" castshadow="false" diffuse="0.25 0.27 0.32"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" contype="1" conaffinity="1"/>

    <!-- Stand / torso -->
    <body name="torso" pos="0 0 0">
      <geom type="cylinder" fromto="0 0 0 0 0 0.02" size="0.22" material="carbon"/>
      <geom type="cylinder" fromto="0 0 0.02 0 0 1.05" size="0.045" material="metal"/>
      <geom type="ellipsoid" pos="0 0 1.24" size="0.115 0.2 0.25" material="shell"/>
      <geom type="ellipsoid" pos="0.055 0 1.27" size="0.07 0.13 0.15" material="carbon"/>
      <geom type="box" pos="0.118 0 1.3" size="0.004 0.05 0.012" material="accent"/>
      <geom type="capsule" fromto="0 -0.17 1.42 0 0.17 1.42" size="0.035" material="carbon"/>

      <!-- Head on a 3-joint neck (yaw, pitch, roll) -->
      <body name="head" pos="0 0 1.50" gravcomp="1">
        <joint name="neck_yaw"   class="neck" axis="0 0 1" range="-1.4 1.4"/>
        <joint name="neck_pitch" class="neck" axis="0 1 0" range="-0.8 0.9"/>
        <joint name="neck_roll"  class="neck" axis="1 0 0" range="-0.6 0.6"/>
        <geom type="capsule" fromto="0 0 -0.03 0 0 0.05" size="0.033" material="carbon"/>
        <geom type="ellipsoid" pos="0 0 0.13" size="0.1 0.088 0.11" material="shell"/>
        <!-- visor + eyes show which way the head faces -->
        <geom type="ellipsoid" pos="0.07 0 0.14" size="0.04 0.072 0.03" material="carbon"/>
        <geom type="box" pos="0.105 0 0.14" size="0.004 0.055 0.009" material="visor"/>
        <geom type="cylinder" fromto="0 -0.088 0.13 0 -0.096 0.13" size="0.022" material="accent"/>
        <geom type="cylinder" fromto="0 0.088 0.13 0 0.096 0.13" size="0.022" material="accent"/>
      </body>

{arm_xml(right)}

{arm_xml(left)}
    </body>
{scene_xml() if scene else ""}
  </worldbody>

  <!-- Finger coupling: middle and tip joints follow the base joint (tendon-driven fingers). -->
  <equality>
{equality_xml(right)}
{equality_xml(left)}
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
    BODY_OUT.write_text(build(scene=False), encoding="utf-8")
    SCENE_OUT.write_text(build(scene=True), encoding="utf-8")
    print(f"wrote {BODY_OUT}\nwrote {SCENE_OUT}")
