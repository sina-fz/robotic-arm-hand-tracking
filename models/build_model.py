"""Generate models/bionic_body.xml: a torso with a moving head and TWO bionic arms.

    python models/build_model.py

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
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent / "bionic_body.xml"

FINGERS = {  # name: (x position on palm, base z, segment lengths)
    "index": (0.03, -0.095, (0.042, 0.026, 0.020)),
    "middle": (0.01, -0.097, (0.046, 0.029, 0.021)),
    "ring": (-0.01, -0.095, (0.043, 0.027, 0.020)),
    "pinky": (-0.03, -0.090, (0.033, 0.020, 0.018)),
}
SPREAD_FINGERS = ("index", "ring", "pinky")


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
    curl = s.axis(1, 0, 0)
    spread = (f'\n{ind}  <joint name="{s.p}{name}_spread" class="spread" axis="{s.axis(0, -1, 0)}"/>'
              if name in SPREAD_FINGERS else "")
    return f"""{ind}<body name="{s.p}{name}_1" pos="{s.pos(x, 0, z0)}" gravcomp="1">{spread}
{ind}  <joint name="{s.p}{name}_1" class="finger" axis="{curl}"/>
{ind}  <geom class="finger" fromto="{s.fromto((0, 0, 0), (0, 0, -l1))}"/>
{ind}  <body name="{s.p}{name}_2" pos="{s.pos(0, 0, -l1)}" gravcomp="1">
{ind}    <joint name="{s.p}{name}_2" class="finger" axis="{curl}"/>
{ind}    <geom class="finger" fromto="{s.fromto((0, 0, 0), (0, 0, -l2))}"/>
{ind}    <body name="{s.p}{name}_3" pos="{s.pos(0, 0, -l2)}" gravcomp="1">
{ind}      <joint name="{s.p}{name}_3" class="finger" axis="{curl}"/>
{ind}      <geom class="finger" fromto="{s.fromto((0, 0, 0), (0, 0, -l3))}"/>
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
{ind}  <geom type="sphere" size="0.05" material="joint"/>
{ind}  <geom type="capsule" fromto="{s.fromto((0, 0, -0.03), (0, 0, -0.27))}" size="0.04"/>
{ind}  <body name="{p}forearm" pos="{s.pos(0, 0, -0.30)}" gravcomp="1">
{ind}    <joint name="{p}elbow" class="arm" axis="{s.axis(0, -1, 0)}" range="0 2.5"/>
{ind}    <joint name="{p}forearm_rot" class="wrist" axis="{s.axis(0, 0, 1)}" range="-1.57 1.57"/>
{ind}    <geom type="sphere" size="0.042" material="joint"/>
{ind}    <geom type="capsule" fromto="{s.fromto((0, 0, -0.03), (0, 0, -0.25))}" size="0.034"/>
{ind}    <body name="{p}hand" pos="{s.pos(0, 0, -0.27)}" gravcomp="1">
{ind}      <joint name="{p}wrist_flex" class="wrist" axis="{s.axis(1, 0, 0)}"  range="-1.2 1.2"/>
{ind}      <joint name="{p}wrist_dev"  class="wrist" axis="{s.axis(0, -1, 0)}" range="-0.5 0.4"/>
{ind}      <geom type="sphere" size="0.028" material="joint"/>
{ind}      <!-- palm: wide along x (thumb side at +x), thin along y (palm faces the body) -->
{ind}      <geom name="{p}palm" type="box" pos="{s.pos(0, 0, -0.05)}" size="0.042 0.014 0.045"/>
{fingers}
{ind}      <!-- Thumb: base on the +x side of the palm, angled 45 deg forward-down. -->
{ind}      <body name="{p}thumb_base" pos="{s.pos(0.04, 0.008, -0.02)}" euler="0 -0.785 0" gravcomp="1">
{ind}        <joint name="{p}thumb_opp" class="finger" axis="{s.axis(1, 0, 0)}" range="0 1.2" damping="0.17"/>
{ind}        <geom type="sphere" size="0.012" material="joint"/>
{ind}        <body name="{p}thumb_1" pos="{s.pos(0, 0, -0.01)}" gravcomp="1">
{ind}          <joint name="{p}thumb_1" class="finger" axis="{s.axis(0, 1, 0)}" range="0 1.0"/>
{ind}          <geom class="finger" size="0.0095" fromto="{s.fromto((0, 0, 0), (0, 0, -0.04))}"/>
{ind}          <body name="{p}thumb_2" pos="{s.pos(0, 0, -0.04)}" gravcomp="1">
{ind}            <joint name="{p}thumb_2" class="finger" axis="{s.axis(0, 1, 0)}" range="0 1.0"/>
{ind}            <geom class="finger" size="0.0095" fromto="{s.fromto((0, 0, 0), (0, 0, -0.03))}"/>
{ind}            <body name="{p}thumb_3" pos="{s.pos(0, 0, -0.03)}" gravcomp="1">
{ind}              <joint name="{p}thumb_3" class="finger" axis="{s.axis(0, 1, 0)}" range="0 1.0"/>
{ind}              <geom class="finger" fromto="{s.fromto((0, 0, 0), (0, 0, -0.024))}"/>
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


def build() -> str:
    right, left = Side("right"), Side("left")
    return f"""<!-- GENERATED by models/build_model.py - edit that file, not this one. -->
<!-- Joint contract: see the docstring at the top of models/build_model.py -->
<mujoco model="bionic_body">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>

  <visual>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6"/>
    <global offwidth="1280" offheight="720" azimuth="200" elevation="-15"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.25 0.32 0.42" rgb2="0.05 0.06 0.08" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.18 0.2 0.23" rgb2="0.13 0.15 0.17" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="8 8" reflectance="0.1"/>
    <material name="shell" rgba="0.85 0.87 0.9 1" specular="0.6" shininess="0.6"/>
    <material name="joint" rgba="0.15 0.45 0.85 1" specular="0.5"/>
    <material name="dark"  rgba="0.2 0.22 0.25 1"/>
    <material name="visor" rgba="0.1 0.75 0.95 1" emission="0.4" specular="0.8"/>
  </asset>

  <default>
    <!-- Robot parts do not collide with each other (keeps the sim simple and stable). -->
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
      <geom type="capsule" size="0.0085" material="shell"/>
    </default>
    <default class="spread">
      <joint range="-0.35 0.35" damping="0.13" armature="0.001"/>
      <position kp="4" inheritrange="1"/>
    </default>
  </default>

  <worldbody>
    <light pos="1 -1 3" dir="-0.3 0.3 -1" diffuse="0.7 0.7 0.7"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="floor" contype="1" conaffinity="1"/>

    <!-- Static stand / torso -->
    <body name="torso" pos="0 0 0">
      <geom type="cylinder" fromto="0 0 0 0 0 1.05" size="0.05" material="dark"/>
      <geom type="box" pos="0 0 1.25" size="0.1 0.17 0.22" material="dark"/>

      <!-- Head on a 3-joint neck (yaw, pitch, roll) -->
      <body name="head" pos="0 0 1.50" gravcomp="1">
        <joint name="neck_yaw"   class="neck" axis="0 0 1" range="-1.4 1.4"/>
        <joint name="neck_pitch" class="neck" axis="0 1 0" range="-0.8 0.9"/>
        <joint name="neck_roll"  class="neck" axis="1 0 0" range="-0.6 0.6"/>
        <geom type="capsule" fromto="0 0 -0.02 0 0 0.05" size="0.035" material="joint"/>
        <geom type="sphere" pos="0 0 0.12" size="0.1" material="dark"/>
        <!-- visor + eyes show which way the head faces -->
        <geom type="box" pos="0.085 0 0.135" size="0.02 0.065 0.022" material="visor"/>
        <geom type="sphere" pos="0.1 0.032 0.135" size="0.012" rgba="1 1 1 1"/>
        <geom type="sphere" pos="0.1 -0.032 0.135" size="0.012" rgba="1 1 1 1"/>
      </body>

{arm_xml(right)}

{arm_xml(left)}
    </body>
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
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT}")
