"""Phase 1: open the 3D viewer and drive the arm.

    python -m armsim.view          # sliders: open the "Control" panel on the right
    python -m armsim.view --demo   # scripted wave + hand open/close animation
"""
from __future__ import annotations

import argparse
import math
import time

import mujoco.viewer

from armsim.sim import ArmSim

FINGERS = ("index", "middle", "ring", "pinky", "thumb")


def demo_targets(t: float) -> dict[str, float]:
    """A looping 'wave hello, then make a fist' motion."""
    wave = math.sin(2.0 * t)
    grip = 0.5 * (1 - math.cos(0.8 * t))  # 0..1
    targets = {
        "shoulder_abd": 1.2 + 0.2 * math.sin(0.5 * t),
        "shoulder_flex": 0.4,
        "shoulder_rot": 0.0,
        "elbow": 1.4 + 0.35 * wave,
        "forearm_rot": 0.6 * math.sin(0.7 * t),
        "wrist_flex": 0.3 * wave,
        "wrist_dev": 0.0,
        "thumb_opp": 1.0 * grip,
    }
    for f in FINGERS:
        targets[f] = 1.5 * grip if f != "thumb" else 0.9 * grip
    return targets


def run_demo(arm: ArmSim) -> None:
    with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
        start = time.perf_counter()
        while viewer.is_running():
            t = time.perf_counter() - start
            arm.set_targets(demo_targets(t))
            # Step physics until sim time catches up with wall-clock time.
            while arm.data.time < t:
                arm.step()
            viewer.sync()
            time.sleep(1 / 120)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="play a scripted animation instead of sliders")
    args = parser.parse_args()

    arm = ArmSim()
    if args.demo:
        run_demo(arm)
    else:
        # The built-in viewer shows one slider per actuator in its Control panel.
        mujoco.viewer.launch(arm.model, arm.data)


if __name__ == "__main__":
    main()
