"""Open the 3D viewer (robot at its table) and drive the arms.

    python -m armsim.view          # sliders: open the "Control" panel on the right
    python -m armsim.view --demo   # scripted wave + hand open/close animation
    python -m armsim.view --demo --look studio --camera front   # nicest picture, for showing it off

Side panels: Tab toggles the left panel, Shift+Tab toggles the right panel.
"""
from __future__ import annotations

import argparse
import math
import time

import mujoco.viewer

from armsim.sim import SCENE_PATH, ArmSim
from armsim.studio import CAMERAS, open_viewer

FINGERS = ("index", "middle", "ring", "pinky", "thumb")


def demo_targets(t: float) -> dict[str, float]:
    """A looping animation: the right arm waves and makes a fist, the left arm
    reaches forward and spreads its fingers, and the head looks around."""
    wave = math.sin(2.0 * t)
    grip = 0.5 * (1 - math.cos(0.8 * t))  # 0..1
    spread = 0.3 * math.sin(1.3 * t)
    targets = {
        # right arm: wave hello, then make a fist
        "r_shoulder_flex": 0.4, "r_shoulder_abd": 1.2 + 0.2 * math.sin(0.5 * t), "r_shoulder_rot": 0.0,
        "r_elbow": 1.4 + 0.35 * wave, "r_forearm_rot": 0.6 * math.sin(0.7 * t), "r_wrist_flex": 0.3 * wave,
        "r_wrist_dev": 0.0, "r_thumb_opp": 1.0 * grip,
        # left arm: reach forward, open hand with spreading fingers
        "l_shoulder_flex": 1.2 + 0.3 * math.sin(0.6 * t), "l_shoulder_abd": 0.2, "l_elbow": 0.4,
        "l_forearm_rot": -0.8, "l_wrist_flex": -0.3,
        "l_index_spread": spread, "l_ring_spread": -spread, "l_pinky_spread": -1.2 * spread,
        # head: look around
        "neck_yaw": 0.6 * math.sin(0.4 * t), "neck_pitch": 0.2 * math.sin(0.9 * t), "neck_roll": 0.15 * math.sin(0.7 * t),
    }
    for f in FINGERS:
        targets["r_" + f] = 1.5 * grip if f != "thumb" else 0.9 * grip
    return targets


def run_demo(arm: ArmSim, look: str = "classic", camera: str = "body", seconds: float = 0) -> None:
    with open_viewer(arm, look, camera) as viewer:
        start = time.perf_counter()
        while viewer.is_running() and "q" not in viewer.keys():
            t = time.perf_counter() - start
            if seconds and t > seconds:
                break
            arm.set_targets(demo_targets(t))
            # Step physics until sim time catches up with wall-clock time.
            while arm.data.time < t:
                arm.step()
            viewer.sync()
            time.sleep(1 / 120)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="play a scripted animation instead of sliders")
    parser.add_argument("--look", choices=("classic", "studio"), default="classic", help="demo only: studio = nicer but slower picture")
    parser.add_argument("--camera", choices=tuple(CAMERAS), default="body", help="demo only")
    parser.add_argument("--seconds", type=float, default=0, help="demo only: stop after N seconds (0 = until closed)")
    args = parser.parse_args()

    arm = ArmSim(SCENE_PATH, ready=True)
    if args.demo:
        run_demo(arm, args.look, args.camera, args.seconds)
    else:
        # The built-in viewer shows one slider per actuator in its Control panel.
        # Only the right panel (it holds the Control sliders); left panel hidden.
        mujoco.viewer.launch(arm.model, arm.data, show_left_ui=False, show_right_ui=True)


if __name__ == "__main__":
    main()
