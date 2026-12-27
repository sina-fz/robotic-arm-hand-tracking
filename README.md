# Robotic Arm – Hand Tracking

A simulated bionic robot (MuJoCo) that mirrors your **arms, hands (including finger spread) and head** live from a webcam (MediaPipe Holistic). It stands at a table with blocks, a ball and a can that its hands can really pick up. Built for the Bionic Arm club.

![The simulated robot at its workbench, and a close-up of its hands](docs/robot.jpg)

See **[PLAN.md](PLAN.md)** for the full roadmap.

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\download_models.py   # MediaPipe models -> assets/
```

## Run

```powershell
# Open the robot in the 3D viewer. Use the "Control" panel on the right to move each joint with sliders.
.venv\Scripts\python -m armsim.view

# Demo animation: right arm waves and makes a fist, left hand spreads its fingers, head looks around
.venv\Scripts\python -m armsim.view --demo
# Same demo with the look in the picture above (nicer, but slower to draw)
.venv\Scripts\python -m armsim.view --demo --look studio --camera front

# >>> LIVE MIRRORING: the robot copies both arms, hands and your head <<<
#     c = calibrate (hold still with open hands, then fists)   r = reset objects   v = camera
#     p = pause   q = quit
.venv\Scripts\python -m armsim.mirror
.venv\Scripts\python -m armsim.mirror --arms right    # right arm only
.venv\Scripts\python -m armsim.mirror --backend split # original pose + hand models
.venv\Scripts\python -m armsim.mirror --beta 5   # snappier, a bit more jitter (default 3)
.venv\Scripts\python -m armsim.mirror --look studio   # nicer picture, fewer frames per second

# Webcam tracking only (skeleton + angles, no robot) (q to quit, m to toggle mirror)
.venv\Scripts\python -m armsim.track
.venv\Scripts\python -m armsim.track --backend split

# Compare trackers on the same frames (hold both hands up, keep still for 10 s)
.venv\Scripts\python scripts\compare_trackers.py

# Rebuild the robot after editing models/build_model.py (motion) or models/robot_parts.py (looks)
.venv\Scripts\python models\build_model.py
# Headless checks (targets, gravity sag, coupling, signs on both arms + head, mirror symmetry, overshoot)
.venv\Scripts\python scripts\check_model.py
# Retargeting round-trip test (robot poses -> fake landmarks -> angles back)
.venv\Scripts\python scripts\check_retarget.py
# Grasp test: can each hand pick up a block, ball and can with friction alone?
.venv\Scripts\python scripts\check_grasp.py
```

Viewer panels are hidden for a clean view: **Tab** shows or hides the left panel, and **Shift+Tab** shows or hides the right one (Joint and Control sliders).
Viewer controls: drag with the left mouse button to rotate, right button to pan, and scroll to zoom. Double-click a part to select it.

## Status
- [x] Phase 1: simulated arm (13 actuated joints, 5 coupled fingers)
- [x] Phase 2: webcam tracking of the right arm and hand
- [x] Phase 3: landmarks → joint angles
- [x] Phase 4: live mirroring
- [x] Phase 6: both arms, head, finger spread, Holistic tracking, seated mode
- [ ] Phase 7: dexterity: nicer robot + table with objects it can grab ✅, grasp assist, challenges
- [ ] Phase 5: record/replay, hardware bridge
