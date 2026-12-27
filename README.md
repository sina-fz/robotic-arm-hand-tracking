# Robotic Arm – Hand Tracking

A simulated bionic robot (MuJoCo) that mirrors your **arms, hands (including finger spread) and head** live from a webcam (MediaPipe Holistic). Its hands go where yours are: touch your nose and it touches its own, reach down and it reaches its table, close your hand and it picks things up. Built for the Bionic Arm club.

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
#     g = grasp help on/off   p = pause   q = quit
.venv\Scripts\python -m armsim.mirror
.venv\Scripts\python -m armsim.mirror --arms right    # right arm only
.venv\Scripts\python -m armsim.mirror --backend split # original pose + hand models
.venv\Scripts\python -m armsim.mirror --beta 5   # snappier, a bit more jitter (default 3)
.venv\Scripts\python -m armsim.mirror --copy angles  # old way, to compare: copies joint angles only
.venv\Scripts\python -m armsim.mirror --no-help      # start with the grasp help off (friction only)
.venv\Scripts\python -m armsim.mirror --look studio   # nicer picture, fewer frames per second

# Webcam tracking only (skeleton + angles, no robot) (q to quit, m to toggle mirror)
.venv\Scripts\python -m armsim.track
.venv\Scripts\python -m armsim.track --backend split

# 35-second guided check of how well the robot copies YOU, with numbers (run this first if something feels off)
.venv\Scripts\python scripts\diagnose.py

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
# Does the robot's hand end up where yours is? Touching the head, reaching the table, lost hands (made-up person)
.venv\Scripts\python scripts\check_space.py
# Can a person at a laptop pick up every object? The whole chain, about a minute
.venv\Scripts\python scripts\check_pick.py
```

### Getting the best out of the live app
- **Sit about 75 cm or more from the webcam**, shoulders in the picture. Closer than that, the table doesn't fit in the camera's view and the window says "sit back a bit" (tilting the screen forward helps too).
- The thin **table** line in the webcam window shows how low your hand has to go for the robot's hand to be at its table. You never have to reach out of the picture.
- **Touch your face or head** and the robot touches the same spot on its own. The window then says "touching the head".
- **Pick things up:** hold an open hand over an object, close it, lift, open it to let go. The grasp help ties the object to the closed hand. It is a help, not a real grip, so the window always shows if it is ON. Press **g** to try it with friction only.
- Press **c** once to calibrate to your hands.

What one webcam can't do: see a hand hidden behind your head or the other hand, or measure depth well. A hand held just in front of your face can count as touching it, and beside or on top of your head the spot can be about 5 cm off, front to back.

Viewer panels are hidden for a clean view: **Tab** shows or hides the left panel, and **Shift+Tab** shows or hides the right one (Joint and Control sliders).
Viewer controls: drag with the left mouse button to rotate, right button to pan, and scroll to zoom. Double-click a part to select it.

## Status
- [x] Phase 1: simulated arm (13 actuated joints, 5 coupled fingers)
- [x] Phase 2: webcam tracking of the right arm and hand
- [x] Phase 3: landmarks → joint angles
- [x] Phase 4: live mirroring
- [x] Phase 6: both arms, head, finger spread, Holistic tracking, seated mode
- [ ] Phase 7: dexterity: nicer robot + table with objects it can grab ✅, grasp help ✅, challenges
- [x] Phase 8: spatial copying: hands go where yours are (tested on photos and a simulated person, live test pending)
- [ ] Phase 5: record/replay, hardware bridge
