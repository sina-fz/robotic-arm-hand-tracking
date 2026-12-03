# Robotic Arm – Hand Tracking

A simulated bionic arm (MuJoCo) that will mirror your right arm and hand from a webcam (MediaPipe). Built for the Bionic Arm club.

See **[PLAN.md](PLAN.md)** for the full roadmap.

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\download_models.py   # MediaPipe models -> assets/
```

## Run

```powershell
# Open the arm in the 3D viewer. Use the "Control" panel on the right to move each joint with sliders.
.venv\Scripts\python -m armsim.view

# Play the wave + grip demo animation
.venv\Scripts\python -m armsim.view --demo

# >>> LIVE MIRRORING: the robot copies your right arm + hand <<<
#     c = calibrate (hold still with open hand, then fist)   p = pause   q = quit
.venv\Scripts\python -m armsim.mirror
.venv\Scripts\python -m armsim.mirror --beta 5   # snappier, a bit more jitter (default 3)

# Webcam tracking only (skeleton + angles, no robot) (q to quit, m to toggle mirror)
.venv\Scripts\python -m armsim.track
.venv\Scripts\python -m armsim.track --lite      # faster on slow laptops

# Headless checks (joint targets, gravity sag, finger coupling, sign conventions)
.venv\Scripts\python scripts\check_model.py
# Retargeting round-trip test (robot poses -> fake landmarks -> angles back)
.venv\Scripts\python scripts\check_retarget.py
```

Viewer controls: drag with the left mouse button to rotate, right button to pan, and scroll to zoom. Double-click a part to select it.

## Status
- [x] Phase 1: simulated arm (13 actuated joints, 5 coupled fingers)
- [x] Phase 2: webcam tracking of the right arm and hand
- [x] Phase 3: landmarks → joint angles
- [x] Phase 4: live mirroring
- [ ] Phase 5: record/replay, hardware bridge
