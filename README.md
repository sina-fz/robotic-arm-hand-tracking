# Robotic Arm – Hand Tracking

A simulated bionic arm (MuJoCo) that will mirror your right arm and hand from a webcam (MediaPipe). Built for the Bionic Arm club.

See **[PLAN.md](PLAN.md)** for the full roadmap.

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
# Open the arm in the 3D viewer. Use the "Control" panel on the right to move each joint with sliders.
.venv\Scripts\python -m armsim.view

# Play the wave + grip demo animation
.venv\Scripts\python -m armsim.view --demo

# Headless checks (joint targets, gravity sag, finger coupling, sign conventions)
.venv\Scripts\python scripts\check_model.py
```

Viewer controls: drag with the left mouse button to rotate, right button to pan, and scroll to zoom. Double-click a part to select it.

## Status
- [x] Phase 1: simulated arm (13 actuated joints, 5 coupled fingers)
- [ ] Phase 2: webcam tracking of the right arm and hand
- [ ] Phase 3: landmarks → joint angles
- [ ] Phase 4: live mirroring
- [ ] Phase 5: record/replay, hardware bridge
