# Project Plan: Simulated Bionic Arm with Webcam Mirroring

**Goal:** a simulated human-like robotic arm that copies the movement of your **right arm and hand**, using only a normal webcam. It is built as a learning and demo platform for the Bionic Arm club. The same joint angles can later drive real servos.

```
 webcam ──► MediaPipe tracking ──► retargeting (landmarks → joint angles) ──► filter ──► MuJoCo arm
  (OpenCV)   pose + hand landmarks     geometry, calibration                 smooth, clamp   position actuators
                                                                                   └──► (later) Arduino servos
```

## Tech stack

| Part | Choice | Why |
|---|---|---|
| Language | Python 3.12 | Easy for the whole club, good libraries |
| Physics and 3D viewer | **MuJoCo 4.1** | Industry-standard robotics simulator, built-in viewer with sliders, easy install |
| Tracking | **MediaPipe 1.2** (Tasks API: `PoseLandmarker` and `HandLandmarker`) | Real-time body and hand landmarks on a CPU |
| Camera and drawing | OpenCV 5.1 | Webcam capture and overlays |
| Math | NumPy | Vectors and angles |

> Note: MediaPipe 1.x has no old `mp.solutions` API. We use `mediapipe.tasks`, which needs downloaded `.task` model files. Those come from `scripts/download_models.py` and are kept out of git.

## The arm (models/bionic_arm.xml)

A human-shaped right arm with **13 controllable degrees of freedom**:

| Group | Joints (actuators) | Count |
|---|---|---|
| Shoulder | `shoulder_abd`, `shoulder_flex`, `shoulder_rot` | 3 |
| Elbow | `elbow` | 1 |
| Forearm | `forearm_rot` (twist palm up/down) | 1 |
| Wrist | `wrist_flex`, `wrist_dev` | 2 |
| Fingers | `index`, `middle`, `ring`, `pinky`, `thumb`, `thumb_opp` | 6 |

Each finger has 3 links. The two outer links are **coupled** to the base link, as in tendon-driven prosthetic fingers, so one actuator curls the whole finger.

The **joint contract** at the top of the XML is the agreement between phases. It gives the zero pose and the positive direction of every joint. Phase 3 must produce angles in exactly these conventions, and `scripts/check_model.py` checks them.

## Phases

### Phase 0: Setup ✅
- Repo structure, pinned `requirements.txt`, `.gitignore` (venv and model files are not committed)

### Phase 1: Simulated arm ✅
- MJCF model with position actuators (`kp` tuned so the arm holds itself horizontal under gravity with less than 1° of sag)
- `armsim.ArmSim`: a wrapper so the rest of the code commands joints by name
- `python -m armsim.view` opens the viewer with a slider per joint, and `--demo` plays a wave and grip animation
- `scripts/check_model.py`: headless tests for reaching targets, sag under gravity, finger coupling and sign conventions

### Phase 2: Tracking the right arm and hand ✅
- `scripts/download_models.py` fetches `pose_landmarker_full.task` and `hand_landmarker.task`
- `armsim/tracking.py`: webcam loop that runs **PoseLandmarker** (shoulder 12, elbow 14, wrist 16) and **HandLandmarker** (21 hand points), and selects the **right** hand. Watch out: the image is mirrored, so check handedness labels.
- Use **world landmarks** (metres, 3D) rather than pixel coordinates for the angle math
- Draw the skeleton on the video with FPS shown. Deliverable: `python -m armsim.track`

### Phase 3: Retargeting (landmarks → joint angles) ✅
> Shoulder joint order changed to **flex then abd**, so the gimbal-lock blind spot is "arm straight out sideways" instead of "arm pointing forward". Near blind spots the last good value is held, and with a straight elbow any extra forearm twist is passed to the shoulder. Verified by `scripts/check_retarget.py`, a round trip through the robot's own kinematics (exact for arm, wrist and fingers).

- **Shoulder:** upper-arm direction vector (shoulder→elbow) in a torso frame built from both shoulders and hips → `shoulder_abd`, `shoulder_flex`
- **Elbow:** angle between upper arm and forearm
- **Shoulder rotation and forearm twist:** from the plane of the arm and the palm normal (wrist, index MCP and pinky MCP)
- **Wrist:** palm direction relative to the forearm → `wrist_flex`, `wrist_dev`
- **Fingers:** curl = sum of bend angles along each finger's landmarks, mapped to 0…1.57 rad; thumb opposition from thumb-tip to palm distance
- Unit tests with hand-made landmark sets (e.g. arm straight out → abd ≈ 90°)

### Phase 4: Live mirroring ✅
> Anti-shiver: motors re-tuned for near-critical damping (overshoot under 2%, down from up to 44%), plus gravity compensation (`gravcomp`). Calibration (`c` key): measures each joint's jitter while you hold still and sets that joint's smoothing, and records open hand and fist to remap the fingers. Saved to `calibration.json`, which is git-ignored.

- `python -m armsim.mirror`: webcam window and MuJoCo viewer side by side, with the arm following you live
- **Smoothing:** One-Euro filter per joint (smooth when still, responsive when moving fast)
- **Safety:** clamp to joint ranges, limit how fast a joint may move, hold the last pose when tracking is lost
- **Calibration:** a 3-second "T-pose / arm down" capture to set neutral offsets and finger open/closed range per person

### Phase 5: Extras (club stretch goals)
- Record and replay motions to a JSON file (demo without a camera)
- On-screen HUD showing joint angles and tracking confidence
- **Hardware bridge:** send the same joint angles over serial to an Arduino or ESP32 driving servos, as the link to the physical bionic arm
- Gesture commands (e.g. a fist held for 2 s toggles grip lock)
- Optional EMG input later for true bionic control

## Repo layout

```
models/bionic_arm.xml     the simulated arm (MJCF)
armsim/sim.py             ArmSim wrapper (set_target / step / read angles)
armsim/view.py            Phase 1 viewer + demo
armsim/tracking.py        Phase 2: ArmTracker (pose + hand landmarkers)
armsim/track.py           Phase 2: webcam window with skeleton + HUD
armsim/retarget.py        Phase 3: Retargeter (landmarks -> 13 joint angles)
armsim/filters.py         Phase 4: One-Euro filter + speed limit
armsim/mirror.py          Phase 4: live mirroring app
scripts/check_retarget.py retargeting round-trip test
scripts/check_model.py    headless model checks
scripts/download_models.py  fetch MediaPipe .task files
assets/                   downloaded .task files (git-ignored)
```

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| Single camera gives poor depth | Use MediaPipe world landmarks, add calibration, and accept that some angles (shoulder rotation) are approximate |
| Jitter | One-Euro filter and a rate limit |
| Left/right confusion from the mirrored image | Explicit handedness check and an on-screen label |
| Slow FPS on laptops | Run hand tracking at lower resolution, and use the `lite` pose model if needed |
