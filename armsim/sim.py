"""Thin wrapper around the MuJoCo model of the bionic arm.

Everything else in the project talks to the arm through this class, using
actuator names (see the JOINT CONTRACT at the top of models/build_model.py).
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "bionic_body.xml"     # robot only (tests)
SCENE_PATH = Path(__file__).resolve().parent.parent / "models" / "bionic_scene.xml"    # robot + table + objects (apps)

# Start pose for the apps: forearms level, hands above the table. Starting with the
# arms hanging (all zeros) puts the hands under the tabletop, and the first tracked
# frame then swings them up through it and flings the objects off the table.
READY_POSE = {"r_shoulder_flex": 0.25, "r_elbow": 1.45, "l_shoulder_flex": 0.25, "l_elbow": 1.45}


class ArmSim:
    def __init__(self, model_path: str | Path = MODEL_PATH, ready: bool = False):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.actuator_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(self.model.nu)
        ]
        self._act_index = {name: i for i, name in enumerate(self.actuator_names)}
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self.ready = ready
        if ready:
            self.go_ready()
        mujoco.mj_forward(self.model, self.data)

    # ---- commanding -------------------------------------------------------
    def set_target(self, name: str, angle: float) -> None:
        """Set one actuator's target angle (radians), clipped to its range."""
        i = self._act_index[name]
        self.data.ctrl[i] = np.clip(angle, self.ctrl_low[i], self.ctrl_high[i])

    def set_targets(self, targets: dict[str, float]) -> None:
        for name, angle in targets.items():
            self.set_target(name, angle)

    def get_targets(self) -> dict[str, float]:
        return {n: float(self.data.ctrl[i]) for n, i in self._act_index.items()}

    # ---- reading ----------------------------------------------------------
    def joint_angle(self, joint_name: str) -> float:
        return float(self.data.joint(joint_name).qpos[0])

    def actuated_angles(self) -> dict[str, float]:
        """Current angle of the joint each actuator drives, keyed by actuator name."""
        out = {}
        for name, i in self._act_index.items():
            jid = self.model.actuator_trnid[i, 0]
            out[name] = float(self.data.qpos[self.model.jnt_qposadr[jid]])
        return out

    # ---- stepping ---------------------------------------------------------
    def step(self, seconds: float | None = None) -> None:
        """Advance physics by one timestep, or by `seconds` of sim time."""
        n = 1 if seconds is None else max(1, int(round(seconds / self.model.opt.timestep)))
        mujoco.mj_step(self.model, self.data, nstep=n)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        if self.ready:
            self.go_ready()
        mujoco.mj_forward(self.model, self.data)

    def go_ready(self) -> None:
        """Jump straight to READY_POSE (joint angles and targets), no motion."""
        for name, angle in READY_POSE.items():
            self.set_target(name, angle)
            i = self._act_index[name]
            self.data.qpos[self.model.jnt_qposadr[self.model.actuator_trnid[i, 0]]] = self.data.ctrl[i]
        mujoco.mj_forward(self.model, self.data)

    def reset_objects(self) -> None:
        """Put every free object (blocks, ball, ...) back where it started, at rest."""
        m = self.model
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
                self.data.qpos[q:q + 7] = m.qpos0[q:q + 7]
                self.data.qvel[v:v + 6] = 0
        mujoco.mj_forward(m, self.data)
