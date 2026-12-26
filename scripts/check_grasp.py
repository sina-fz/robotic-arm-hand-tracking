"""Grasp test: can each robot hand hold an object with pure physics (friction only)?

    python scripts/check_grasp.py            # prints results
    python scripts/check_grasp.py --save     # also saves a picture of each grasp to scratch/

For each hand:
  1. hold the arm forward, hand open
  2. place a block against the palm (it floats - gravity off for it - while the fingers close)
  3. close the fingers and thumb
  4. turn gravity back on for the block: does it stay?
  5. lift the arm 30 deg and twist the forearm back and forth: does it stay?
A grasp "holds" if the object is still touching the hand at the end and went up
more than 20 cm with it (a dropped object ends up back down on the table/floor).
Round things roll a bit inside the fist before settling - that slip is printed
but isn't a failure.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from armsim.sim import SCENE_PATH, ArmSim  # noqa: E402

FINGERS = ("index", "middle", "ring", "pinky")


def run(side: str, obj: str, save: bool, close: bool = True) -> bool:
    p, m = ("r_", 1) if side == "right" else ("l_", -1)
    arm = ArmSim(SCENE_PATH)
    md, d = arm.model, arm.data
    pose = {p + "shoulder_flex": 1.0, p + "elbow": 0.5, p + "thumb_opp": 0.0, p + "thumb": 0.0}
    arm.set_targets(pose)
    arm.step(1.5)

    # 2. put the object against the palm (palm faces local +y on the right hand, -y on the left)
    hand = d.body(p + "hand")
    R = hand.xmat.reshape(3, 3)
    size = md.geom(obj).size
    gap = 0.0165 + (size[1] if md.geom(obj).type == mujoco.mjtGeom.mjGEOM_BOX else size[0])
    target = hand.xpos + R @ np.array([0.004, m * gap, -0.07])
    jnt = md.joint(obj)
    qa, va = jnt.qposadr[0], jnt.dofadr[0]
    d.qpos[qa:qa + 3] = target
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    d.qpos[qa + 3:qa + 7] = quat
    d.qvel[va:va + 6] = 0
    bid = md.body(obj).id
    md.body_gravcomp[bid] = 1.0          # float while the fingers close
    mujoco.mj_forward(md, d)

    # 3. close the hand
    grip = {p + f: 1.4 if close else 0.0 for f in FINGERS}
    grip.update({p + "thumb_opp": 1.0 if close else 0.0, p + "thumb": 0.9 if close else 0.0})
    arm.set_targets(grip)
    arm.step(1.0)

    def rel():
        H = d.body(p + "hand")
        return H.xmat.reshape(3, 3).T @ (d.body(obj).xpos - H.xpos)

    held_at = rel()
    # 4. gravity back on
    md.body_gravcomp[bid] = 0.0
    arm.step(1.0)
    slip_gravity = np.linalg.norm(rel() - held_at)
    z0, hz0 = d.body(obj).xpos[2], d.body(p + "hand").xpos[2]

    # 5. lift + twist
    for k in range(50):
        arm.set_target(p + "shoulder_flex", 1.0 + 0.5 * (k + 1) / 50)
        arm.step(0.02)
    for k in range(100):
        arm.set_target(p + "forearm_rot", 0.6 * np.sin(2 * np.pi * k / 50))
        arm.step(0.02)
    arm.set_target(p + "forearm_rot", 0.0)
    arm.step(0.5)
    slip_total = np.linalg.norm(rel() - held_at)
    lifted = d.body(obj).xpos[2] - z0
    hand_rise = d.body(p + "hand").xpos[2] - hz0
    hand_ids = {md.body(p + "hand").id} | {b for b in range(md.nbody) if md.body(b).name.startswith(p)}
    oid = md.body(obj).id
    touching = any(
        {md.geom_bodyid[c.geom1], md.geom_bodyid[c.geom2]} & {oid} and
        {md.geom_bodyid[c.geom1], md.geom_bodyid[c.geom2]} & hand_ids
        for c in d.contact[:d.ncon])

    ok = touching and lifted > 0.20
    tag = ("PASS" if ok else "FAIL") if close else ("held?!" if ok else "dropped")
    print(f"  {tag:7s} {side:5s} hand, {('open ' if not close else '') + obj:16s}: slip under gravity {100 * slip_gravity:4.1f} cm, "
          f"after lift+twist {100 * slip_total:4.1f} cm, rose {100 * lifted:4.1f} / {100 * hand_rise:4.1f} cm")
    if save:
        import cv2
        r = mujoco.Renderer(md, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = d.body(p + "hand").xpos
        cam.distance, cam.azimuth, cam.elevation = 0.45, 90 * m + 40 * m, -20
        r.update_scene(d, cam)
        out = ROOT / "scratch"
        out.mkdir(exist_ok=True)
        cv2.imwrite(str(out / f"grasp_{side}_{obj}.png"), r.render()[:, :, ::-1])
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    print("Grasp test (pure friction, no grasp assist):")
    results = [run(side, obj, args.save) for side in ("right", "left") for obj in ("block_red", "ball", "can")]
    print("\nSanity check - same thing with the hand left open (should drop):")
    open_held = run("right", "block_red", False, close=False)
    ok = all(results) and not open_held
    print("\nAll grasps held, open hand dropped." if ok else "\nGrasp test FAILED.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
