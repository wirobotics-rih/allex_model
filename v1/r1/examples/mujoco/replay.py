"""Replay a baked ALLEX motion in MuJoCo — single-gain position servo + gravity-comp playback.

The model is scene.xml (ALLEX.xml, one `<position kp kv>` per joint; gains = the SSoT sidecar
`gain`). Control law τ = kp·(q_des − q) − kv·q̇ — i.e. the velocity target is always 0
(zero-order-hold setpoints, the RL sim-to-real convention). If the recording carries a per-frame
kp, it is applied and kv is scaled ∝√kp to hold the damping ratio; the recorded q̇ is not used.

Motion file (motions/<name>.npz): joint_names + dt + q[T, ndof] + qd, optional kp, kv. Gravity
compensation (qfrc_bias) is fed forward on all dofs and the joint torque limit clamps PD+G together
(actuatorfrcrange shifted to [-τ-G, +τ-G] so clip(PD, that) + G = clip(PD+G, ±τ)). `mj_step`
enforces the passive finger/waist equality couplings. ALLEX is fixed-base, so the floor is never contacted.

Run:  python replay.py [--motion ../motions/demo1.npz] [--model <scene.xml>] [--gui]
Requires only `pip install mujoco numpy`.
"""
import argparse
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

HERE = Path(__file__).resolve().parent
MJCF_DIR = HERE.parents[1] / "mjcf"
SCENE = MJCF_DIR / "scene.xml"


class RealtimePacer:
    """Decouple viewer redraw from the physics step and pace playback to wall-clock.

    tick() redraws only every render_every steps (≈render_hz) and sleeps only the remainder of dt
    after the step's compute, so playback runs real-time when the machine keeps up. A no-op when
    viewer is None (headless runs unthrottled)."""

    def __init__(self, viewer, dt, render_hz):
        self.viewer, self.dt = viewer, dt
        self.render_every = max(1, round(1.0 / (render_hz * dt)))
        self.anchor = self.start = None
        self.n = 0

    def tick(self):
        if self.viewer is None:
            return
        if self.n % self.render_every == 0:
            self.viewer.sync()
        self.n += 1
        if self.anchor is None:
            self.anchor = self.start = time.perf_counter()
        slack = self.anchor + self.n * self.dt - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        elif slack < -0.1:
            self.anchor = time.perf_counter() - self.n * self.dt

    def report(self, render_hz):
        if self.start is None:
            return ""
        wall = time.perf_counter() - self.start
        return f" | wall {wall:.2f}s ({wall / (self.n * self.dt):.2f}x real-time @ {render_hz:g}Hz)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="override the model file (default: ../../mjcf/scene.xml)")
    ap.add_argument("--motion", default=str(HERE.parent / "motions" / "demo1.npz"))
    ap.add_argument("--gui", action="store_true", help="watch live (real-time) in the MuJoCo viewer")
    ap.add_argument("--render-hz", type=float, default=30.0)
    args = ap.parse_args()

    model_path = Path(args.model) if args.model else SCENE
    z = np.load(args.motion, allow_pickle=True)
    names = [str(x) for x in z["joint_names"]]
    q = z["q"].astype(np.float64)
    dt = float(z["dt"])
    kp_seq = z["kp"].astype(np.float64) if "kp" in z else None

    m = mujoco.MjModel.from_xml_path(str(model_path))
    m.opt.timestep = dt
    d = mujoco.MjData(m)
    sd = mujoco.MjData(m)                                   # scratch for gravity comp (qvel=0)

    # actuator wiring: one position actuator per joint.
    pos_act, qadr = {}, {}
    for a in range(m.nu):
        jid = int(m.actuator_trnid[a, 0])
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        qadr[jn] = int(m.jnt_qposadr[jid])
        assert jn not in pos_act, f"{model_path.name}: more than one actuator on {jn}"
        pos_act[jn] = (a, jid)

    pairs = []   # (motion col, position act, dof addr, joint id, τ|None, kp0, kd0)
    for jn, (pa, jid) in pos_act.items():
        if jn in names:
            tau = float(m.jnt_actfrcrange[jid, 1]) if m.jnt_actfrclimited[jid] else None
            kp0 = float(m.actuator_gainprm[pa, 0])          # baked kp
            kd0 = float(-m.actuator_biasprm[pa, 2])         # baked kd
            pairs.append((names.index(jn), pa, int(m.jnt_dofadr[jid]), jid, tau, kp0, kd0))

    def gravity_comp():
        sd.qpos[:] = d.qpos
        sd.qvel[:] = 0.0
        mujoco.mj_forward(m, sd)
        return sd.qfrc_bias

    viewer = mujoco.viewer.launch_passive(m, d) if args.gui else None
    pacer = RealtimePacer(viewer, dt, args.render_hz)
    if viewer is not None:
        viewer.cam.distance = 3.0; viewer.cam.elevation = -20; viewer.cam.azimuth = 180
        viewer.cam.lookat[:] = [0.05, 0.0, 0.5]

    def step_to(fr, kpf):
        d.qfrc_applied[:] = gravity_comp()
        for c, pa, dof, jid, tau, kp0, kd0 in pairs:
            if kpf is not None:                             # dynamic kp → scale kd ∝ √kp to hold ζ
                kp = kpf[c]; kd = kd0 * np.sqrt(kp / kp0)
                m.actuator_gainprm[pa, 0] = kp
                m.actuator_biasprm[pa, 1] = -kp; m.actuator_biasprm[pa, 2] = -kd
            d.ctrl[pa] = fr[c]                              # position target only (velocity target = 0)
            if tau is not None:                             # headroom: clip(PD, [-τ-G, τ-G]) + G = clip(PD+G, ±τ)
                g = d.qfrc_applied[dof]
                m.jnt_actfrcrange[jid] = (-tau - g, tau - g)
        mujoco.mj_step(m, d)
        pacer.tick()

    # ramp from rest to the first frame as PD targets — do NOT teleport (snaps coupled joints).
    home = np.array([d.qpos[qadr[n]] for n in names])
    nwarm = max(1, int(round(0.5 / dt)))
    kp0f = kp_seq[0] if kp_seq is not None else None
    for k in range(nwarm):
        a = (k + 1) / nwarm
        step_to(home * (1.0 - a) + q[0] * a, kp0f)
    for i in range(len(q)):
        step_to(q[i], kp_seq[i] if kp_seq is not None else None)
    msg = f"[replay] played {len(q)} frames ({len(q) * dt:.2f}s) of {Path(args.motion).name}"
    msg += pacer.report(args.render_hz)
    print(msg, flush=True)
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
