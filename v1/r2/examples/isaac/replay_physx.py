"""Replay a baked ALLEX motion in Isaac Sim (PhysX): gravity compensation + native PD.

Uses the USD's **native PhysX position drive** (the model's own kp/kd baked in by the emitter — no
set_gains), **gravity ON**, and gravity compensation fed forward as joint efforts (MuJoCo
qfrc_bias). The model's PhysX mimic couplings resolve finger/waist joints automatically. The velocity
target is 0, so the D term is −kd·q̇ (τ = kp·(q_des − q) − kd·q̇, the same law as the MuJoCo example).

Physics steps every dt; with --gui the viewport is redrawn only at --render-hz (not every physics
step, which would render at 1/dt = 200 Hz), and playback is paced to wall-clock. The final line
reports true wall time vs real-time — PhysX + the per-step joint API here is heavy, so this may
read >1.0x (slower than real-time) on many machines; that is expected, not a stall.

Run:  python replay_physx.py [--motion ../motions/hello.npz] [--gui] [--render-hz 30]
        [--usd ../../usd/ALLEX.usd] [--mjcf ../../mjcf/ALLEX.xml]
Requires an Isaac Sim Python env with `mujoco` installed (USD = PhysX dynamics; MJCF = the
gravity-comp model). No ROS, no sidecar, no internal packages.
"""
import argparse
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PRIM = "/World/ALLEX"


class RealtimePacer:
    """Throttle the viewport redraw to render_hz and pace playback to wall-clock.

    Isaac's world.step has no real-time throttle, and rendering every physics step redraws at
    1/dt (200 Hz). Call tick() once per physics step: it redraws via render_fn only every
    render_every steps and sleeps only the *remainder* of dt, so playback tracks real-time when
    the machine keeps up. A separate never-reset anchor (`start`) keeps report() honest — PhysX
    here is heavy enough that it may stay >1.0x, in which case there is simply no slack to sleep.
    render_fn=None (headless) makes tick() a full no-op: run at full speed, no report."""

    def __init__(self, render_fn, dt, render_hz):
        self.render_fn, self.dt = render_fn, dt
        self.render_every = max(1, round(1.0 / (render_hz * dt)))
        self.anchor = self.start = None
        self.n = 0

    def tick(self):
        if self.render_fn is None:
            return
        if self.n % self.render_every == 0:                # redraw at render_hz, not every step
            self.render_fn()
        self.n += 1
        if self.anchor is None:
            self.anchor = self.start = time.perf_counter()
        slack = self.anchor + self.n * self.dt - time.perf_counter()   # sleep only the remainder
        if slack > 0:
            time.sleep(slack)
        elif slack < -0.1:                                 # >100 ms behind -> reset PACING only
            self.anchor = time.perf_counter() - self.n * self.dt       # (start stays, report honest)

    def report(self, render_hz):
        if self.start is None:                             # headless / no render step taken
            return ""
        wall = time.perf_counter() - self.start
        return f" | wall {wall:.2f}s ({wall / (self.n * self.dt):.2f}x real-time @ {render_hz:g}Hz)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", default=str(HERE.parents[1] / "usd" / "ALLEX.usd"))
    ap.add_argument("--mjcf", default=str(HERE.parents[1] / "mjcf" / "ALLEX.xml"))
    ap.add_argument("--motion", default=str(HERE.parent / "motions" / "hello.npz"))
    ap.add_argument("--gui", action="store_true", help="watch live in the Isaac Sim viewport")
    ap.add_argument("--render-hz", type=float, default=30.0,
                    help="viewport redraw rate; physics always steps at 1/dt (only affects --gui)")
    ap.add_argument("--record", default=None, metavar="OUT.npz",
                    help="record qpos (MuJoCo joint order) for offline rendering")
    args = ap.parse_args()

    from isaacsim import SimulationApp
    sim = SimulationApp({"headless": not args.gui})        # MUST precede any isaacsim.* import
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import add_reference_to_stage
    import mujoco

    z = np.load(args.motion, allow_pickle=True)
    names = [str(x) for x in z["joint_names"]]
    q = z["q"].astype(np.float32)
    dt = float(z["dt"])

    m = mujoco.MjModel.from_xml_path(args.mjcf)             # gravity-comp oracle (qfrc_bias at qvel=0)
    md = mujoco.MjData(m)

    add_reference_to_stage(args.usd, PRIM)
    world = World(physics_dt=dt, rendering_dt=dt, stage_units_in_meters=1.0)  # gravity ON
    art = Articulation(prim_paths_expr=PRIM, name="allex"); world.scene.add(art)
    world.reset()

    if args.gui:                                           # USD ships no light/camera -> add for viewport
        from isaacsim.core.utils.stage import get_current_stage
        from isaacsim.core.utils.viewports import set_camera_view
        from pxr import Sdf, UsdLux
        stage = get_current_stage()
        UsdLux.DistantLight.Define(stage, Sdf.Path("/World/Key")).CreateIntensityAttr(2500.0)
        UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Sky")).CreateIntensityAttr(300.0)
        set_camera_view(eye=[2.78, 0.0, 1.49], target=[0.05, 0.0, 0.5])

    dof = list(art.dof_names); ndof = len(dof)
    qadr = np.full(ndof, -1, int); dadr = np.full(ndof, -1, int)   # PhysX dof -> MuJoCo qpos/dof addr
    for i, jn in enumerate(dof):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j >= 0:
            qadr[i] = int(m.jnt_qposadr[j]); dadr[i] = int(m.jnt_dofadr[j])
    pairs = [(c, dof.index(n)) for c, n in enumerate(names) if n in dof]   # motion col -> PhysX dof
    # Gains and torque limits are the model's own (the USD drive kp/kv + maxForce baked in by the
    # emitter) — this example uses them as-is and does not call set_gains.

    def gravity_ff(qP):                                    # qP: measured positions (PhysX dof order)
        md.qpos[:] = 0.0; md.qvel[:] = 0.0
        for i in range(ndof):
            if qadr[i] >= 0: md.qpos[qadr[i]] = qP[i]
        mujoco.mj_forward(m, md)
        g = np.zeros((1, ndof), np.float32)
        for i in range(ndof):
            if dadr[i] >= 0: g[0, i] = md.qfrc_bias[dadr[i]]
        return g

    def targets(fr):
        t = np.zeros((1, ndof), np.float32)
        for c, di in pairs:
            t[0, di] = fr[c]
        return t

    pacer = RealtimePacer(world.render if args.gui else None, dt, args.render_hz)

    zero_v = np.zeros((1, ndof), np.float32)
    frames, ftimes, tick = [], [], [0]
    stride = max(1, int(round((1.0 / 25.0) / dt)))         # ~25 fps capture for --record

    def step_to(fr):
        cur = art.get_joint_positions()
        if cur is not None:
            art.set_joint_efforts(gravity_ff(cur[0]))      # gravity comp feed-forward
        art.set_joint_position_targets(targets(fr))        # PD position target (native USD drive)
        art.set_joint_velocity_targets(zero_v)              # velocity target 0 → −kd·q̇
        world.step(render=False)                           # physics only; pacer throttles the redraw
        pacer.tick()
        if args.record and tick[0] % stride == 0:
            jp = art.get_joint_positions()
            if jp is not None:
                qmj = np.zeros(m.nq, np.float32)
                for i in range(ndof):
                    if qadr[i] >= 0:
                        qmj[qadr[i]] = jp[0][i]
                frames.append(qmj); ftimes.append(tick[0])
        tick[0] += 1

    # ramp from the default pose to the first recorded frame as PD targets — do NOT teleport
    # joint positions, which would snap the passive mimic-coupled joints and blow up the solver.
    cur = art.get_joint_positions()
    home = (np.array([cur[0][dof.index(n)] for n in names], np.float32)
            if cur is not None else np.zeros(len(names), np.float32))
    nwarm = max(1, int(round(0.5 / dt)))
    for k in range(nwarm):
        a = (k + 1) / nwarm
        step_to(home * (1.0 - a) + q[0] * a)
    for i in range(len(q)):
        step_to(q[i])
    msg = f"[replay] played {len(q)} frames ({len(q) * dt:.2f}s) of {Path(args.motion).name}"
    msg += pacer.report(args.render_hz)                    # true wall time vs real-time (empty if headless)
    print(msg, flush=True)
    if args.record:
        np.savez(args.record, qpos=np.stack(frames), dt=dt * stride, label="physx")
        print(f"[replay] recorded {len(frames)} frames -> {args.record}", flush=True)
    sim.close()


if __name__ == "__main__":
    main()
