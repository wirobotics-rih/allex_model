"""Replay a baked ALLEX motion in Isaac Sim on the **Newton** backend (IsaacLab-Newton = MuJoCo-Warp).

Companion to `replay_physx.py` (same USD, same motions, same control scheme) — this one runs the
physics on **Newton** instead of PhysX. Newton in Isaac is used through IsaacLab's wrapper
(`isaaclab_newton`), which routes contact through MuJoCo-Warp; unlike the standalone
`newton/replay.py`, this path **does resolve self-contact**.

Why IsaacLab and not raw `isaacsim.physics.newton`: on Isaac Sim 6.0 the raw backend's native mesh
collision needs Warp ≥1.14 tile-BVH kernels, but Isaac ships `omni.warp.core 1.12` — so the raw path
crashes at collision-kernel codegen. IsaacLab-Newton sidesteps that (MuJoCo-Warp collision), so it is
the clean, working way to run Newton in Isaac today.

Drive scheme (identical to the other examples): gravity **ON**, PD position target from the recorded
trajectory using the USD's **native drive gains** (ImplicitActuator with `stiffness/damping=None` →
keep the imported gains), velocity target 0 (D term −kd·q̇), and gravity
comp fed forward as joint efforts (MuJoCo `qfrc_bias`, swappable to full dynamics compensation
later). **Per-frame `kp` from the motion is applied when present**, with kd scaled ∝√kp to hold ζ (like the MuJoCo example —
the mujoco_warp backend integrates the PD implicitly, so low-gain compliant phases are stable),
which is why this example defaults to `demo1.npz`. The finger/waist couplings resolve automatically —
Newton reads the USD's `MjcEqualityJointAPI` attributes (the MJCF's exact polynomial; PhysX readers
use the affine mimic joints instead).

Physics and rendering are decoupled: physics always steps at 1/dt; `--gui` just opens the viewport,
and `--record` dumps the joint trajectory (MuJoCo qpos order) to an npz for offline rendering
(e.g. tests/contact_stability/render_from_qpos.py) without touching the physics loop.

Run:  python replay_newton.py [--motion ../motions/demo1.npz] [--usd ../../usd/ALLEX.usd]
                              [--mjcf ../../mjcf/ALLEX.xml] [--gui] [--record /tmp/newton_qpos.npz]
Requires: an Isaac Sim 6.x Python env **with IsaacLab + isaaclab_newton installed**, plus `mujoco`
(gravity-comp oracle). Needs an NVIDIA GPU. No ROS, no sidecar, no internal packages.
"""
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", default=str(HERE.parents[1] / "usd" / "ALLEX.usd"))
    ap.add_argument("--mjcf", default=str(HERE.parents[1] / "mjcf" / "ALLEX.xml"),
                    help="gravity-comp oracle (its masses match the USD)")
    ap.add_argument("--motion", default=str(HERE.parent / "motions" / "demo1.npz"))
    ap.add_argument("--gui", action="store_true", help="watch live in the Isaac Sim viewport")
    ap.add_argument("--record", default=None, metavar="OUT.npz",
                    help="record qpos (MuJoCo joint order) for offline rendering")
    args, _ = ap.parse_known_args()

    z = np.load(args.motion, allow_pickle=True)
    names = [str(x) for x in z["joint_names"]]
    q = z["q"].astype(np.float32)
    dt = float(z["dt"])
    kp = z["kp"].astype(np.float32) if "kp" in z else None   # per-frame gains (optional)

    from isaaclab.app import AppLauncher
    simulation_app = AppLauncher(headless=not args.gui).app

    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, build_simulation_context
    from isaaclab_newton.assets import Articulation
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    import mujoco
    import torch

    dev = "cuda:0"
    sim_cfg = SimulationCfg(                                 # gravity ON (default -9.81)
        dt=dt,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(njmax=400, nconmax=200, ls_iterations=20,
                                       cone="pyramidal", integrator="implicitfast", impratio=1),
            num_substeps=1, debug_mode=False),
    )
    art_cfg = ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(usd_path=args.usd),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        # stiffness/damping=None -> keep the USD's own imported drive gains (native, like PhysX example)
        actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)},
    )

    # Ground at fixed-mount level, same as mjcf/scene.xml.
    # NOT at z=0: the base spawns at the origin, so a z=0 ground intersects the lower-torso collision
    # meshes and the contact forces shake the whole arm (wrist/finger excursions past their limits).
    with build_simulation_context(device=dev, auto_add_lighting=True,
                                  add_ground_plane=False, sim_cfg=sim_cfg) as sim:
        sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg(),
                                        translation=(0.0, 0.0, -0.6))
        sim._app_control_on_stop_handle = None
        robot = Articulation(art_cfg.replace(prim_path="/World/Robot"))
        sim.reset()
        jnames = list(robot.joint_names)
        print(f"[replay_newton] joints={len(jnames)} init={robot.is_initialized} "
              f"dynamic_gains={kp is not None}", flush=True)

        # motion column -> Newton joint id (by name)
        mapped = [(c, jnames.index(n)) for c, n in enumerate(names) if n in jnames]
        assert len(mapped) == len(names), f"only mapped {len(mapped)}/{len(names)} joints"
        mcols = np.array([m[0] for m in mapped])
        jids = torch.tensor([m[1] for m in mapped], device=dev)
        qt = torch.as_tensor(q, device=dev)                  # [T, 48]
        kpt = torch.as_tensor(kp, device=dev) if kp is not None else None

        # --- MuJoCo gravity-comp oracle: qfrc_bias(pose, qvel=0) -> effort on ALL joints (incl. the
        # coupled followers — like the MuJoCo example's qfrc_applied[:] and the PhysX example's
        # all-dof efforts). Feeding only the actuated 48 leaves e.g. Waist_Upper's gravity load to be
        # carried through the coupling by Waist_Lower's PD — which sags in low-gain compliant phases.
        m = mujoco.MjModel.from_xml_path(args.mjcf)
        md = mujoco.MjData(m)
        n2q = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
                        for n in jnames])                    # Newton joint -> MuJoCo qpos addr
        n2d = np.array([int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
                        for n in jnames])                    # Newton joint -> MuJoCo dof addr
        all_jids = torch.arange(len(jnames), device=dev)

        def gravcomp_effort(jp_np):                          # jp_np: [njoint] Newton joint order
            md.qpos[n2q] = jp_np; md.qvel[:] = 0.0
            mujoco.mj_forward(m, md)
            return md.qfrc_bias[n2d].astype(np.float32)

        frames, ftimes = [], []
        stride = max(1, int(round((1.0 / 25.0) / dt)))       # ~25 fps capture for --record
        tick = [0]

        def step_to(fr, fkp=None, fkv=None):                 # fr: [48] position target (mapped cols)
            jp = robot.data.joint_pos.torch[0].detach().cpu().numpy()
            eff = torch.as_tensor(gravcomp_effort(jp), device=dev)[None, :]
            if fkp is not None:                              # per-frame gains (dynamic kp/kv motion)
                robot.write_joint_stiffness_to_sim_index(stiffness=fkp[None, :], joint_ids=jids)
                robot.write_joint_damping_to_sim_index(damping=fkv[None, :], joint_ids=jids)
            robot.set_joint_position_target(fr[None, :], joint_ids=jids)
            robot.set_joint_velocity_target_index(target=zero[None, :], joint_ids=jids)   # 0 → −kd·q̇
            robot.set_joint_effort_target(eff, joint_ids=all_jids)   # gravity-comp feed-forward, all dofs
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)
            if args.record and tick[0] % stride == 0:
                jpn = robot.data.joint_pos.torch[0].detach().cpu().numpy()
                qmj = np.zeros(m.nq, np.float32); qmj[n2q] = np.nan_to_num(jpn)
                frames.append(qmj); ftimes.append(tick[0])
            tick[0] += 1

        # ramp from home to the first frame (no teleport, which would snap the couplings)
        # Per-frame gains: recording kp + kd scaled ∝√kp to hold the model's ζ
        # (kd = kd0·√(kp/kp0), kp0/kd0 = the USD drive gains), zero velocity target.
        # Without this, demo1's clasp segment (dynamic kp up to ~1068 on Wrist_Pitch vs
        # static 500) folds the wrists — RMS 15.9°/max 72° measured.
        kp0 = robot.data.joint_stiffness.torch[0, jids].clone()
        kd0 = robot.data.joint_damping.torch[0, jids].clone()

        def gains(i):
            if kpt is None:
                return None, None
            fkp = kpt[i, mcols]
            return fkp, kd0 * torch.sqrt(fkp / kp0)          # ζ-preserving damping

        home = robot.data.joint_pos.torch[0, jids].clone()
        zero = torch.zeros_like(home)
        nwarm = max(1, int(round(0.5 / dt)))
        kp_w, kv_w = gains(0)
        for k in range(nwarm):
            a = (k + 1) / nwarm
            step_to(home * (1.0 - a) + qt[0, mcols] * a, kp_w, kv_w)
        for i in range(len(q)):
            fkp, fkv = gains(i)
            step_to(qt[i, mcols], fkp, fkv)
        print(f"[replay_newton] played {len(q)} frames ({len(q) * dt:.2f}s) of {Path(args.motion).name}",
              flush=True)
        if args.record:
            np.savez_compressed(args.record, t=np.array(ftimes),
                                qpos=np.stack(frames)[:, None, :], dt=dt)   # [F,1,nq] (1 robot)
            print(f"[replay_newton] recorded {len(frames)} frames -> {args.record}", flush=True)

    simulation_app.close()


if __name__ == "__main__":
    main()
