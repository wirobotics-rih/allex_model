# ALLEX Simulation Model

[![License](https://img.shields.io/github/license/wirobotics-rih/allex_model)](./LICENSE)

**ALLEX** is an upper-body humanoid robot by WIRobotics, built for dexterous
manipulation and learning-based robotics. It combines whole-body compliance across the
arms, hands, neck, and waist with human-level dexterity from two high-DOF hands, and is
engineered for high backdrivability and low distal mass to keep the sim-to-real gap small.

This repository is a multi-format simulation model of ALLEX, provided in **MJCF**, **URDF**,
and **USD** with a shared mesh set. The same kinematics, inertials, and joint coupling are
projected into each format so the robot behaves consistently across MuJoCo and the
Isaac / OpenUSD ecosystem, and stays consistent for ROS 2 tooling (RViz, MoveIt).

- **48 actuated DOF** — two 7-DOF arms, two 15-DOF five-finger hands, a 2-DOF waist, and a
  2-DOF neck.
- 60 revolute joints total; 12 are passively coupled — 10 finger couplings plus
  2 waist-linkage joints (see [Joint coupling](#joint-coupling)).
- Two hardware revisions, each in its own folder: **`v1/r1`** (`1.1.0`, research-prototype v1)
  and **`v1/r2`** (`1.2.0`, research-prototype v2) — see [Versioning](#versioning).

> This is a simulation model of **ALLEX**, the humanoid robot under development at
> WIRobotics. The hardware is currently at **research-prototype v2**, with a limited
> **research edition** shipping to research partners later this year. These files are a
> research/simulation model provided for evaluation and to demonstrate a small sim-to-real
> gap — not the production/manufacturing model.

## Demo

The simulation matches the real ALLEX down to joint torque and fingertip contact force — a
small sim-to-real gap made possible by both a physically accurate model **and** the real
robot's mechanical **transparency** (high backdrivability, low distal mass), which makes those
forces faithfully observable and reproducible. These demos show it: dynamic whole-arm motion
tracked at an **arm-torque RMS error under 5.3 N·m**, and force sensing from kilogram payloads
down to **tens of grams** at the fingertip — weighing bolts on a balance, and reading contact
force while writing, grasping, and opening a can.

[![Real Robot and Simulation — Matched Down to the Force](https://img.youtube.com/vi/5fsfo_FZDS0/hqdefault.jpg)](https://youtu.be/5fsfo_FZDS0)
[![Capturing the Precise Contact Force](https://img.youtube.com/vi/GF9TSDP0K8c/hqdefault.jpg)](https://youtu.be/GF9TSDP0K8c)

## Layout

```
allex_model/
├─ v1/                     # product line: ALLEX
│  ├─ r1/                  # hardware revision 1 (research-prototype v1)
│  │  ├─ mjcf/
│  │  │  ├─ ALLEX.xml      # robot model (MuJoCo)
│  │  │  └─ scene.xml      # ALLEX.xml + ground plane, lighting (load this one)
│  │  ├─ urdf/
│  │  │  └─ ALLEX.urdf     # robot model (ROS 2 / RViz / MoveIt — kinematics, not dynamics)
│  │  ├─ usd/
│  │  │  └─ ALLEX.usd      # robot model (Isaac Sim / OpenUSD) — EXPERIMENTAL
│  │  ├─ meshes/           # tessellated visual + collision geometry (STL)
│  │  └─ examples/         # runnable examples (motion replay) + recorded motions
│  └─ r2/                  # hardware revision 2 (research-prototype v2) — same layout as r1
├─ LICENSE
└─ MESHES-LICENSE
```

## Getting the files

The USD models (`v1/*/usd/*.usd`) are stored with **[Git LFS](https://git-lfs.com)**; all other
files (MJCF, URDF, meshes, examples) are regular Git files. Install Git LFS once before cloning:

```bash
git lfs install                     # once per machine (after installing git-lfs, e.g. apt install git-lfs)
git clone https://github.com/wirobotics-rih/allex_model.git
```

If you cloned without Git LFS, each `ALLEX.usd` is a small text pointer file instead of the
model and will fail to open — run `git lfs pull` inside the repository to fetch the real files.
MJCF/URDF users don't need Git LFS (`GIT_LFS_SKIP_SMUDGE=1 git clone …` skips the USD download).
GitHub's **Download ZIP** and the **Source code** archives on the Releases page include the real
USD files, so they work without Git LFS.

## Quick start

**MuJoCo**
```python
import mujoco
model = mujoco.MjModel.from_xml_path("v1/r2/mjcf/scene.xml")
data  = mujoco.MjData(model)
# or: python -m mujoco.viewer --mjcf=v1/r2/mjcf/scene.xml
```

For a runnable demo — recorded-motion playback under PD position control with
gravity-compensation feed-forward — see [`v1/r2/examples/`](./v1/r2/examples/) (each revision
ships its own `examples/`).

**ROS 2 / RViz / MoveIt**

This repository ships the model files only — it is **not** a ROS package (no `package.xml`).
The URDF references meshes as `package://allex_description/...`, so loading it in RViz
requires the `allex_description` package on your ament path. That package — together with
launch files, `ros2_control`, gravity compensation, and MoveIt configuration — is provided
by the separate `allex_ros2` workspace (published separately), which consumes this model.

The URDF is intended for **kinematics and integration** — RViz visualization, MoveIt
planning, and ROS 2 — not dynamics. **Gazebo is not supported** (its physics does not
reliably handle the coupling joints; see [Per-format notes](#per-format-notes)). For
dynamics, use MJCF or USD.

**Isaac Sim / OpenUSD** *(experimental)*
```python
from pxr import Usd
stage = Usd.Stage.Open("v1/r2/usd/ALLEX.usd")
```
> The USD export is experimental and still being validated — see
> [Per-format notes](#per-format-notes). Prefer MJCF or URDF for now.

## Per-format notes

All formats share the same base conventions — **meters / kilograms**, **Z** up, root link
**`Base_Link`** — and the same kinematics and inertials. Control-related fields and units,
however, differ by runtime:

- **MJCF (MuJoCo).** Position actuators carry PD gains (`kp`/`kv`, radian-space), torque
  limits (`actuatorfrcrange`), and joint ranges. MuJoCo has no joint *velocity*-limit
  field, so velocity limits are **not** encoded here — enforce them in your controller if
  needed.
- **URDF (ROS 2 — RViz / MoveIt).** Per-joint position, effort, and velocity limits are
  included; PD gains are **not** in the URDF (they live in the `ros2_control` config of the
  separate `allex_ros2` workspace). Meshes are referenced via `package://allex_description`
  (see [Quick start](#quick-start)). Use the URDF for **kinematics and integration**
  (visualization, motion planning, ROS 2) — **not dynamics**. **Gazebo is not supported:**
  its physics (gz-physics on Jazzy) does not reliably handle the mimic/coupling joints —
  the finger DIP/IP couplings and the waist 4-bar linkage — so contacts, and especially
  gravity compensation propagated through the waist coupling, are wrong. Use **MJCF** or
  **USD** for dynamics.
- **USD (Isaac Sim / OpenUSD) — experimental.** Both a PhysX and a Newton/MJC schema are
  emitted. Drive gains follow the UsdPhysics convention — **per-degree** units (the
  radian-space `kp`/`kv` scaled by π/180) — and the same values apply to both the PhysX and
  Newton backends, which convert to their internal units on import. The finger coupling depends on
  the backend: PhysX reads a linear approximation (as in the URDF), and Newton with its MuJoCo
  solver reads the exact polynomial of the MJCF (see [Joint coupling](#joint-coupling)). Newton support in Isaac Sim is itself experimental —
  prefer MJCF or URDF for now.

## Control modes: Direct and Spline

ALLEX joints are driven by one control law, a PD servo with a velocity reference and a
feed-forward torque:

$$
\tau = k_p\,(q_{\mathrm{desired}} - q) + k_d\,(\dot{q}_{\mathrm{desired}} - \dot{q}) + \tau_{\mathrm{ff}}
$$

The common simulator position servo (e.g. MuJoCo's `<position kp kv>`, used by the MJCF here) is
the special case $\dot{q}_{\mathrm{desired}} = 0$: $\tau = k_p\,(q_{\mathrm{desired}} - q) - k_d\,\dot{q}$,
where $k_d$ acts only as damping.

When the trajectory is generated outside the robot and streamed to it, the controller runs in one
of two modes. They differ in **how large the command steps are**, not in whether
$\dot{q}_{\mathrm{desired}}$ is used:

| | Direct | Spline |
|---|---|---|
| Command handling | external commands are passed through as-is (stepwise) | the controller interpolates the commands into a smooth 1 kHz trajectory |
| Added delay | none | small (interpolation) |
| Step size seen by the servo | set by the sender's rate — large at 50–100 Hz | always a 1 kHz step, regardless of the sender's rate |
| Gains | each step is multiplied by $k_p$, so $k_p$ is limited and more $k_d$ is needed to suppress overshoot/vibration | the full gains can be used |

Sending Direct commands at 1 kHz gives the same steps as Spline, so the same gains apply.

The 1 kHz above is the rate of the real robot's controller, not of the simulation. The MJCF steps
at 500 Hz (`timestep="0.002"`), and the recorded motions in `examples/` are sampled at 200 Hz;
`examples/mujoco/replay.py` sets the simulation step to the motion's sample period (200 Hz) and
sends one sample per step with $\dot{q}_{\mathrm{desired}} = 0$.

**To command Spline-style motion, provide `qd_desired`** ($\dot{q}_{\mathrm{desired}}$, the
trajectory's own velocity) together with `q_desired`. A command with no `qd_desired` is treated
as $\dot{q}_{\mathrm{desired}} = 0$, a stationary step. In MuJoCo, the stock `<position>` actuator
cannot take a velocity reference. With the MJCF here, the simplest way is to keep the actuators as
they are and add the missing term yourself: the `<position kp kv>` actuator already produces
$k_p\,(q_{\mathrm{desired}} - q) - k_d\,\dot{q}$, so adding
$k_d\,\dot{q}_{\mathrm{desired}}$ to `qfrc_applied` for that joint gives the full law. Note that
`qfrc_applied` is not clamped by the joint torque limit (`actuatorfrcrange`). Alternatively, split
each actuator into a `position` (kp) plus a `velocity` (kv) actuator — in that case set `kv="0"` on
the existing `<position>` actuator, otherwise the damping is applied twice.

## Gravity compensation

The default gains are **impedance-style**: they are tuned to be compliant rather than stiff, as on
the real robot, and they assume that the controller adds a gravity-compensation feed-forward torque
($\tau_{\mathrm{ff}}$ in the control law above). **Gravity compensation is not built into the model
files.** If you drive the position actuators without it, the arms sag under their own weight — about
6° at the shoulder on `v1/r2` with the arm held out forward.

The 14 arm joints of the MJCF carry `actuatorgravcomp="true"`. That attribute only says that a
gravity-compensation force, when one is enabled, counts as actuator force and is limited by
`actuatorfrcrange`. No body sets `gravcomp`, so it has no effect as published.

Two ways to add the compensation in MuJoCo — use one, not both:

- **In your controller**, as the examples do: compute the gravity torque for the current pose and add
  it as a feed-forward torque. See `examples/mujoco/replay.py`, which also shifts the torque limit so
  that it covers PD plus compensation.
- **With MuJoCo's built-in `gravcomp`**: set it on the bodies when loading the model.
  ```python
  import mujoco
  spec = mujoco.MjSpec.from_file("v1/r2/mjcf/scene.xml")
  for body in spec.bodies:
      if body.name != "world":
          body.gravcomp = 1
  model = spec.compile()
  ```
  This gives the same result as the feed-forward in the example; on the 14 arm joints the
  compensation then goes through the actuator torque limit.

For USD (PhysX / Newton), compensate in your controller; see `examples/isaac/`.

## Joint coupling

Two passive couplings are baked into the model:

- **Fingers — 10 joints.** Each finger's distal joint follows its proximal one
  (finger `DIP ← PIP`, thumb `IP ← MCP`).
- **Waist — 2 joints.** The upper and dummy pitch joints follow `Waist_Lower_Pitch` at a
  ±1 ratio (a parallel pitch linkage). This relation is linear and exact in every format.

The finger coupling is the same physical relationship everywhere, but it is projected
differently to match each runtime:

| Format | Finger coupling representation |
|---|---|
| MJCF | exact **polynomial** (`equality` joint, quartic) |
| USD read by Newton (MuJoCo solver) | the same exact **polynomial** (`MjcEqualityJointAPI`) |
| URDF, USD read by PhysX | **linear approximation** (least-squares fit through the origin over the full range of motion) |

The MJCF and the USD's Newton/MJC schema carry the exact polynomial; for URDF and PhysX consumers
the finger coupling is a linear approximation of it. Expect a small deviation away from the origin — if
your application is sensitive to fingertip kinematics, validate against the MJCF model.

## Versioning

Models are versioned `MAJOR.MINOR.PATCH`, and each hardware revision lives in its own folder
`v<MAJOR>/r<MINOR>`; the version is also embedded in every model file (a banner comment in
MJCF/URDF, `customLayerData` in USD).

- **MAJOR** — product line (`1` = ALLEX); the `v<MAJOR>/` folder.
- **MINOR** — hardware revision within the line; `1.N` = `v1/rN` (`1.1` = research-prototype
  v1, `1.2` = research-prototype v2).
- **PATCH** — a model-file update for the same hardware (e.g. re-measured inertia, friction or
  gain corrections).

Earlier releases (`0.1.x`, `0.2.x`) were published on the `proto_v1` / `proto_v2` branches
with the model files at the repository root.

## Contributing

These files are generated from an internal single source of truth and published here as a
read-only mirror, so please **do not edit the model files directly** — changes belong
upstream and would otherwise be overwritten on the next release. For corrections, bug
reports, or feature requests (missing joint limits, coupling accuracy, added formats, etc.),
open an issue in this repository or contact the WIRobotics simulation team.

## License

The robot description and configuration files (`v1/*/mjcf/`, `v1/*/urdf/`, `v1/*/usd/`) are released under
the **BSD 3-Clause License** — see [LICENSE](./LICENSE). The 3D mesh geometry
(`v1/*/meshes/*.stl`, both visual and collision) is **not** BSD-licensed; it is provided as
reference geometry for evaluation only, under separate terms — see
[MESHES-LICENSE](./MESHES-LICENSE).
