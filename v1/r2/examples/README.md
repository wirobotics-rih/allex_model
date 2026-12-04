# ALLEX examples

Minimal, self-contained examples that load the published ALLEX model and replay a recorded
motion. No ROS, no sidecar, no internal packages — just the model files in this repository.

Each backend uses its own Python environment (they are not interchangeable — e.g. Isaac Sim
pins Python 3.12). Install the simulator per its official guide; see **Requirements** in each
section below. The MuJoCo example is the simplest and the recommended starting point.

## Control law

The model carries **one gain set** (`ALLEX.xml`: one `<position kp kv>` per joint; the USD's drive
stiffness/damping hold the same values). Every example uses the same law,
`τ = kp·(q_des − q) − kd·q̇` — a position servo with **no velocity target** (`dq_target = 0`), the
standard RL sim-to-real convention — with gravity compensation fed forward.

This is the special case `q̇_desired = 0` of the robot's full law
`τ = kp·(q_desired − q) + kd·(q̇_desired − q̇) + τ_ff`. To command **Spline**-style motion instead,
also provide **`qd_desired`** (the trajectory's own velocity — the motions' `qd`) as the velocity
reference. See **Control modes: Direct and Spline** in the top-level README for how the two modes
differ.

## `mujoco/replay.py` — recorded-motion playback (MuJoCo)

Dynamic playback with native MuJoCo actuators: loads `mjcf/scene.xml` (`ALLEX.xml`, one
`<position kp kv>` servo per joint, no velocity target). Gravity comp is fed forward, and each step the joint's `actuatorfrcrange` is shifted to
`[-τ-G, +τ-G]` so the single motor limit clamps gravity-comp + PD **together** (`clip(PD + G, ±τ)`).
`mj_step` enforces the passive finger (`DIP←PIP`, `IP←MCP`) and waist couplings. A per-frame `kp`
from the motion is applied when present, with `kd` scaled ∝√kp to hold ζ. Each scene adds a
floor, directional light, and tuned headlight, so `--gui` is lit and shaded; the floor sits below the
fixed base and is never contacted (pass `--model .../ALLEX.xml` for the robot alone). With `--gui`
the viewport is redrawn at `--render-hz` (default 30), decoupled from the physics rate, and
playback is paced to wall-clock.

**Requirements:** Python ≥ 3.10; `pip install mujoco numpy` (see the
[MuJoCo install docs](https://mujoco.readthedocs.io/en/stable/python.html)). No GPU needed.
Tested with MuJoCo 3.5.0 and NumPy 2.3.1 on Python 3.12.

```bash
python mujoco/replay.py --gui                    # omit --gui to run headless
# options: --motion motions/<name>.npz   --model <scene.xml override>   --render-hz 60
```

Expect a few degrees of tracking lag during fast motion (PD control, not a kinematic teleport).

## `isaac/replay_physx.py` — recorded-motion playback (Isaac Sim / PhysX)

Loads the USD and replays the trajectory under PhysX with **gravity on**: the USD's native
position drive does the PD (torque capped by the drive's `maxForce` — the model's own torque
limit), with gravity comp fed forward as joint efforts and the velocity target left at 0 (`−kd·q̇`).
Gains are the USD's own (this example does not apply the motion's
per-frame `kp`/`kv`), which is why it ships with `hello.npz`. The drive's `maxForce` clamps the **PD only** (gravity is a separate effort on top);
PhysX's drive limit is symmetric, so it can't do the combined `clip(PD + G, ±τ)` headroom the MuJoCo
example does — an accepted difference, as PhysX is not the accuracy reference. The model's PhysX mimic
couplings resolve the finger/waist joints automatically. Expect small tracking lag during fast motion.

**Requirements:** NVIDIA Isaac Sim 6.x on Python 3.12 — install per the
[Isaac Sim install docs](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html);
also `pip install mujoco` (used for the gravity-comp model). Needs an NVIDIA GPU. Developed
against Isaac Sim 6.x — still being validated.

```bash
python isaac/replay_physx.py --gui                  # omit --gui for headless
```

The gravity-comp model is the repo's `mjcf/ALLEX.xml` (its masses match the USD). The USD
export is experimental — prefer the MuJoCo example for now.

## `isaac/replay_newton.py` — recorded-motion playback (Isaac Sim / Newton backend)

Same USD, motions, and control scheme as `replay_physx.py`, but the physics runs on **Newton**
(MuJoCo-Warp) instead of PhysX, through IsaacLab's `isaaclab_newton` wrapper — contact goes through
MuJoCo-Warp, so mesh self-contact resolves. Gravity on, gravity comp fed forward as joint efforts,
velocity target 0. **The motion's per-frame `kp` is applied** with the damping rescaled ∝√kp to hold
the model's ζ (the mujoco_warp backend integrates the PD implicitly, so the low-gain compliant phases
of `demo1` — which the PhysX example can't track — are stable here; it defaults to `demo1.npz`) —
without this, the fixed wrist gains fold under the hand-clasp load. Physics and
rendering are decoupled: physics always steps at 1/dt; `--record out.npz` dumps the joint trajectory
for offline rendering without touching the physics loop.

It uses IsaacLab rather than raw `isaacsim.physics.newton` on purpose: on Isaac Sim 6.0 the raw
backend's native mesh collision needs Warp ≥1.14 tile-BVH kernels while Isaac ships
`omni.warp.core 1.12`, so the raw path crashes at collision-kernel codegen. IsaacLab-Newton
(MuJoCo-Warp collision) is the clean working way to run Newton in Isaac today.

**Requirements:** an Isaac Sim 6.x Python env **with IsaacLab + `isaaclab_newton` installed** (heavier
than the raw-Isaac `replay_physx.py`), plus `pip install mujoco` (gravity-comp oracle). NVIDIA GPU.

```bash
python isaac/replay_newton.py --gui   # in an Isaac Sim + IsaacLab env; omit --gui for headless
# options: --motion motions/<name>.npz   --record /tmp/qpos.npz (offline-render dump)
```

## `motions/`

ALLEX supports **MIT Mode** actuator control — a feed-forward torque plus a PD term,
`τ = τ_ff + kp·(q_des − q) + kv·(q̇_des − q̇)`. These demos are a simple showcase of it: each
example applies a gravity-compensation torque as the feed-forward `τ_ff` on top of PD tracking of
the recorded positions (`q_des`), with the velocity reference left at 0 (see [Control law](#control-law)).
The motions below are pre-sampled joint trajectories as `*.npz`:

| key | meaning |
|---|---|
| `joint_names` | `[ndof]` joint names — map the columns onto the MJCF/URDF/USD by name |
| `dt` | sample period [s] |
| `q` | `[frames, ndof]` joint positions [rad] |
| `qd` | `[frames, ndof]` reference joint velocity [rad/s] (use as `qd_desired` for Spline-style commands) |
| `kp` | `[frames, ndof]` per-frame PD position gain (optional; the motion lowers it for compliant phases) |
| `kv` | `[frames, ndof]` per-frame PD velocity gain (optional) |

Dense joint trajectories sampled at 200 Hz. `qd` is the **analytic spline velocity** from the bake
(the trajectory's own derivative, not a finite difference). The examples do not use it (velocity
reference 0); feed it as `qd_desired` to replay the motion Spline-style. `kp`/`kv` appear only when a motion drives the gains on the fly; without them the
examples use the model's nominal gains.

- `demo1.npz` — ~43 s ALLEX upper-body motion with per-frame `kp`/`kv` (the motion lowers the gains
  for compliant phases). Used by the **MuJoCo** example.
- `hello.npz` — ~8 s right-hand wave at the model's **nominal gains**. Used by the **Isaac / PhysX**
  example: PhysX's implicit articulation drive tracks stiff nominal-gain motions well, but lags the
  low-gain compliant phases of `demo1` (which the MuJoCo example handles fine).
