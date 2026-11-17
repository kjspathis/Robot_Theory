# 0. How a robot simulator works (concepts shared by MuJoCo, Genesis and Isaac Lab)

Read this first. Every idea below appears in the demos, and every simulator implements the same
ideas under different names. Section numbers match the comments in the scripts.

---

## 0.1 The big picture

A robot simulator repeats one loop, typically 100–1000 times per simulated second:

```
            ┌───────────────────────────────────────────────────────────┐
            │                                                           │
  state  ──►│ controller (your code): decide motor commands from state  │
 (q, q̇)     │                                                           │
            └──────────────────────────┬────────────────────────────────┘
                                       │ ctrl / targets
            ┌──────────────────────────▼────────────────────────────────┐
            │ physics step (the simulator):                             │
            │   1. kinematics  – where is every body?                   │
            │   2. collisions  – which bodies touch?                    │
            │   3. dynamics    – forces → accelerations (M q̈ = τ + ...) │
            │   4. integrate   – q̇ += q̈·dt ,  q += q̇·dt                 │
            └──────────────────────────┬────────────────────────────────┘
                                       │ new state
                                       ▼
                         (optionally) render a camera image
```

| Term | Meaning | MuJoCo | Genesis | Isaac Lab |
|---|---|---|---|---|
| **q** (generalized positions) | joint angles + free-body poses | `data.qpos` | `entity.get_qpos()` | `robot.data.joint_pos` |
| **q̇** (generalized velocities) | joint speeds | `data.qvel` | `entity.get_dofs_velocity()` | `robot.data.joint_vel` |
| **DoF** (degree of freedom) | one independent motion | `model.nv` | `entity.n_dofs` | `robot.num_joints` |
| **control** | what you command | `data.ctrl` | `control_dofs_position(...)` | `set_joint_position_target(...)` |
| **step** | advance by `dt` | `mj_step(model, data)` | `scene.step()` | `sim.step()` |

Note that `qpos` and `qvel` can have **different sizes**. A free body has 6 DoF, so 6 velocities, but
its pose takes 7 numbers: xyz plus a 4-number quaternion. That's why the first MuJoCo demo prints `nq=8, nv=7`.

## 0.2 Model vs. state: describe once, then simulate

All three simulators separate:

* **the model**: the constant part (link lengths, masses, inertias, joint limits, collision shapes, timestep);
* **the state**: what changes every step (q, q̇, contacts, sensor readings).

| | MuJoCo | Genesis | Isaac Lab |
|---|---|---|---|
| model format | MJCF (XML), also URDF | MJCF, URDF, meshes, primitives | USD (also imports URDF/MJCF) |
| "freeze the model" | `MjModel.from_xml_*` / `spec.compile()` | `scene.build()` | `sim.reset()` |
| state container | `MjData` | inside the scene's solvers | `asset.data` (torch tensors) |

After this "compile/build" step you can't add objects anymore, only change state. This lets the
engine lay out memory once, and on the GPU it can then run thousands of copies of the world.

**Robot description files.** A robot is a **kinematic tree**: *links* (rigid bodies) connected by
*joints* (hinge, slide, ball, free). Each link carries *visual* geometry (for rendering) and
*collision* geometry (simpler shapes for contact). The demos all use the **Franka Emika Panda**, a
7-joint arm with a 2-finger gripper and the most common research arm in simulation. The model comes
from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): MuJoCo reads it,
Genesis reads the very same file, and Isaac Lab uses NVIDIA's USD conversion of it.

## 0.3 Time-stepping

Physics is integrated in small steps `dt`. A smaller `dt` is more accurate and more stable, but slower.

* MuJoCo demos: `dt = 2 ms` (500 Hz), the usual choice for manipulation in MuJoCo.
* Genesis / Isaac Lab demos: `dt = 10 ms` (100 Hz). Both use solvers that stay stable at larger steps.

**Integrators.** The robot model uses MuJoCo's `implicitfast` integrator, which treats joint damping
implicitly so stiff PD gains don't make the simulation explode. "The simulation exploded" (NaNs,
objects flying away) almost always means `dt` is too large for the stiffness in the scene.

**Check:** the hello demos drop a box from 1 m and compare the simulated landing time with
`t = √(2h/g)`. MuJoCo gives 0.430 s against an analytic 0.428 s, and Genesis gives 0.43 s. Always
check a new simulator setup against physics you can work out by hand.

## 0.4 Contacts and friction

Contact is the hardest and most "fake" part of every simulator.

* Rigid bodies in reality don't overlap. Simulators allow a tiny **penetration** and push back
  with a stiff spring-damper (MuJoCo calls this *soft contact*, with `solref`/`solimp` parameters).
  You can see it in `outputs/mujoco/01_hello.png`: the box dips to z ≈ 0.08 m on impact before
  settling at 0.100 m.
* **Friction** follows Coulomb's model: the tangential force is at most μ · normal force.
  Grasping works only because of this: the fingers squeeze (normal force) and friction holds the
  cube against gravity. That's why the demos set the cube's friction to μ = 1.5.
* Hard impacts plus soft limits produce artifacts. In Genesis, letting the arm fall onto the floor
  for 1 s wedges the fingers past their joint limit, and they stay stuck. Try `T_PD_ON = 1.0` in
  `2_genesis/01_hello_genesis.py` to see it.

## 0.5 Actuators and PD control

Real robot joints are driven by motors. Simulators offer three abstractions:

| Mode | You command | Physics applies |
|---|---|---|
| torque (force) control | τ | τ |
| velocity control | q̇\* | τ = k_d (q̇\* − q̇) |
| **position control (PD)** | q\* | **τ = k_p (q\* − q) − k_d q̇** |

All the demos use **position control**: you send desired joint angles and a PD law (proportional-derivative)
turns them into torques. Real industrial arms are commanded the same way. Some things to notice:

* **k_p (stiffness)** is how hard the joint is pulled towards the target, and **k_d (damping)**
  stops oscillation. The Panda uses k_p = 4500 and k_d = 450 on the big joints.
* **Steady-state error from gravity.** A PD controller only produces torque when there is error. To hold a
  weight against gravity it must therefore sit slightly off target: error = gravity torque / k_p.
  The first MuJoCo demo shows this: the pendulum settles at 77.6° instead of 90°, because
  8.8 N·m / 40 ≈ 0.22 rad ≈ 12.6°. The fix is **gravity compensation**: add the gravity torque
  (`data.qfrc_bias` in MuJoCo) as a feed-forward term. Isaac Lab's `FRANKA_PANDA_HIGH_PD_CFG`
  takes the shortcut of switching gravity off for the robot links.
* **Tracking lag.** A PD servo follows a moving target with some delay. In the MuJoCo
  pick-and-place the gripper lags its target by about 14 mm on average and 35 mm at worst, even
  though the IK solution itself is accurate to under 2 mm (`outputs/mujoco/02_pick_place.png`).
* Without any command the robot is a rag doll. That's the first 0.4 s of the Genesis hello video.

## 0.6 Kinematics: forward, inverse, and the Jacobian

This is the core theory of manipulation and the heart of every pick-and-place demo.

**Forward kinematics (FK):** joint angles → end-effector pose. You chain one rigid transform per
joint: `T_ee = T_1(q_1) · T_2(q_2) · … · T_7(q_7) · T_tcp`. It's easy and has a unique answer.

**Inverse kinematics (IK):** desired pose → joint angles. It's hard: the equations are nonlinear,
and there may be no solution, one, or infinitely many. The Panda has 7 joints for a 6-number pose
(3 position + 3 orientation), so it is **redundant** and has infinitely many solutions.

**The Jacobian J(q)** is the 6×7 matrix relating joint velocities to the end-effector's linear and
angular velocity: `v = J(q) q̇`. Inverting that relationship gives an iterative IK:

```
repeat:
    e  = [p_target − p(q) ;  rotation_error(R_target, R(q))]     # 6-vector pose error
    Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e                                     # damped least squares (DLS)
    q  = q + Δq
until |e| small
```

* Plain `J⁻¹` doesn't exist because J isn't square. The pseudo-inverse `Jᵀ(JJᵀ)⁻¹` blows up near
  **singularities** (configurations where the arm loses a direction of motion, e.g. fully
  stretched). The damping term `λ²I` keeps Δq bounded there. That's the "damped" in DLS.
* **Null-space control.** For a redundant arm, `(I − J⁺J) z` moves the joints *without moving the
  gripper*. The MuJoCo demo uses it to keep the arm close to its home posture, so the extra DoF
  doesn't drift.
* `1_mujoco/02_panda_pick_place.py` implements all of this in about 30 lines (`class PandaIK`).
  Genesis (`entity.inverse_kinematics`) and Isaac Lab (`DifferentialIKController`, `ik_method="dls"`)
  ship the same algorithm.
* **TCP (tool centre point).** We control the point *between the fingertips*, 10.34 cm below the
  hand flange. MuJoCo: a `site` added to the hand. Genesis: `local_point=`. Isaac Lab: target the
  hand 10.34 cm above the TCP, which is valid because the gripper always points straight down.
* **Quaternions** `(w, x, y, z)` represent orientation. "Gripper pointing down" is `(0, 1, 0, 0)`,
  a 180° rotation about x. All three simulators use the w-first convention.

## 0.7 Control rate vs. physics rate ("decimation")

Physics needs small steps, but a controller doesn't need to run every step. The demos run the IK
controller at **50 Hz** and hold the command for several physics steps: 10 × 2 ms in MuJoCo,
2 × 10 ms in Genesis and Isaac Lab. Isaac Lab calls this ratio `decimation`. RL policies are
typically queried at 30–60 Hz in the same way.

## 0.8 Trajectories and waypoints

The pick-and-place "program" is a list of 8 waypoints (above the cube → down → close → up → carry →
down → open → up). Between waypoints the TCP moves along a straight line with a **minimum-jerk**
time profile, `s(τ) = 10τ³ − 15τ⁴ + 6τ⁵`, which starts and stops with zero velocity and
acceleration. That avoids jerks that would make the cube slip. This is a scripted policy. In RL,
a neural network would replace the waypoint list.

## 0.9 Parallel (batched) simulation

The idea that separates "classic" from "modern" robot simulators:

* MuJoCo (classic API) simulates **one world per `MjData`**. It is very fast per world on one CPU core.
* Genesis and Isaac Lab simulate **N copies of the world in one call**. Every tensor gets a leading batch
  dimension `[N, ...]`, and every command takes one. On a GPU N can be thousands, which is how
  modern RL trains locomotion policies in minutes.
* In `2_genesis/02_panda_pick_place.py` the only change from one world to N is
  `scene.build(n_envs=N)`. Each environment gets its own random cube and goal (a small taste of
  **domain randomization**), and a single IK call solves all N problems.
* MuJoCo's batched answers are **MJX** (JAX) and **MuJoCo Warp**; this repo doesn't cover them.

## 0.10 Rendering on a headless server

This server has no monitor, so the usual interactive windows can't open. All demos render
**off-screen** into image arrays and write MP4 files to `outputs/`:

* MuJoCo and Genesis use **OpenGL through EGL**, which talks straight to the NVIDIA driver with no
  X server. That's why `setup/env.sh` sets `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl`.
* Isaac Sim renders with **RTX** (ray tracing, Vulkan) and needs `--headless --enable_cameras`.

Rendering is separate from physics: you can simulate without rendering (much faster, as RL
training does) and render only to look at the result.

## 0.11 Sim-to-real (why any of this matters)

Simulators are used to train and test robot software before it touches hardware. The gap between
simulated and real physics (contact, friction, motor dynamics, sensor noise, latency) is the
**sim-to-real gap**. The standard tools against it are domain randomization (randomize masses,
frictions, positions, lighting), accurate actuator models, and system identification.

## 0.12 From controller to learned policy

A **policy** is the same thing as a controller: a function called at every control step that maps
what the robot knows now (the **observation** o) to what it should do (the **action** a):

  a_t = π(o_t)

Control theory says "controller" or "control law", machine learning says "policy". What you
physically hold depends on the kind:

| policy | maths | what is in your hands |
|---|---|---|
| PD servo | τ = k_p (q* − q) − k_d q̇ | two numbers per joint |
| linear (e.g. LQR) | a = −K o | one matrix K |
| scripted (demo 2, the demo 3 teacher) | waypoints / `if`s + IK | code |
| neural network (demo 3 student) | a = W₃ σ(W₂ σ(W₁ o + b₁) + b₂) + b₃ | a file of weight matrices (`policy.pt`) |

**Ways to get a neural policy:**
* **Imitation learning / behavior cloning:** record (o, a) pairs from a teacher (a person
  tele-operating the robot, or a script) and fit the network by regression, min ‖π_θ(o) − a‖².
  Simple, but it suffers from **covariate shift**: the student's small errors take it to states the
  teacher never showed, where it has no data. **DAgger** fixes this by letting the student drive
  and asking the teacher to label the states the student actually visits. Demo 3 shows both,
  0/100 → 99/100.
* **Reinforcement learning:** no teacher, only a score (reward) per step. The algorithm (e.g. PPO)
  adjusts the weights to maximise the expected total reward. It needs millions of trials, hence
  batched GPU simulators (§0.9).

**Deployment** is the same loop as in simulation: read the sensors, build o, run the network
(well under a millisecond), send a to the robot's controller. Only `mj_step` is replaced by the
real world, which is where the sim-to-real gap (§0.11) appears.
