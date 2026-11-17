# 2. Genesis

**What it is:** [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) is a newer (2024+),
pure-Python, GPU-oriented simulation platform. Its physics kernels are written in Python and
compiled just-in-time by **Quadrants** (a fork of the Taichi compiler) for CUDA, CPU, Metal or AMD.
Its selling points:

* **batched simulation** of thousands of environments (`scene.build(n_envs=N)`) aimed at robot learning;
* **many physics solvers in one scene**: rigid bodies, soft bodies (MPM, FEM), cloth (PBD), fluids
  (SPH), with coupling between them;
* **built-in robotics utilities**: IK, motion planning (OMPL), cameras, and a ray-traced renderer;
* reads **MJCF and URDF**, so the same Franka file as MuJoCo works unchanged.

Installed here: **genesis-world 1.4.5** (with quadrants 1.3.3) in the `robosim` conda env.

---

## Important: CPU backend on this server

```
gs.init(backend=gs.gpu)  →  RuntimeError: Arch=[Arch.cuda] is not supported
```

Genesis' compiler (Quadrants ≥ 0.4.5, used by every Genesis release since 0.4.4 of 29 March 2026)
needs the CUDA driver function `cuGraphConditionalHandleCreate`, which exists only in drivers for
**CUDA ≥ 12.3 (driver ≥ 545)**. This server has **driver 535 = CUDA 12.2**, so Quadrants refuses CUDA.
PyTorch is unaffected because it doesn't need that function.

What I tested on this server (a tiny Quadrants CUDA kernel per version):

| Genesis | Quadrants | CUDA on driver 535 |
|---|---|---|
| 1.4.5 (Oct 2026, installed) | 1.3.3 | ✗ |
| 0.4.4 – 1.4.4 | 0.4.5 – 1.3.0 | ✗ |
| **≤ 0.4.3** (Mar 2026) | ≤ 0.4.4 | ✓ |

**Decision:** keep the current Genesis 1.4.5 and run on the **CPU backend** (the default in the
scripts). The API is identical and the docs match. On CPU, the parallel environments are spread over the
48 cores (16 envs run in the same time as 4). Once the NVIDIA driver is upgraded (≥ 545; ≥ 580 also
unlocks Isaac Sim 5.x), just add `--backend gpu`. No code changes are needed.

---

## Run it

```bash
cd /gpu-data3/kspathis/Robot_Theory
source setup/env.sh
python 2_genesis/01_hello_genesis.py                       # ~20 s (scene build ≈ 6 s, first run ever ≈ 60 s)
python 2_genesis/02_panda_pick_place.py --n-envs 4         # ~20 s
python 2_genesis/02_panda_pick_place.py --n-envs 16        # same time: envs run in parallel on the CPU cores
```

| file | what you see |
|---|---|
| `outputs/genesis/01_hello.mp4` | Franka sags limp for 0.4 s, then PD control pulls it home; box falls |
| `outputs/genesis/02_pick_place.mp4` | N Pandas side by side, each with its own random cube and goal |

Measured on this server (CPU backend, video recording on, simulated time 11.6 s):

| n_envs | wall-clock | success |
|---|---|---|
| 1 | 2.0 s | 1/1 |
| 4 | 3.5 s | 4/4 |
| 16 | 3.2 s | 16/16 |
| 64 | 7.6 s | 64/64 |

**First run is slow.** Genesis compiles its kernels the first time (≈ 60 s here) and caches them in
`.sim_tools/cache/` (set by `setup/env.sh`; the home disk is full). Later runs build in ≈ 5 s.

**Warnings you can ignore:** "Approximating tendon by joint actuator" (Genesis has no tendons, so it
gives each finger its own actuator), "Neutral robot position (qpos0) exceeds joint limits" (the
all-zeros pose violates joint4's range; we set a valid pose right after building),
"Filtered out geometry pairs causing self-collision", and "fps=30 is not reachable with dt=0.01".

---

## Demo 1 walkthrough: `01_hello_genesis.py`

1. **`gs.init(backend=...)`** is called once per process and chooses the device.
2. **`gs.Scene(sim_options=..., show_viewer=False)`**. Options are grouped: `SimOptions` (dt,
   gravity, substeps), `RigidOptions`, `VisOptions`, `ViewerOptions`, …
3. **`scene.add_entity(morph, material, surface)`**:
   * morph = shape or model: `gs.morphs.Plane()`, `Box(size, pos)`, `MJCF(file=...)`, `URDF(...)`, `Mesh(...)`;
   * material = physics: `gs.materials.Rigid(rho, friction)`; other materials select other solvers;
   * surface = appearance: `gs.surfaces.Default(color=...)`.
   `"xml/franka_emika_panda/panda.xml"` is resolved inside Genesis' bundled assets folder.
4. **`scene.add_camera(res, pos, lookat, fov)`**. Cameras are scene objects, added before `build`.
5. **`scene.build()`** compiles everything. From here on, only state changes.
6. **PD gains**: `set_dofs_kp`, `set_dofs_kv`, `set_dofs_force_range`, then
   `control_dofs_position(q_target)`. Without any `control_*` call the joints get no torque
   (rag doll). Also available: `control_dofs_velocity`, `control_dofs_force`.
   Note that Genesis 1.4 imports MuJoCo's actuator model from the MJCF (gain/bias). `set_dofs_kp`
   overwrites it with a plain PD law, which is what we want here.
7. **`set_qpos(q)`** *teleports* the robot (sets the state, no physics). `control_dofs_position` only
   sets a *target*, and physics has to get there.
8. **Recording**: `cam.start_recording(save_to_filename, fps)` → frames are captured automatically
   on each `scene.step()` → `cam.stop_recording()`.
9. **Getters return torch tensors** (`box.get_pos()`, `franka.get_qpos()`), on the GPU when the
   backend is the GPU.

## Demo 2 walkthrough: `02_panda_pick_place.py`

Compare it side by side with the MuJoCo version: the task, waypoints and timing are identical.

1. **`scene.build(n_envs=N, env_spacing=(1.2, 1.2))`**. N worlds are built. `env_spacing` only
   affects *rendering*, which lays the worlds out in a grid. Physically they're independent copies
   that can't touch each other.
2. **Batched state**. `cube.set_pos(array[N, 3])` gives every world its own cube position, and
   `goal_marker` is a fixed, non-colliding box (`fixed=True, collision=False`).
3. **Batched IK**:
   ```python
   q = franka.inverse_kinematics(link=hand, pos=target[N,3], quat=down[N,4], local_point=[0,0,0.1034])
   ```
   One call solves all N IK problems (damped least squares, like our hand-written MuJoCo version)
   and returns `[N, 9]` joint angles. `local_point` makes it control the TCP between the
   fingertips instead of the hand origin.
4. **Batched control**: `control_dofs_position(q[:, :7], dofs_idx_local=[0..6])` for the arm,
   and `[7, 8]` for the two fingers (0.04 m open, 0.0 m closed).
5. **Camera over the grid**: by default (`VisOptions(split_envs=False)`) one camera renders all
   environments side by side. Its pose is given in environment 0's frame, which is why the script
   shifts it by `-scene.envs_offset[0]` to centre the view.
6. **Per-environment evaluation**: a table of lift height and placement error for every env.

**Things to try**
* `--n-envs 64` with `RANDOM_XY = 0.15`: find which start positions make the grasp fail, and why.
* Replace `franka.inverse_kinematics` with `franka.plan_path(qpos_goal)` (built-in RRT-Connect
  motion planner, avoids collisions) for the carry segment, as in Genesis' `examples/tutorials/IK_motion_planning_grasp.py`.
* Add a soft object: `gs.materials.MPM.Elastic()` with `gs.morphs.Sphere(...)` (much slower on CPU).
* Read the official examples: `.sim_tools/genesis_src/examples/` (a clone of Genesis v1.4.5),
  e.g. `tutorials/`, `locomotion/go2_train.py` (Unitree Go2 quadruped walking via RL), `manipulation/grasp_train.py`.

---

## Genesis API cheat-sheet

```python
gs.init(backend=gs.cpu)                                   # or gs.gpu
scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.01), show_viewer=False)
ent   = scene.add_entity(gs.morphs.MJCF(file=...), material=gs.materials.Rigid(), surface=...)
cam   = scene.add_camera(res=(W, H), pos=..., lookat=..., fov=...)
scene.build(n_envs=N)                                     # compile (+ batch)
ent.set_qpos(q), ent.get_qpos(), ent.get_dofs_velocity()
ent.set_dofs_kp(kp), ent.set_dofs_kv(kv), ent.control_dofs_position(q, dofs_idx_local)
link = ent.get_link("hand"); link.get_pos(), link.get_quat()
q = ent.inverse_kinematics(link=link, pos=..., quat=..., local_point=...)
scene.step()
rgb, depth, seg, normal = cam.render(rgb=True, depth=True, segmentation=True, normal=True)
cam.start_recording(save_to_filename="x.mp4", fps=30) ... cam.stop_recording()
```
