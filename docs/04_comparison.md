# 4. MuJoCo vs. Genesis vs. Isaac Lab, side by side

All three `02_panda_pick_place.py` scripts solve the **same task** with the **same robot model**
(Franka Panda from MuJoCo Menagerie), the same cube (4 cm, 50 g, μ = 1.5), the same 8 waypoints,
the same 50 Hz control rate and the same success test. Only the simulator API differs.

## The same steps in three APIs

| step | MuJoCo 4.0 | Genesis 1.4 | Isaac Lab 2.1 |
|---|---|---|---|
| start | `import mujoco` | `gs.init(backend=gs.cpu)` | `AppLauncher(args).app` (launches Kit) |
| load robot | `MjSpec.from_file("scene.xml")` | `scene.add_entity(gs.morphs.MJCF(file=...))` | `FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path=...)` |
| add cube | `spec.worldbody.add_body()` + `add_freejoint()` + `add_geom()` | `scene.add_entity(gs.morphs.Box(...), material=gs.materials.Rigid(...))` | `RigidObjectCfg(spawn=sim_utils.CuboidCfg(...))` |
| compile | `spec.compile()` → `MjModel`, `MjData` | `scene.build(n_envs=N)` | `InteractiveScene(cfg)`; `sim.reset()` |
| PD gains | in the MJCF `<actuator>` | `set_dofs_kp/kv` | `ImplicitActuatorCfg(stiffness, damping)` |
| IK | **our own** DLS loop with `mj_jacSite` | `entity.inverse_kinematics(link, pos, quat, local_point)` | `DifferentialIKController(ik_method="dls")` + PhysX Jacobian |
| command | `data.ctrl[:7] = q` | `control_dofs_position(q, dofs)` | `set_joint_position_target(q, joint_ids)` |
| step | `mujoco.mj_step(model, data)` | `scene.step()` | `scene.write_data_to_sim(); sim.step(); scene.update(dt)` |
| read state | `data.xpos[body]` (numpy) | `cube.get_pos()` (torch) | `cube.data.root_pos_w` (torch, GPU) |
| render | `mujoco.Renderer` (OpenGL/EGL) | `scene.add_camera` (OpenGL/EGL or ray-tracer) | `Camera` sensor (RTX) |
| parallel worlds | one `MjData` per world (MJX/Warp for batches) | `n_envs=N`, all tensors `[N, ...]` | `num_envs=N`, cloned USD prims |

## Measured on this server

| | MuJoCo | Genesis (CPU backend) | Isaac Lab |
|---|---|---|---|
| install size | `pip install mujoco` (~60 MB) | `pip install genesis-world` (~1–1.5 GB) + PyTorch (whole env 9.6 GB with CUDA libs) | container ~15–20 GB |
| startup | instant | scene build ≈ 5 s (first ever ≈ 60 s: JIT compile) | ~1 min (first run 10+ min) |
| pick-and-place, 1 env, 11.6 s simulated | **1.0 s** (1.5 s with video) | 2.0 s with video | not run yet |
| 16 envs | (loop over 16 `MjData`) | 3.2 s, 16/16 success | — |
| 64 envs | — | 7.6 s, 64/64 success | — |
| result | success, 0.4 cm placement error | 64/64 success, 0.4–0.5 cm error | — |
| runs on this server | ✓ | ✓ CPU only (GPU needs driver ≥ 545) | ✗ needs a container runtime |

## Strengths and weaknesses

**MuJoCo**
* ✓ Most accurate and best-documented contact model; the reference for research.
* ✓ Tiny, stable, fast on CPU, easy to install anywhere (laptop, cluster, Colab).
* ✓ MJCF is readable, `MjSpec` allows programmatic editing, and Menagerie offers high-quality models.
* ✗ The classic API is single-world. Batched GPU simulation needs MJX (JAX) or MuJoCo Warp, which are separate APIs.
* ✗ Basic OpenGL rendering, not photo-realistic.

**Genesis**
* ✓ Pythonic, batteries included (IK, planning, cameras, recording), batched by design.
* ✓ Multi-physics: rigid + soft + cloth + fluids in one scene.
* ✓ Reads MJCF/URDF directly, so MuJoCo models carry over.
* ✗ Young and fast-moving: the API and its requirements change quickly (here, a driver bump broke CUDA support).
* ✗ JIT compile time at start-up, and contact quality is still maturing compared with MuJoCo.

**Isaac Sim / Isaac Lab**
* ✓ Industry standard for large-scale GPU RL and sim-to-real (locomotion, dexterous manipulation).
* ✓ Photo-realistic RTX sensors (cameras, LiDAR) for vision-based policies and synthetic data.
* ✓ Huge ecosystem: robot assets, ROS 2, teleoperation, imitation learning, many ready-made tasks.
* ✗ Heavy: GBs of install, minutes to start, strict OS/driver/GPU requirements (RTX GPU, Ubuntu 22.04+).
* ✗ More indirection (USD, Kit app, config classes), so there's more to learn before the first robot moves.

## Which one should I use?

| you want to… | use |
|---|---|
| learn robot kinematics/dynamics, prototype controllers, write papers on control | **MuJoCo** |
| run quick experiments with many parallel envs in pure Python, or soft-body/fluid interaction | **Genesis** |
| train RL policies at scale (thousands of envs), vision-based policies, sim-to-real for real hardware, ROS integration | **Isaac Lab** |
| GPU RL but stay in the MuJoCo ecosystem | MuJoCo **MJX / Warp / Playground** |

A common workflow is to prototype the controller or reward in MuJoCo, then scale training in Isaac
Lab (or Genesis), then validate the policy back in MuJoCo, because a policy that survives a
*different* simulator is more likely to survive reality.
