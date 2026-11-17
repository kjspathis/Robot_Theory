# 3. NVIDIA Isaac Sim + Isaac Lab

> **Status on this server: code written, NOT yet executed.** Isaac Sim can't be installed natively
> here, and no container runtime is usable yet. See [Getting a container runtime](#getting-a-container-runtime).
> The two scripts follow the Isaac Lab v2.1.0 source and its official tutorials, and their syntax is
> checked. Expect to fix a detail or two on the first real run.

## What it is

* **Isaac Sim** is NVIDIA's robot simulator. It is an application built on **Omniverse Kit**, the
  same platform as NVIDIA's 3D tools, and combines:
  * **USD** (Universal Scene Description, from Pixar) as the scene format: everything is a *prim*
    at a path such as `/World/envs/env_0/Robot/panda_hand`;
  * **PhysX 5** for GPU physics (rigid bodies, articulations, deformables);
  * **RTX** for ray-traced rendering, so cameras look photo-realistic, which matters for vision-based robots;
  * a full GUI editor, ROS 2 bridges, sensor models (cameras, LiDAR, IMU, contact).
* **Isaac Lab** (formerly *Orbit*) is an open-source Python framework **on top of** Isaac Sim for
  **robot learning**. It provides config-driven scenes, batched assets, controllers (IK, OSC),
  sensors, and Gym-style environments with RL/IL training scripts (RSL-RL, skrl, rl_games, SB3,
  robomimic). If you want to *train policies* with Isaac Sim, you use Isaac Lab.

In MuJoCo and Genesis you `import` a library. With Isaac you **launch an application** (Kit) and
your Python script runs inside it. That's why every Isaac Lab script starts with `AppLauncher`, and
why the first launch takes minutes (it loads extensions and compiles shaders).

## Why it doesn't run directly on this server

| requirement | Isaac Sim 4.5 / Isaac Lab 2.1 | Isaac Sim 5.x / Isaac Lab 2.2+ | this server |
|---|---|---|---|
| OS / glibc | Ubuntu 22.04 (glibc ≥ 2.34) | glibc ≥ 2.35 | **Ubuntu 20.04, glibc 2.31** ✗ |
| NVIDIA driver | 535.129+ | 580+ | 535.183 (✓ for 4.5 only) |
| GPU | RTX (RT cores) | RTX | 2× RTX 3090 ✓ |

Every Isaac Sim pip wheel (4.0 → 6.2) is tagged `manylinux_2_34` or `manylinux_2_35`, so pip refuses
to install them on glibc 2.31. **Solution: run NVIDIA's official container**
`nvcr.io/nvidia/isaac-lab:2.1.0`, which has Ubuntu 22.04 inside and uses only the host's GPU driver.
Version 2.1.0 is chosen because its Isaac Sim 4.5 is the newest one tested with driver 535.

## Getting a container runtime

`3_isaaclab/run_in_container.sh` uses whichever of these works:

**Option A: Docker (simplest, needs an admin once).** Docker 23 and the NVIDIA container toolkit
are installed, and you're in the `docker` group, but the socket is `root:root 660`:
```
$ ls -l /var/run/docker.sock
srw-rw---- 1 root root 0 ... /var/run/docker.sock      ← group should be 'docker'
```
Ask the server admin to run `sudo chgrp docker /var/run/docker.sock` (or to restart the docker
service so it recreates the socket with the docker group). After that, the script works as is.

**Option B: Apptainer (rootless, no admin).** Apptainer (formerly Singularity) runs Docker images
without root. This kernel allows unprivileged user namespaces, so a per-user install works:
```bash
# needs `rpm2cpio` + `cpio` (cpio is installed, rpm2cpio is not -- a ~20-line Python stand-in works)
curl -sSLO https://raw.githubusercontent.com/apptainer/apptainer/main/tools/install-unprivileged.sh
bash install-unprivileged.sh -d ubuntu20 /gpu-data3/kspathis/Robot_Theory/.sim_tools/apptainer
export PATH=/gpu-data3/kspathis/Robot_Theory/.sim_tools/apptainer/bin:$PATH
```
The first `run_in_container.sh` call then converts the image to `.sim_tools/isaac-lab_2.1.0.sif`
(~20 GB, 20–40 min, once). Note that this sidesteps the admin's choice to keep Docker closed, so
it's worth a quick word with the admin first.

**Option C: another machine.** On Ubuntu 22.04/24.04 with driver ≥ 580 you can skip containers:
`pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com`, then
install Isaac Lab from source (`./isaaclab.sh --install`).

## Run it (once a runtime is available)

```bash
cd /gpu-data3/kspathis/Robot_Theory
bash 3_isaaclab/run_in_container.sh 01_hello_isaac.py
bash 3_isaaclab/run_in_container.sh 02_panda_pick_place.py --num_envs 4
bash 3_isaaclab/run_in_container.sh shell          # explore the container (Isaac Lab is in /workspace/isaaclab)
GPU=0 bash 3_isaaclab/run_in_container.sh ...      # choose the GPU (default 1)
```

* **First run: 10–20 min.** It pulls the image (~15–20 GB), downloads the Franka USD from NVIDIA's
  asset server (needs internet), and compiles RTX shaders. All of this is cached in
  `.sim_tools/isaac_cache/`, and later runs start in ~1 min.
* Outputs go to `outputs/isaaclab/01_hello.mp4` and `outputs/isaaclab/02_pick_place.mp4`.
* The repo is mounted at `/workspace/Robot_Theory` inside the container. Scripts run with Isaac
  Sim's bundled Python via `isaaclab.sh -p`.

---

## Demo 1 walkthrough: `01_hello_isaac.py`

```python
from isaaclab.app import AppLauncher                  # 1. the ONLY isaaclab import allowed before launch
AppLauncher.add_app_launcher_args(parser)              #    adds --headless, --device, --enable_cameras ...
simulation_app = AppLauncher(args).app                 #    starts Omniverse Kit
import isaaclab.sim as sim_utils                       # 2. now everything else can be imported
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device=args.device))
```

1. **Spawning = writing USD prims.** Every spawner is a config with a `func`:
   `cfg = sim_utils.GroundPlaneCfg(); cfg.func("/World/defaultGroundPlane", cfg)`.
2. **Assets wrap prims with physics handles**:
   * `RigidObject(RigidObjectCfg(prim_path, spawn=CuboidCfg(...), init_state=...))` is a free body.
     Physics comes from the property configs: `rigid_props` (dynamic), `mass_props`,
     `collision_props`, `physics_material` (friction);
   * `Articulation(FRANKA_PANDA_CFG.replace(prim_path=...))` is a robot. The config bundles the USD
     file, initial joint angles and **actuators** (`ImplicitActuatorCfg` = PD drive inside PhysX, with
     `stiffness` = k_p and `damping` = k_d).
3. **`sim.reset()`** starts PhysX and creates the GPU buffers. It's the equivalent of `scene.build()`.
4. **The loop:**
   `franka.set_joint_position_target(...)` → `franka.write_data_to_sim()` → `sim.step()` →
   `franka.update(dt)` → read `franka.data.joint_pos`, `box.data.root_pos_w`, … (torch tensors on GPU).
5. **Camera** = `Camera(CameraCfg(..., data_types=["rgb"]))`. It's a *sensor*: after
   `camera.update(dt)`, `camera.data.output["rgb"]` holds `[N, H, W, 3]` images rendered by RTX.
   Requires `--enable_cameras`, which the script sets for you.

`FRANKA_PANDA_CFG` uses fairly soft gains (k_p = 80) *with* gravity, so the arm will sag a little
below its default pose: the same steady-state error as the MuJoCo pendulum ([concepts §0.5](00_concepts.md#05-actuators-and-pd-control)).

## Demo 2 walkthrough: `02_panda_pick_place.py`

1. **The scene is a config class:**
   ```python
   @configclass
   class PickPlaceSceneCfg(InteractiveSceneCfg):
       ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=GroundPlaneCfg())
       robot  = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot", ...)
       cube   = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Cube", ...)
   scene = InteractiveScene(PickPlaceSceneCfg(num_envs=N, env_spacing=1.2))
   ```
   `{ENV_REGEX_NS}` expands to `/World/envs/env_.*`: the robot and cube are **cloned** into every
   environment. Unlike Genesis, the environments really are placed at different world positions
   (`scene.env_origins`), so world coordinates must be offset per env.
2. **`FRANKA_PANDA_HIGH_PD_CFG`** = k_p 400 and gravity *disabled* on the robot links, which gives
   accurate task-space tracking without gravity compensation.
3. **`DifferentialIKController(ik_method="dls")`** takes the 6×7 Jacobian that PhysX computes for
   every env (`robot.root_physx_view.get_jacobians()`) and does **one** DLS step per control tick.
   Poses must be in the robot base frame (`subtract_frame_transforms`). It controls the
   `panda_hand` body, so the script targets the hand 10.34 cm above the desired TCP.
4. **Markers** (`VisualizationMarkers`) are visual-only shapes, used here for the green goal pads.
5. **Same waypoint program, same success criterion** as the other two demos.

## The real point of Isaac Lab: learning

The demos above use Isaac Lab as a simulator. Its main purpose is RL training on hundreds or
thousands of GPU-parallel environments. Inside the container (`run_in_container.sh shell`):

```bash
cd /workspace/isaaclab
./isaaclab.sh -p scripts/environments/list_envs.py                         # all built-in tasks
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Cartpole-v0 --headless
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Lift-Cube-Franka-v0 --headless
#   ^ the RL version of our demo: a policy LEARNS to pick up the cube (4096 envs by default)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Lift-Cube-Franka-v0 --headless --video
./isaaclab.sh -p scripts/environments/state_machine/lift_cube_sm.py --num_envs 32 --headless
#   ^ a scripted pick-and-lift like ours, written as a GPU (Warp) state machine
```

The reference source of exactly this Isaac Lab version is cloned in `.sim_tools/isaaclab_src/`
(tag v2.1.0). The tutorials in `scripts/tutorials/00_sim … 05_controllers` are the best next read.

## Isaac Lab API cheat-sheet

```python
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device="cuda:0"))
scene = InteractiveScene(MySceneCfg(num_envs=N, env_spacing=2.0))
sim.reset()
robot = scene["robot"]                          # Articulation
robot.data.joint_pos / joint_vel / default_joint_pos / root_state_w / body_state_w
robot.find_joints("panda_joint.*"), robot.find_bodies("panda_hand")
robot.set_joint_position_target(q, joint_ids=...)
robot.write_joint_state_to_sim(q, qd)           # teleport
cube.write_root_pose_to_sim(pose_w)             # [N, 7] = xyz + quat(wxyz), world frame
scene.write_data_to_sim(); sim.step(); scene.update(dt)
```
