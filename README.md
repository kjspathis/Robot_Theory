# Robot_Theory: learning robot simulators by example

The same robot task (a **Franka Panda picks up a cube and places it on a target**) implemented in
three simulators, plus a "hello world" for each and documentation of how everything works.

| | simulator | status on this server | demos |
|---|---|---|---|
| 1 | **MuJoCo 4.0** | ✅ runs (CPU, EGL rendering); also a learned policy (behavior cloning + DAgger) and TIAGo sorting fruit with its camera | [`1_mujoco/`](1_mujoco/) |
| 2 | **Genesis 1.4** | ✅ runs on the CPU backend (its CUDA backend needs NVIDIA driver ≥ 545, we have 535) | [`2_genesis/`](2_genesis/) |
| 3 | **Isaac Sim 4.5 + Isaac Lab 2.1** | ⏸ code ready, **not run**: needs a container runtime (Ubuntu 20.04 host is too old) | [`3_isaaclab/`](3_isaaclab/) |

## Quick start

```bash
cd /gpu-data3/kspathis/Robot_Theory
source setup/env.sh                               # ALWAYS first: conda env + headless rendering + caches

python 1_mujoco/01_hello_mujoco.py                # MJCF basics, model vs data, PD control, free-fall check
python 1_mujoco/02_panda_pick_place.py            # pick & place with hand-written Jacobian IK

python 1_mujoco/03a_collect_demos.py               # demo 3: a scripted teacher records 200 demonstrations
python 1_mujoco/03b_train_policy.py                #   train a neural network policy on them (behavior cloning)
python 1_mujoco/03c_run_policy.py                  #   let policy.pt drive the robot (fails: covariate shift)
python 1_mujoco/03d_dagger.py                      #   DAgger fixes it (~3 min)
python 1_mujoco/03c_run_policy.py --policy policy_dagger.pt --move-cube 1.5

python 1_mujoco/04_tiago_fruit_sorting.py          # demo 4: TIAGo sees the table (like docs/img/tiago_table_reference.png)
                                                   #   and sorts the fruit into two boxes by colour

python 2_genesis/01_hello_genesis.py              # scene / entities / build / camera
python 2_genesis/02_panda_pick_place.py --n-envs 4   # same task, 4 parallel worlds, built-in IK

bash 3_isaaclab/run_in_container.sh 01_hello_isaac.py          # needs docker or apptainer
bash 3_isaaclab/run_in_container.sh 02_panda_pick_place.py --num_envs 4
```

Every script writes a video (and the MuJoCo ones also a plot) to `outputs/<simulator>/`
(demo 3: `outputs/mujoco/bc/`, including the dataset and the policy files; demo 4: `outputs/mujoco/tiago/`). Open
the `.mp4` / `.png` files in VS Code to watch them. There is no display on the server, so nothing
opens a window.

## Read in this order

1. [docs/00_concepts.md](docs/00_concepts.md): how any robot simulator works (model/state,
   time-stepping, contacts, PD control, FK/IK/Jacobian, control rates, batching, headless rendering,
   policies and imitation learning)
2. [docs/01_mujoco.md](docs/01_mujoco.md): MuJoCo walkthrough, learning a policy (demo 3), TIAGo with a camera (demo 4), cheat-sheet
3. [docs/02_genesis.md](docs/02_genesis.md): Genesis walkthrough, and why it runs on CPU here
4. [docs/03_isaac_lab.md](docs/03_isaac_lab.md): Isaac Sim/Lab architecture, the container setup, RL next steps
5. [docs/04_comparison.md](docs/04_comparison.md): side-by-side API table, measured speed, which one to use when

## Layout

```
setup/env.sh               source before running anything (env vars explained inside)
setup/install_robosim.sh   rebuilds the `robosim` conda env (python 3.11, torch cu128, mujoco, genesis)
setup/get_assets.sh        downloads the Panda and TIAGo models from MuJoCo Menagerie
1_mujoco/  2_genesis/  3_isaaclab/    the demos (heavily commented: read the code!)
docs/                      explanations (docs/img: the reference photo for demo 4)
outputs/                   videos and plots (git-ignored)
.sim_tools/                downloads, caches, reference sources of Genesis v1.4.5 and Isaac Lab v2.1.0 (git-ignored)
```

## Server-specific notes (why things are set up this way)

* **Headless**: there's no X display, so rendering goes through EGL (`MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`).
* **Root disk is ~100 % full**: `/tmp` and `~/.cache` are redirected to `.sim_tools/` on `/gpu-data3`.
* **GPU 1 by default** (`CUDA_VISIBLE_DEVICES=1`), since GPU 0 usually hosts other jobs.
* **Driver 535 (CUDA 12.2)**: PyTorch cu128 works. Genesis' CUDA backend and Isaac Sim 5.x need newer drivers.
* **Ubuntu 20.04 (glibc 2.31)**: no Isaac Sim wheel installs natively, hence the container.
