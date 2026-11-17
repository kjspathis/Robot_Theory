"""
Genesis demo 2 -- Franka Panda pick-and-place in N PARALLEL environments.

Same task as 1_mujoco/02_panda_pick_place.py, but:
  * inverse kinematics is a library call:  franka.inverse_kinematics(link, pos, quat, local_point)
  * the scene is built with n_envs = N: N copies of the world are simulated at once (batched).
    Every getter returns a tensor with a leading batch dimension [N, ...] and every command takes
    one. Each environment gets a different (random) cube start and goal position, so every robot
    solves its own IK problem -- in ONE batched call.

Batched simulation is what makes reinforcement learning practical: thousands of robots learn in
parallel on one GPU. That is the main design idea shared by Genesis and Isaac Lab (MuJoCo's
answer is MJX / MuJoCo Warp).

Run:    source setup/env.sh && python 2_genesis/02_panda_pick_place.py --n-envs 4
Output: outputs/genesis/02_pick_place.mp4   (all environments side by side)
"""
import argparse
import os
import time

import numpy as np
import torch

import genesis as gs

OUT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "genesis"))

# ---- The task (identical in all three simulators) --------------------------------------------
CUBE_SIZE = 0.04
CUBE_START = np.array([0.50, -0.15, CUBE_SIZE / 2])
CUBE_GOAL = np.array([0.45, 0.25, CUBE_SIZE / 2])
TCP_OFFSET = 0.1034                    # hand link origin -> point between the fingertips [m]
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # quaternion (w,x,y,z): gripper pointing straight down
HOVER_Z, GRASP_Z, PLACE_Z = 0.25, 0.025, 0.03
OPEN, CLOSED = 0.04, 0.0               # finger joint targets [m] (each finger)
HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853, OPEN, OPEN])
RANDOM_XY = 0.05                       # +-5 cm random offset per environment


def waypoints(start_xy, goal_xy):
    """The pick-and-place program, for a batch of start/goal positions ([N, 2] each)."""
    def at(xy, z):
        return np.c_[xy, np.full(len(xy), z)]
    return [  # (target TCP positions [N,3], gripper target, duration [s])
        (at(start_xy, HOVER_Z), OPEN, 2.0),
        (at(start_xy, GRASP_Z), OPEN, 1.5),
        (at(start_xy, GRASP_Z), CLOSED, 0.8),
        (at(start_xy, HOVER_Z), CLOSED, 1.5),
        (at(goal_xy, HOVER_Z), CLOSED, 2.0),
        (at(goal_xy, PLACE_Z), CLOSED, 1.5),
        (at(goal_xy, PLACE_Z), OPEN, 0.8),
        (at(goal_xy, HOVER_Z), OPEN, 1.5),
    ]


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    N = args.n_envs
    rng = np.random.default_rng(args.seed)

    gs.init(backend=gs.cpu if args.backend == "cpu" else gs.gpu, logging_level="warning", seed=args.seed)

    # ------------------------------------------------------------------------------------------
    # Scene
    # ------------------------------------------------------------------------------------------
    dt = 0.01  # 100 Hz physics
    decimation = 2  # controller at 50 Hz, like the MuJoCo demo
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=dt), show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    cube = scene.add_entity(
        morph=gs.morphs.Box(size=(CUBE_SIZE,) * 3, pos=tuple(CUBE_START)),
        material=gs.materials.Rigid(rho=0.05 / CUBE_SIZE**3, friction=1.5),  # 50 g cube
        surface=gs.surfaces.Default(color=(0.85, 0.2, 0.2)),
    )
    goal_marker = scene.add_entity(  # visual only: fixed in place, no collision
        morph=gs.morphs.Box(size=(0.05, 0.05, 0.002), pos=(CUBE_GOAL[0], CUBE_GOAL[1], 0.001),
                            fixed=True, collision=False),
        surface=gs.surfaces.Default(color=(0.1, 0.9, 0.2)),
    )
    franka = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))

    # A camera that sees the whole grid of environments (they are rendered side by side).
    side = int(np.ceil(np.sqrt(N)))
    cam = scene.add_camera(res=(960, 720), fov=45, GUI=False)  # pose is set after build()

    t0 = time.time()
    scene.build(n_envs=N, env_spacing=(1.2, 1.2))  # <-- the only change needed for N parallel worlds
    print(f"Built {N} parallel environments in {time.time() - t0:.1f} s")
    # In the merged view the camera pose is expressed in environment 0's frame, and env 0 sits in a
    # corner of the grid. Shift the camera so it looks at the centre of the whole grid instead.
    grid_centre = -scene.envs_offset[0]
    cam.set_pose(pos=grid_centre + np.array([0.6 + 1.1 * side, -0.7 * side, 0.6 + 0.5 * side]),
                 lookat=grid_centre + np.array([0.3, 0.05, 0.15]), up=np.array([0.0, 0.0, 1.0]))

    # ------------------------------------------------------------------------------------------
    # Per-environment randomisation (domain randomisation in miniature)
    # ------------------------------------------------------------------------------------------
    start_xy = CUBE_START[:2] + rng.uniform(-RANDOM_XY, RANDOM_XY, (N, 2))
    goal_xy = CUBE_GOAL[:2] + rng.uniform(-RANDOM_XY, RANDOM_XY, (N, 2))
    cube.set_pos(np.c_[start_xy, np.full(N, CUBE_SIZE / 2)])            # shape [N, 3]
    goal_marker.set_pos(np.c_[goal_xy, np.full(N, 0.001)])

    franka.set_dofs_kp([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100])
    franka.set_dofs_kv([450, 450, 350, 350, 200, 200, 200, 10, 10])
    franka.set_qpos(np.tile(HOME_Q, (N, 1)))
    franka.control_dofs_position(np.tile(HOME_Q, (N, 1)))
    hand = franka.get_link("hand")
    arm = np.arange(7)
    fingers = np.array([7, 8])
    down = np.tile(DOWN, (N, 1))
    tcp_local = np.array([0.0, 0.0, TCP_OFFSET])

    # Where is the TCP now? (hand pose + rotated offset) -- needed as the start of the first segment
    def tcp_pos():
        p, q = hand.get_pos(), hand.get_quat()  # [N,3], [N,4] (w,x,y,z)
        return (p + gs.utils.geom.transform_by_quat(torch.as_tensor(tcp_local, dtype=p.dtype).expand_as(p), q)).cpu().numpy()

    # ------------------------------------------------------------------------------------------
    # Run the program
    # ------------------------------------------------------------------------------------------
    cam.start_recording(save_to_filename=os.path.join(OUT_DIR, "02_pick_place.mp4"), fps=25)
    start = tcp_pos()
    max_cube_z = np.zeros(N)
    sim_t, wall0 = 0.0, time.time()
    for wp_i, (goal, grip, duration) in enumerate(waypoints(start_xy, goal_xy)):
        n_ctrl = int(duration / (dt * decimation))
        for k in range(n_ctrl):
            target = start + min_jerk((k + 1) / n_ctrl) * (goal - start)  # [N, 3]
            # ONE call solves IK for all N robots (damped least squares inside, like our MuJoCo code)
            q = franka.inverse_kinematics(link=hand, pos=target, quat=down, local_point=tcp_local)  # [N, 9]
            franka.control_dofs_position(q[:, arm], arm)
            franka.control_dofs_position(np.full((N, 2), grip), fingers)
            for _ in range(decimation):
                scene.step()
                sim_t += dt
            max_cube_z = np.maximum(max_cube_z, cube.get_pos()[:, 2].cpu().numpy())
        start = goal
        print(f"  waypoint {wp_i + 1}/8 done  t={sim_t:5.2f}s  mean cube z={cube.get_pos()[:, 2].mean():.3f}")
    cam.stop_recording()

    # ------------------------------------------------------------------------------------------
    # Evaluate every environment
    # ------------------------------------------------------------------------------------------
    cube_final = cube.get_pos().cpu().numpy()
    place_err = np.linalg.norm(cube_final[:, :2] - goal_xy, axis=1)
    lifted = max_cube_z - CUBE_SIZE / 2
    ok = (place_err < 0.02) & (lifted > 0.15) & (np.abs(cube_final[:, 2] - CUBE_SIZE / 2) < 0.005)
    print(f"\nSimulated {sim_t:.1f} s x {N} envs in {time.time() - wall0:.1f} s wall-clock")
    print(" env | cube start      | goal            | lifted | final error | result")
    for i in range(N):
        print(f" {i:3d} | {np.round(start_xy[i], 3)!s:15} | {np.round(goal_xy[i], 3)!s:15} | "
              f"{lifted[i] * 100:4.1f}cm | {place_err[i] * 100:7.1f} cm | {'OK' if ok[i] else 'FAIL'}")
    print(f"Success: {ok.sum()}/{N}")
    print(f"Saved {os.path.join(OUT_DIR, '02_pick_place.mp4')}")


if __name__ == "__main__":
    main()
