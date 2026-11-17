"""
Isaac Lab demo 2 -- Franka Panda pick-and-place in N parallel environments.

NOTE: runs INSIDE the Isaac Lab container:  bash 3_isaaclab/run_in_container.sh 02_panda_pick_place.py --num_envs 4
Written against the Isaac Lab v2.1.0 source (scripts/tutorials/05_controllers/run_diff_ik.py is
the reference) but NOT executed on this server yet -- see docs/03_isaac_lab.md.

Same task as 1_mujoco/02_panda_pick_place.py and 2_genesis/02_panda_pick_place.py. What is new:
  * The scene is a CONFIG CLASS (InteractiveSceneCfg). Every asset whose prim path contains
    {ENV_REGEX_NS} is cloned once per environment: /World/envs/env_0/Robot, env_1/Robot, ...
  * IK = DifferentialIKController: ONE damped-least-squares step per control tick, using the
    Jacobian computed by PhysX on the GPU for all robots at once. (Our MuJoCo code iterates the
    same formula to convergence; the differential version just does one iteration per tick, which
    is enough when the target moves smoothly.)
  * Joint "actuators" are implicit PD drives inside PhysX, configured in FRANKA_PANDA_HIGH_PD_CFG.
    That config also switches gravity OFF for the robot links (a common trick for task-space
    control -- real controllers do gravity compensation instead).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Panda pick-and-place with differential IK")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import math
import os
import time

import imageio
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import CUBOID_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors.camera import Camera, CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms

from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG  # isort:skip

OUT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "isaaclab"))

# ---- The task (identical in all three simulators) --------------------------------------------
CUBE_SIZE = 0.04
CUBE_START = np.array([0.50, -0.15, CUBE_SIZE / 2])
CUBE_GOAL = np.array([0.45, 0.25, CUBE_SIZE / 2])
TCP_OFFSET = 0.1034                    # panda_hand frame -> point between the fingertips [m]
DOWN = [0.0, 1.0, 0.0, 0.0]            # quaternion (w,x,y,z): gripper pointing straight down
HOVER_Z, GRASP_Z, PLACE_Z = 0.25, 0.025, 0.03
OPEN, CLOSED = 0.04, 0.0
HOME = {"panda_joint1": 0.0, "panda_joint2": 0.0, "panda_joint3": 0.0, "panda_joint4": -1.57079,
        "panda_joint5": 0.0, "panda_joint6": 1.57079, "panda_joint7": -0.7853, "panda_finger_joint.*": OPEN}
RANDOM_XY = 0.05


# ===============================================================================================
# The scene, declared as a config. InteractiveScene clones it num_envs times.
# ===============================================================================================
@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/Light",
                         spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)))
    robot = FRANKA_PANDA_HIGH_PD_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=HOME),  # same home pose as the other demos
    )
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.2, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(CUBE_START)),
    )


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(args.seed)

    dt, decimation = 0.01, 2  # physics 100 Hz, controller 50 Hz (same as the other demos)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=args.device))
    scene = InteractiveScene(PickPlaceSceneCfg(num_envs=args.num_envs, env_spacing=1.2))
    N, dev = scene.num_envs, sim.device

    # Goal markers (visual only) and a camera looking at the whole grid. Both live outside the
    # per-environment clones, so they are created directly rather than through the scene config.
    goal_cfg = CUBOID_MARKER_CFG.copy()  # copy: never modify the library's global config
    goal_cfg.prim_path = "/Visuals/goals"
    goal_cfg.markers["cuboid"].size = (0.05, 0.05, 0.002)
    goal_cfg.markers["cuboid"].visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2))
    goal_markers = VisualizationMarkers(goal_cfg)
    camera = Camera(CameraCfg(prim_path="/World/RecordingCam", update_period=0, height=720, width=960,
                              data_types=["rgb"],
                              spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 100.0))))

    sim.reset()  # start PhysX -- like mj compile / scene.build()
    robot, cube = scene["robot"], scene["cube"]
    origins = scene.env_origins  # [N, 3] world position of each environment

    side = math.ceil(math.sqrt(N))
    centre = origins.mean(dim=0)
    camera.set_world_poses_from_view(
        eyes=(centre + torch.tensor([0.6 + 1.1 * side, -0.7 * side, 0.6 + 0.5 * side], device=dev))[None],
        targets=(centre + torch.tensor([0.3, 0.05, 0.15], device=dev))[None],
    )

    # ---- Per-environment randomisation of cube start and goal ----
    start_xy = torch.tensor(CUBE_START[:2], device=dev) + (torch.rand(N, 2, device=dev) * 2 - 1) * RANDOM_XY
    goal_xy = torch.tensor(CUBE_GOAL[:2], device=dev) + (torch.rand(N, 2, device=dev) * 2 - 1) * RANDOM_XY
    cube_pose = torch.zeros(N, 7, device=dev)
    cube_pose[:, :2] = start_xy
    cube_pose[:, 2] = CUBE_SIZE / 2
    cube_pose[:, 3] = 1.0  # identity quaternion (w=1)
    cube_pose[:, :3] += origins  # write_* functions take WORLD coordinates
    cube.write_root_pose_to_sim(cube_pose)
    cube.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
    goal_pos_w = torch.cat([goal_xy, torch.full((N, 1), 0.001, device=dev)], dim=1) + origins
    goal_markers.visualize(translations=goal_pos_w)

    # ---- IK controller + index bookkeeping ----
    ik = DifferentialIKController(
        DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        num_envs=N, device=dev,
    )
    arm_ids, _ = robot.find_joints("panda_joint.*")
    finger_ids, _ = robot.find_joints("panda_finger_joint.*")
    hand_id = robot.find_bodies("panda_hand")[0][0]
    jac_id = hand_id - 1 if robot.is_fixed_base else hand_id  # fixed-base Jacobians skip the root body
    down = torch.tensor(DOWN, device=dev).repeat(N, 1)

    def tcp_to_hand(tcp_pos_b):
        """The IK controls the hand frame. With the gripper pointing down, the hand is TCP_OFFSET above the TCP."""
        return tcp_pos_b + torch.tensor([0.0, 0.0, TCP_OFFSET], device=dev)

    def at(xy, z):
        return torch.cat([xy, torch.full((N, 1), z, device=dev)], dim=1)

    program = [  # (target TCP position [N,3] in the robot base frame, gripper target, duration)
        (at(start_xy, HOVER_Z), OPEN, 2.0), (at(start_xy, GRASP_Z), OPEN, 1.5),
        (at(start_xy, GRASP_Z), CLOSED, 0.8), (at(start_xy, HOVER_Z), CLOSED, 1.5),
        (at(goal_xy, HOVER_Z), CLOSED, 2.0), (at(goal_xy, PLACE_Z), CLOSED, 1.5),
        (at(goal_xy, PLACE_Z), OPEN, 0.8), (at(goal_xy, HOVER_Z), OPEN, 1.5),
    ]

    # one physics step so .data is valid
    scene.write_data_to_sim()
    sim.step()
    scene.update(dt)
    hand_w = robot.data.body_state_w[:, hand_id, :7]
    root_w = robot.data.root_state_w[:, :7]
    hand_b, _ = subtract_frame_transforms(root_w[:, :3], root_w[:, 3:7], hand_w[:, :3], hand_w[:, 3:7])
    start = hand_b - torch.tensor([0.0, 0.0, TCP_OFFSET], device=dev)  # current TCP (pointing down)

    frames, max_cube_z, step = [], torch.zeros(N, device=dev), 0
    wall0 = time.time()
    for wp_i, (goal, grip, duration) in enumerate(program):
        n_ctrl = int(duration / (dt * decimation))
        for k in range(n_ctrl):
            target = start + min_jerk((k + 1) / n_ctrl) * (goal - start)
            # --- read state from the simulator (base frame = env frame, robot sits at the env origin) ---
            jacobian = robot.root_physx_view.get_jacobians()[:, jac_id, :, arm_ids]  # [N, 6, 7]
            hand_w = robot.data.body_state_w[:, hand_id, :7]
            root_w = robot.data.root_state_w[:, :7]
            hand_pos_b, hand_quat_b = subtract_frame_transforms(root_w[:, :3], root_w[:, 3:7], hand_w[:, :3], hand_w[:, 3:7])
            # --- one DLS IK step: desired hand pose -> desired joint angles ---
            ik.set_command(torch.cat([tcp_to_hand(target), down], dim=1))
            q_arm = ik.compute(hand_pos_b, hand_quat_b, jacobian, robot.data.joint_pos[:, arm_ids])
            robot.set_joint_position_target(q_arm, joint_ids=arm_ids)
            robot.set_joint_position_target(torch.full((N, len(finger_ids)), grip, device=dev), joint_ids=finger_ids)
            for _ in range(decimation):
                scene.write_data_to_sim()
                sim.step()
                scene.update(dt)
                camera.update(dt)
                if step % 4 == 0:  # 25 fps video
                    frames.append(camera.data.output["rgb"][0, ..., :3].cpu().numpy())
                step += 1
            max_cube_z = torch.maximum(max_cube_z, cube.data.root_pos_w[:, 2])
        start = goal
        print(f"  waypoint {wp_i + 1}/8 done  mean cube z = {cube.data.root_pos_w[:, 2].mean():.3f}")

    # ---- Evaluate ----
    cube_local = cube.data.root_pos_w - origins
    place_err = torch.linalg.norm(cube_local[:, :2] - goal_xy, dim=1)
    lifted = max_cube_z - CUBE_SIZE / 2
    ok = (place_err < 0.02) & (lifted > 0.15) & ((cube_local[:, 2] - CUBE_SIZE / 2).abs() < 0.005)
    print(f"[RESULT] Simulated {step * dt:.1f} s x {N} envs in {time.time() - wall0:.1f} s wall-clock")
    for i in range(N):
        print(f"  env {i}: lifted {lifted[i] * 100:4.1f} cm, final error {place_err[i] * 100:5.1f} cm -> {'OK' if ok[i] else 'FAIL'}")
    print(f"[RESULT] Success: {int(ok.sum())}/{N}")
    video = os.path.join(OUT_DIR, "02_pick_place.mp4")
    imageio.mimsave(video, frames, fps=25, codec="libx264", macro_block_size=1)
    print(f"[RESULT] Saved {video}")


if __name__ == "__main__":
    main()
    simulation_app.close()
