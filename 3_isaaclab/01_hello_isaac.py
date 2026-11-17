"""
Isaac Lab demo 1 -- "hello world": app launch, stage, spawning assets, stepping, a camera.

NOTE: this script runs INSIDE the Isaac Lab container (Isaac Sim needs Ubuntu 22.04's glibc,
this server has 20.04). Launch it with:   bash 3_isaaclab/run_in_container.sh 01_hello_isaac.py
It was written against the Isaac Lab v2.1.0 source/tutorials but could NOT be executed on this
server (no container access yet) -- see docs/03_isaac_lab.md.

What this script teaches
------------------------
1. Isaac Lab is a Python library ON TOP OF Isaac Sim, which is an Omniverse "Kit" application.
   You must LAUNCH THE APP FIRST (AppLauncher) and only then import anything from isaaclab.*
   or isaacsim.* -- those modules need the running app.
2. The world is a USD stage (Universal Scene Description, Pixar's 3D scene format). Every object
   is a "prim" at a path like /World/Box. Spawning = writing prims into the stage.
3. Isaac Lab describes everything with CONFIG classes (...Cfg), then builds objects from them:
       RigidObjectCfg -> RigidObject (a free body),  ArticulationCfg -> Articulation (a robot)
4. sim.reset() starts the physics engine (PhysX) -- the equivalent of MuJoCo's compile or
   Genesis' scene.build().
5. The loop is:  set targets -> write_data_to_sim() -> sim.step() -> update(dt) -> read .data
6. Data lives in torch tensors on the GPU, always with a leading [num_envs/num_objects] dimension.

Same world as the other two hello demos: floor, a box dropped from 1 m (free-fall check), a
Franka Panda holding its default pose with its joint PD drives, and a camera recording a video.
"""
import argparse

from isaaclab.app import AppLauncher

# --- 1) Launch the Omniverse app (adds --headless, --device, --enable_cameras ... to the CLI) ---
parser = argparse.ArgumentParser(description="Isaac Lab hello world")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True  # we render a video, which needs the camera/rendering extensions
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# --- everything else is imported AFTER the app is running ---
import os

import imageio
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sensors.camera import Camera, CameraCfg

from isaaclab_assets import FRANKA_PANDA_CFG  # isort:skip

OUT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "isaaclab"))


def design_scene():
    """Write prims into the USD stage."""
    # Ground and light: spawned directly (static, no physics handle needed afterwards).
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)  # cfg.func(prim_path, cfg) spawns it
    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8))
    light_cfg.func("/World/Light", light_cfg)

    # A 20 cm, 1 kg box 1 m above the floor.
    box = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Box",
            spawn=sim_utils.CuboidCfg(
                size=(0.2, 0.2, 0.2),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),      # makes it a dynamic body
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),  # makes it collide
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.3, 0.2)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.8, 1.0)),
        )
    )

    # The Franka Panda: a USD asset downloaded from NVIDIA's asset server on first use.
    # FRANKA_PANDA_CFG = USD file + initial joint angles + "actuators" (joint PD gains).
    franka = Articulation(FRANKA_PANDA_CFG.replace(prim_path="/World/Franka"))

    # A camera prim. The camera is a SENSOR: its data is produced by the RTX renderer.
    camera = Camera(
        CameraCfg(
            prim_path="/World/RecordingCam",
            update_period=0,  # render on every update
            height=540,
            width=960,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 100.0)),
        )
    )
    return box, franka, camera


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- 2) The simulation context: timestep + device (cuda:0 or cpu) ---
    dt = 0.01
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=args.device))
    box, franka, camera = design_scene()

    # --- 3) Start physics: creates the PhysX handles for every asset ---
    sim.reset()
    print("[INFO] Physics started. Franka joints:", franka.joint_names)

    camera.set_world_poses_from_view(
        eyes=torch.tensor([[1.5, 1.6, 0.9]], device=sim.device),
        targets=torch.tensor([[0.0, 0.35, 0.35]], device=sim.device),
    )

    # --- 4) Simulate 4 s ---
    frames, log_t, log_z = [], [], []
    steps_per_frame = 3  # 100 Hz physics -> ~33 fps video
    for step in range(int(4.0 / dt)):
        # hold the default (initial) joint angles with the joint PD drives
        franka.set_joint_position_target(franka.data.default_joint_pos)
        franka.write_data_to_sim()   # push targets to PhysX
        sim.step()                   # physics (+ rendering, since cameras are enabled)
        franka.update(dt)            # pull new state from PhysX into franka.data
        box.update(dt)
        camera.update(dt)
        log_t.append((step + 1) * dt)
        log_z.append(box.data.root_pos_w[0, 2].item())
        if step % steps_per_frame == 0:
            frames.append(camera.data.output["rgb"][0, ..., :3].cpu().numpy())

    # --- 5) Free-fall check, exactly as in the MuJoCo/Genesis demos ---
    log_t, log_z = np.array(log_t), np.array(log_z)
    t_hit = log_t[np.argmax(log_z <= 0.1 + 2e-3)]
    print(f"[RESULT] Box lands at t = {t_hit:.2f} s (analytic {np.sqrt(2 * 0.9 / 9.81):.2f} s), rests at z = {log_z[-1]:.3f} m")
    print(f"[RESULT] Franka joint positions: {np.round(franka.data.joint_pos[0].cpu().numpy(), 2)}")

    video = os.path.join(OUT_DIR, "01_hello.mp4")
    imageio.mimsave(video, frames, fps=33, codec="libx264", macro_block_size=1)
    print(f"[RESULT] Saved {video}")


if __name__ == "__main__":
    main()
    simulation_app.close()
