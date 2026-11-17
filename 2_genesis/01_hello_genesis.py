"""
Genesis demo 1 -- "hello world": scene, entities, build, step, camera.

What this script teaches
------------------------
1. gs.init(backend=...) picks the compute device. Genesis compiles its physics kernels for that
   device (just-in-time, the first run is slow ~1 min, later runs reuse the cache).
2. A Scene holds options (timestep, gravity, ...) + entities. Each entity = morph + material + surface:
       morph    -> the SHAPE / model file: Plane, Box, Sphere, MJCF, URDF, Mesh ...
       material -> the PHYSICS (rigid, soft MPM, cloth PBD, fluid SPH ...)
       surface  -> the LOOK (color, texture) -- rendering only
3. scene.build() freezes the scene and compiles it. After build you can only change STATE
   (positions, velocities, controls), not structure. Same idea as MjModel/MjData in MuJoCo.
4. Robots are controlled through their DoFs with a built-in PD controller:
       entity.control_dofs_position(q_target)   ->  tau = kp (q_target - q) - kv qdot
5. Cameras are separate objects you add to the scene; recording happens automatically on each step.

The world: a floor, a box dropped from 1 m (same free-fall check as the MuJoCo demo), and a Franka
Panda loaded straight from MuJoCo's MJCF file. For the first 0.4 s the robot gets NO command and
sags under gravity like a rag doll; then its PD controller is switched on and pulls it back home.
(Try T_PD_ON = 1.0: the arm crashes into the floor -- and the fingers get wedged past their joint
limit, a typical artifact of hard impacts in any simulator.)

Run:   source setup/env.sh && python 2_genesis/01_hello_genesis.py              (CPU backend)
       python 2_genesis/01_hello_genesis.py --backend gpu                       (needs driver >= 545)
Output: outputs/genesis/01_hello.mp4
"""
import argparse
import os
import time

import numpy as np

import genesis as gs

T_PD_ON = 0.4  # seconds without any command
OUT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "genesis"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cpu", choices=["cpu", "gpu"],
                        help="gpu = CUDA. On this server's 535 driver Genesis' CUDA backend is unavailable (see docs).")
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    # ------------------------------------------------------------------------------------------
    # 1) Initialise Genesis once per process.
    # ------------------------------------------------------------------------------------------
    gs.init(backend=gs.cpu if args.backend == "cpu" else gs.gpu, logging_level="warning")

    # ------------------------------------------------------------------------------------------
    # 2) Create the scene. show_viewer=False because there is no display on the server.
    # ------------------------------------------------------------------------------------------
    dt = 0.01
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=(0.0, 0.0, -9.81)),
        show_viewer=False,
    )

    # ------------------------------------------------------------------------------------------
    # 3) Add entities. Positions are in metres, z is up.
    # ------------------------------------------------------------------------------------------
    scene.add_entity(gs.morphs.Plane())
    box = scene.add_entity(
        morph=gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=(0.0, 0.8, 1.0)),
        surface=gs.surfaces.Default(color=(0.9, 0.3, 0.2)),
    )
    # The same Franka MJCF file that MuJoCo Menagerie provides (Genesis ships a copy of it).
    franka = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))

    cam = scene.add_camera(res=(960, 540), pos=(1.5, 1.6, 0.9), lookat=(0.0, 0.35, 0.35), fov=45, GUI=False)

    # ------------------------------------------------------------------------------------------
    # 4) Build = compile. Everything structural must be added before this line.
    # ------------------------------------------------------------------------------------------
    t0 = time.time()
    scene.build()
    print(f"scene.build() took {time.time() - t0:.1f} s (kernel compilation; cached for next runs)")

    # A robot is a tree of LINKS connected by JOINTS; each joint has DoFs (degrees of freedom).
    print(f"Franka: {franka.n_links} links, {franka.n_joints} joints, {franka.n_dofs} DoFs")
    print("  joints:", [j.name for j in franka.joints if j.dofs_idx_local])

    # PD gains for the joint servos (same numbers as the actuators in Menagerie's panda.xml).
    franka.set_dofs_kp([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100])
    franka.set_dofs_kv([450, 450, 350, 350, 200, 200, 200, 10, 10])
    franka.set_dofs_force_range(lower=[-87] * 4 + [-12] * 3 + [-100] * 2, upper=[87] * 4 + [12] * 3 + [100] * 2)
    home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853, 0.04, 0.04])
    franka.set_qpos(home)  # teleport the robot to its home pose (sets state, no physics)

    # ------------------------------------------------------------------------------------------
    # 5) Simulate. The camera records one frame every ~1/30 s of simulated time on its own.
    # ------------------------------------------------------------------------------------------
    cam.start_recording(save_to_filename=os.path.join(OUT_DIR, "01_hello.mp4"), fps=30)
    hand = franka.get_link("hand")
    log_t, log_z = [], []
    for i in range(int(4.0 / dt)):
        t = i * dt
        if abs(t - T_PD_ON) < dt / 2:  # switch the PD controller on
            franka.control_dofs_position(home)
            print(f"t={T_PD_ON} s  hand height sagged from 0.618 to {hand.get_pos()[2]:.3f} m  -> PD ON")
        scene.step()
        log_t.append(t + dt)
        log_z.append(float(box.get_pos()[2]))  # getters return torch tensors
    cam.stop_recording()

    # ------------------------------------------------------------------------------------------
    # 6) Check against physics, like in the MuJoCo demo.
    # ------------------------------------------------------------------------------------------
    log_t, log_z = np.array(log_t), np.array(log_z)
    t_hit_sim = log_t[np.argmax(log_z <= 0.1 + 2e-3)]
    print(f"Box lands at t = {t_hit_sim:.2f} s (analytic {np.sqrt(2 * 0.9 / 9.81):.2f} s), rests at z = {log_z[-1]:.3f} m")
    print(f"Hand height at the end: {hand.get_pos()[2]:.3f} m (home pose)   qpos = {np.round(franka.get_qpos().cpu().numpy(), 2)}")
    print(f"Saved {os.path.join(OUT_DIR, '01_hello.mp4')}")


if __name__ == "__main__":
    main()
