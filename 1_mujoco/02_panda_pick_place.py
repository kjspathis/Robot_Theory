"""
MuJoCo demo 2 -- Franka Panda pick-and-place, with inverse kinematics written by hand.

The SAME task is implemented in 2_genesis/02_panda_pick_place.py and 3_isaaclab/02_panda_pick_place.py,
so you can compare the three simulators line by line.

What this script teaches
------------------------
1. Loading a real robot model (Franka Panda from MuJoCo Menagerie) and EDITING it in Python with
   MjSpec: we add a cube, a target marker and a "tool centre point" (TCP) site between the fingers.
2. The robot's actuators are joint POSITION servos: you write the desired joint angle into
   data.ctrl and MuJoCo applies   torque = kp * (ctrl - q) - kd * qdot   internally.
   (Real Frankas are usually commanded the same way: joint positions at 50-1000 Hz.)
3. Inverse kinematics (IK): "which joint angles q put the gripper at position p with orientation R?"
   We solve it with the Jacobian (damped least squares), which is THE core algorithm of robot
   manipulation. Genesis and Isaac Lab ship the same algorithm as a library call.
4. Control at a lower rate than physics ("decimation"): physics runs at 500 Hz, our controller at 50 Hz.
5. A task as a sequence of waypoints with smooth (minimum-jerk) interpolation between them.

Run:    source setup/env.sh && python 1_mujoco/02_panda_pick_place.py
        python 1_mujoco/02_panda_pick_place.py --viewer     # interactive window (needs a display)
Output: outputs/mujoco/02_pick_place.mp4 and outputs/mujoco/02_pick_place.png
"""
import argparse
import os
import time

import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer  # the interactive GUI (only opened with --viewer)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "outputs", "mujoco"))
MENAGERIE = os.environ.get("MENAGERIE_DIR", os.path.join(HERE, "..", ".sim_tools", "mujoco_menagerie"))
PANDA_SCENE = os.path.join(MENAGERIE, "franka_emika_panda", "scene.xml")

# ---- The task (identical in all three simulators) --------------------------------------------
CUBE_SIZE = 0.04                       # 4 cm cube
CUBE_START = np.array([0.50, -0.15, CUBE_SIZE / 2])
CUBE_GOAL = np.array([0.45, 0.25, CUBE_SIZE / 2])
TCP_OFFSET = 0.1034                    # hand frame -> point between the fingertips [m]
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # quaternion (w,x,y,z): gripper pointing straight down
HOVER_Z, GRASP_Z, PLACE_Z = 0.25, 0.025, 0.03
OPEN, CLOSED = 255.0, 0.0              # Menagerie gripper actuator range: 0 (closed) .. 255 (open)
HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])  # the model's "home" keyframe

# (target TCP position, gripper command, duration [s]) -- the whole pick-and-place "program".
WAYPOINTS = [
    (np.r_[CUBE_START[:2], HOVER_Z], OPEN, 2.0),    # 1. move above the cube
    (np.r_[CUBE_START[:2], GRASP_Z], OPEN, 1.5),    # 2. descend
    (np.r_[CUBE_START[:2], GRASP_Z], CLOSED, 0.8),  # 3. close the gripper (stand still)
    (np.r_[CUBE_START[:2], HOVER_Z], CLOSED, 1.5),  # 4. lift
    (np.r_[CUBE_GOAL[:2], HOVER_Z], CLOSED, 2.0),   # 5. carry
    (np.r_[CUBE_GOAL[:2], PLACE_Z], CLOSED, 1.5),   # 6. lower
    (np.r_[CUBE_GOAL[:2], PLACE_Z], OPEN, 0.8),     # 7. release
    (np.r_[CUBE_GOAL[:2], HOVER_Z], OPEN, 1.5),     # 8. retreat
]


# ===============================================================================================
# 1) Build the model: load the Menagerie Panda scene and add things to it with MjSpec.
# ===============================================================================================
def build_model(gravity_compensation: bool = False) -> mujoco.MjModel:
    if not os.path.exists(PANDA_SCENE):
        raise FileNotFoundError(f"{PANDA_SCENE} not found -- run setup/get_assets.sh first")
    spec = mujoco.MjSpec.from_file(PANDA_SCENE)
    spec.option.timestep = 0.002  # 500 Hz physics
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 540  # offscreen video size
    if gravity_compensation:
        # Cancel gravity on the robot's links, like the real Franka's controller does internally.
        # (Off in this demo, so you can see the PD steady-state error; demo 03 turns it on.)
        for name in ("link1", "link2", "link3", "link4", "link5", "link6", "link7",
                     "hand", "left_finger", "right_finger"):
            spec.body(name).gravcomp = 1.0

    # A site is a massless, non-colliding reference frame. Put one between the fingertips: this is
    # the point we will control with IK (the "TCP" / end-effector).
    tcp = spec.body("hand").add_site()
    tcp.name, tcp.pos, tcp.size = "tcp", [0, 0, TCP_OFFSET], [0.006, 0, 0]
    tcp.rgba = [0, 1, 0, 1]

    # The cube: a body with a free joint (it can be pushed / grasped / dropped).
    cube = spec.worldbody.add_body()
    cube.name, cube.pos = "cube", CUBE_START
    cube.add_freejoint().name = "cube_free"
    g = cube.add_geom()
    g.type, g.size, g.rgba = mujoco.mjtGeom.mjGEOM_BOX, [CUBE_SIZE / 2] * 3, [0.85, 0.2, 0.2, 1]
    g.mass = 0.05
    g.friction = [1.5, 0.005, 0.0001]  # sliding, torsional, rolling friction

    # A translucent green marker showing where the cube should go (visual only: contype=0).
    goal = spec.worldbody.add_geom()
    goal.name = "goal"
    goal.type, goal.size = mujoco.mjtGeom.mjGEOM_BOX, [CUBE_SIZE / 2 + 0.005, CUBE_SIZE / 2 + 0.005, 0.001]
    goal.pos, goal.rgba = [CUBE_GOAL[0], CUBE_GOAL[1], 0.001], [0.1, 0.9, 0.2, 0.5]
    goal.contype = goal.conaffinity = 0

    # The keyframe "home" in panda.xml only lists the 9 robot values; now qpos also contains the
    # cube's free joint (7 values), so we rewrite the keyframe with the full vector.
    key = spec.key("home")
    key.qpos = np.r_[HOME_Q, 0.04, 0.04, CUBE_START, 1, 0, 0, 0]
    key.ctrl = np.r_[HOME_Q, OPEN]
    return spec.compile()


# ===============================================================================================
# 2) Inverse kinematics by damped least squares (DLS), solved on a SEPARATE MjData so it never
#    disturbs the physics. Pure geometry -- no forces, no time.
# ===============================================================================================
class PandaIK:
    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)  # scratch copy used only for kinematics
        self.site = model.site("tcp").id
        self.arm_dofs = np.arange(7)  # joint1..joint7 are the first 7 dofs
        self.q_lo = model.jnt_range[:7, 0]
        self.q_hi = model.jnt_range[:7, 1]

    def tcp_pose(self, q):
        """Forward kinematics: joint angles -> TCP position + orientation (quaternion)."""
        self.d.qpos[:7] = q
        mujoco.mj_kinematics(self.m, self.d)  # positions/orientations of every body and site
        mujoco.mj_comPos(self.m, self.d)      # quantities the Jacobian needs
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.d.site_xmat[self.site])
        return self.d.site_xpos[self.site].copy(), quat

    def solve(self, q_init, target_pos, target_quat, iters=30, damping=0.05, tol=1e-4, null_gain=0.1):
        """
        Iterate   dq = J^T (J J^T + lambda^2 I)^-1 e   until the 6-D pose error e is tiny.

        e = [position error (3), orientation error as a rotation vector (3)]
        J = 6x7 Jacobian: how the TCP moves (linear + angular velocity) per unit joint velocity.
        The Panda has 7 joints for a 6-D task -> one redundant DoF. We use it for a secondary goal
        (stay close to the home posture) by projecting into the Jacobian's null space.
        """
        q = q_init.copy()
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            pos, quat = self.tcp_pose(q)
            # orientation error: the rotation that takes the current frame to the target frame
            q_err, cur_conj, rotvec = np.empty(4), np.empty(4), np.empty(3)
            mujoco.mju_negQuat(cur_conj, quat)
            mujoco.mju_mulQuat(q_err, target_quat, cur_conj)
            mujoco.mju_quat2Vel(rotvec, q_err, 1.0)
            err = np.r_[target_pos - pos, rotvec]
            if np.linalg.norm(err) < tol:
                break
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.site)
            J = np.vstack([jacp, jacr])[:, self.arm_dofs]  # 6x7
            JJt = J @ J.T + (damping**2) * np.eye(6)
            J_pinv = J.T @ np.linalg.inv(JJt)                # damped pseudo-inverse, 7x6
            dq_task = J_pinv @ err
            # Null-space projector: joint motions that leave the TCP where it is. It must use the EXACT
            # pseudo-inverse; with the damped one it leaks ~1 mm of TCP motion per solve.
            N = np.eye(7) - np.linalg.pinv(J) @ J
            dq_null = N @ (null_gain * (HOME_Q - q))
            q = np.clip(q + dq_task + dq_null, self.q_lo, self.q_hi)
        return q, np.linalg.norm(err[:3])


def min_jerk(s: float) -> float:
    """Smooth 0->1 profile with zero velocity and acceleration at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


# ===============================================================================================
# 3) Main loop
# ===============================================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer (needs a display)")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)  # robot at home, cube in place
    mujoco.mj_forward(model, data)

    ik = PandaIK(model)
    cube_body = model.body("cube").id
    tcp_site = model.site("tcp").id
    left_finger_q = model.joint("finger_joint1").qposadr[0]

    print(f"Model: nq={model.nq} nv={model.nv} nu={model.nu}  actuators="
          f"{[model.actuator(i).name for i in range(model.nu)]}")

    physics_dt = model.opt.timestep
    decimation = 10  # controller runs every 10 physics steps -> 50 Hz
    renderer = None if args.no_video else mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.3, 0.05, 0.3]
    cam.distance, cam.azimuth, cam.elevation = 2.0, 150, -22
    fps = 30
    steps_per_frame = round(1 / (fps * physics_dt))
    frames, log = [], {k: [] for k in ("t", "target", "tcp", "cube", "finger", "ik_err")}

    viewer = None
    if args.viewer:
        viewer = mujoco.viewer.launch_passive(model, data)

    # --- run the waypoint program ---
    q_cmd = HOME_Q.copy()
    start_pos, _ = ik.tcp_pose(q_cmd)
    step, wall0 = 0, time.time()
    for wp_i, (goal_pos, grip, duration) in enumerate(WAYPOINTS):
        n_ctrl = int(duration / (physics_dt * decimation))
        for k in range(n_ctrl):
            # 1) where should the TCP be right now? (smooth interpolation along a straight line)
            target = start_pos + min_jerk((k + 1) / n_ctrl) * (goal_pos - start_pos)
            # 2) IK: which joint angles achieve it? (warm-started from the last solution)
            q_cmd, ik_err = ik.solve(q_cmd, target, DOWN)
            # 3) send to the position servos: 7 arm joints + 1 gripper actuator
            data.ctrl[:7] = q_cmd
            data.ctrl[7] = grip
            # 4) let physics run `decimation` steps with this command held constant
            for _ in range(decimation):
                mujoco.mj_step(model, data)
                if renderer is not None and step % steps_per_frame == 0:
                    renderer.update_scene(data, camera=cam)
                    frames.append(renderer.render())
                step += 1
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0.0, data.time - (time.time() - wall0)))  # real-time pacing
            log["t"].append(data.time)
            log["target"].append(target)
            log["tcp"].append(data.site_xpos[tcp_site].copy())
            log["cube"].append(data.xpos[cube_body].copy())
            log["finger"].append(2 * data.qpos[left_finger_q])  # gripper opening [m]
            log["ik_err"].append(ik_err)
        start_pos = goal_pos
        print(f"  waypoint {wp_i + 1}/{len(WAYPOINTS)} done  t={data.time:5.2f}s  "
              f"tcp={np.round(data.site_xpos[tcp_site], 3)}  cube={np.round(data.xpos[cube_body], 3)}")

    # --- evaluate ---
    log = {k: np.array(v) for k, v in log.items()}
    cube_final = data.xpos[cube_body]
    place_err = np.linalg.norm(cube_final[:2] - CUBE_GOAL[:2])
    max_lift = log["cube"][:, 2].max() - CUBE_START[2]
    track_err = np.linalg.norm(log["tcp"] - log["target"], axis=1)
    success = place_err < 0.02 and max_lift > 0.15 and abs(cube_final[2] - CUBE_SIZE / 2) < 0.005
    print(f"\nSimulated {data.time:.1f} s in {time.time() - wall0:.1f} s wall-clock")
    print(f"Cube lifted by {max_lift * 100:.1f} cm, final position {np.round(cube_final, 3)}, "
          f"{place_err * 100:.1f} cm from the goal")
    print(f"TCP tracking error: mean {track_err.mean() * 1000:.1f} mm, max {track_err.max() * 1000:.1f} mm "
          f"(IK residual max {log['ik_err'].max() * 1000:.2f} mm)")
    print("SUCCESS" if success else "FAILED")

    if viewer is not None:
        viewer.close()
    if frames:
        video = os.path.join(OUT_DIR, "02_pick_place.mp4")
        imageio.mimsave(video, frames, fps=fps, codec="libx264", macro_block_size=1)
        print(f"Saved {video}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for i, c in enumerate("xyz"):
        ax[0].plot(log["t"], log["target"][:, i], "--", color=f"C{i}")
        ax[0].plot(log["t"], log["tcp"][:, i], color=f"C{i}", label=f"TCP {c}")
    ax[0].set(title="TCP: target (dashed) vs actual", xlabel="time [s]", ylabel="m")
    ax[0].legend()
    ax[1].plot(log["t"], track_err * 1000)
    ax[1].set(title="TCP tracking error", xlabel="time [s]", ylabel="mm")
    ax[2].plot(log["t"], log["cube"][:, 2] * 100, label="cube height [cm]")
    ax[2].plot(log["t"], log["finger"] * 100, label="gripper opening [cm]")
    ax[2].set(title="Grasp", xlabel="time [s]")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "02_pick_place.png"), dpi=110)


if __name__ == "__main__":
    main()
