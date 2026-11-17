"""
Shared code for demo 03 (behavior cloning): the environment and the "expert" (teacher) policy.

Used by 03a_collect_demos.py, 03c_run_policy.py, 03d_dagger.py and bc_policy.py.
It reuses the robot model and the IK solver of 02_panda_pick_place.py.

The interface every policy uses -- the expert and the neural network alike -- is

        action = policy(observation)          called 50 times per second

    observation (9 numbers):  where the hand is (tcp x,y,z), how open the gripper is,
                              where the cube is (x,y,z), where the goal is (x,y)
    action      (4 numbers):  how far to move the hand in the next 20 ms (dx,dy,dz; at most 2 cm),
                              and the gripper command (> 0 open, < 0 close)

The robot side (IK + joint position servos) turns the action into joint motion, exactly like
demo 02 does. A policy never sees joint angles or torques.
"""
import importlib
import os

import mujoco
import numpy as np

pp = importlib.import_module("02_panda_pick_place")  # file name starts with a digit, so no plain `import`

OUT_DIR = os.path.normpath(os.path.join(pp.HERE, "..", "outputs", "mujoco", "bc"))

# ---- The randomized task ---------------------------------------------------------------------
CUBE_XY_RANGE = np.array([[0.40, 0.60], [-0.25, -0.05]])  # x range, y range of the cube's start
GOAL_XY_RANGE = np.array([[0.40, 0.60], [0.10, 0.30]])    # x range, y range of the goal
CUBE_SIZE = pp.CUBE_SIZE

DECIMATION = 10                                  # 10 physics steps (2 ms) per control step
CTRL_DT = DECIMATION * 0.002                     # 20 ms -> 50 Hz control
EPISODE_STEPS = 600                              # 12 s per episode
MAX_STEP = 0.02                                  # the hand may move at most 2 cm per control step

OBS_NAMES = ["tcp_x", "tcp_y", "tcp_z", "gripper_width", "cube_x", "cube_y", "cube_z", "goal_x", "goal_y"]
ACT_NAMES = ["dx", "dy", "dz", "gripper"]


class PickPlaceEnv:
    """One Panda + one cube + one goal. reset() randomizes them, step(action) advances 20 ms."""

    def __init__(self, render: bool = False):
        # Gravity compensation ON: the real Franka cancels gravity internally, and it means that
        # "stay where you are" (dx=dy=dz=0) really keeps the hand still.
        self.model = pp.build_model(gravity_compensation=True)
        # The Menagerie gripper is a soft spring: 100 N/m x 2 cm = only ~2 N of squeeze on a 4 cm cube,
        # and the cube slowly slides out (74 of 200 expert runs failed). The real Franka Hand squeezes
        # with tens of newtons, so make the spring 10x stiffer (~20 N): the expert then succeeds 200/200.
        grip = self.model.actuator("actuator8").id
        k = 1000.0
        self.model.actuator_gainprm[grip, 0] = 0.04 * k / 255  # ctrl 0..255 -> 0..4 cm target
        self.model.actuator_biasprm[grip, 1:3] = [-k, -k / 10]  # stiffness, damping
        self.data = mujoco.MjData(self.model)
        self.ik = pp.PandaIK(self.model)
        self.tcp = self.model.site("tcp").id
        self.cube = self.model.body("cube").id
        self.cube_qadr = self.model.joint("cube_free").qposadr[0]
        self.finger_qadr = self.model.joint("finger_joint1").qposadr[0]
        self.goal_geom = self.model.geom("goal").id
        self.home_key = self.model.key("home").id
        self.renderer = mujoco.Renderer(self.model, height=540, width=960) if render else None
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.40, 0.03, 0.26]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.45, 150, -22
        self.frames = []

    # ---- reset / observe / act ----
    def reset(self, rng: np.random.Generator) -> np.ndarray:
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, self.home_key)
        q0 = np.clip(pp.HOME_Q + rng.normal(0.0, 0.03, 7), self.ik.q_lo, self.ik.q_hi)  # slightly different start
        d.qpos[:7] = d.ctrl[:7] = q0
        cube_xy = rng.uniform(CUBE_XY_RANGE[:, 0], CUBE_XY_RANGE[:, 1])
        self.goal_xy = rng.uniform(GOAL_XY_RANGE[:, 0], GOAL_XY_RANGE[:, 1])
        d.qpos[self.cube_qadr:self.cube_qadr + 7] = [*cube_xy, CUBE_SIZE / 2, 1, 0, 0, 0]
        m.geom_pos[self.goal_geom][:2] = self.goal_xy  # move the green marker
        mujoco.mj_forward(m, d)
        self.q_cmd = q0.copy()
        self.max_cube_z = CUBE_SIZE / 2
        self.frames = []
        return self.observe()

    def move_cube(self, rng: np.random.Generator) -> np.ndarray:
        """Teleport the cube to a new random spot >= 8 cm from where it is (a 'disturbance')."""
        d = self.data
        old = d.xpos[self.cube][:2].copy()
        while True:
            xy = rng.uniform(CUBE_XY_RANGE[:, 0], CUBE_XY_RANGE[:, 1])
            if np.linalg.norm(xy - old) >= 0.08:
                break
        d.qpos[self.cube_qadr:self.cube_qadr + 7] = [*xy, CUBE_SIZE / 2, 1, 0, 0, 0]
        dof = self.model.joint("cube_free").dofadr[0]
        d.qvel[dof:dof + 6] = 0  # and stop it
        mujoco.mj_forward(self.model, d)
        return self.observe()

    def observe(self) -> np.ndarray:
        d = self.data
        return np.r_[d.site_xpos[self.tcp], 2 * d.qpos[self.finger_qadr],
                     d.xpos[self.cube], self.goal_xy].astype(np.float32)

    def step(self, action: np.ndarray) -> np.ndarray:
        """Robot side: hand target = current hand + (dx,dy,dz); IK -> joint targets -> 10 physics steps."""
        d = self.data
        delta = np.asarray(action[:3], dtype=float)
        n = np.linalg.norm(delta)
        if n > MAX_STEP:                    # safety limit, whatever the policy says
            delta *= MAX_STEP / n
        target = d.site_xpos[self.tcp] + delta
        self.q_cmd, _ = self.ik.solve(self.q_cmd, target, pp.DOWN)
        d.ctrl[:7] = self.q_cmd
        d.ctrl[7] = pp.OPEN if action[3] > 0 else pp.CLOSED
        for _ in range(DECIMATION):
            mujoco.mj_step(self.model, d)
            if self.renderer is not None and round(d.time / 0.002) % 17 == 0:  # ~30 fps
                self.renderer.update_scene(d, camera=self.cam)
                self.frames.append(self.renderer.render())
        self.max_cube_z = max(self.max_cube_z, d.xpos[self.cube][2])
        return self.observe()

    # ---- evaluation ----
    def outcome(self) -> str:
        """'success', or the reason for failure."""
        cube = self.data.xpos[self.cube]
        width = 2 * self.data.qpos[self.finger_qadr]
        if self.max_cube_z < CUBE_SIZE / 2 + 0.05:
            return "never lifted"
        if np.linalg.norm(cube[:2] - self.goal_xy) > 0.02 or abs(cube[2] - CUBE_SIZE / 2) > 0.005:
            return "not on goal"
        if width < CUBE_SIZE + 0.01:
            return "still holding"
        return "success"


# ===============================================================================================
# The expert ("teacher"): a hand-written policy. It is a pure function of the observation --
# no clock, no memory -- so a student network that sees the same 9 numbers CAN in principle copy it.
# (Demo 02's controller follows a clock, so a student without a clock could not learn its pauses.)
# ===============================================================================================
HOVER_Z, GRASP_Z, PLACE_Z = 0.20, 0.018, 0.025
# The finger pads span -7..+10 mm around the TCP. With the TCP at ~2 cm the pads grip the cube
# (centre at 2 cm) in the middle; with the TCP at 3 cm they grip only its top edge and it slips out.
GRASP_TRIGGER = 0.022  # close the gripper once the hand is this low
OPEN_CMD, CLOSE_CMD = 1.0, -1.0


def expert_policy(obs: np.ndarray) -> np.ndarray:
    tcp, width, cube, goal = obs[0:3], obs[3], obs[4:7], obs[7:9]
    in_hand = CUBE_SIZE - 0.01 < width < CUBE_SIZE + 0.0035 and np.linalg.norm(cube - tcp) < 0.025
    cube_to_goal = goal - cube[:2]  # how far the CUBE still is from the goal (x,y)
    on_goal = np.linalg.norm(cube_to_goal) < 0.015 and cube[2] < CUBE_SIZE / 2 + 0.004

    if in_hand:
        if np.linalg.norm(cube_to_goal) < 0.01:               # above the goal:
            target = np.r_[tcp[:2] + cube_to_goal, PLACE_Z]    #   lower it
            touching = cube[2] < CUBE_SIZE / 2 + 0.004 or tcp[2] < PLACE_Z + 0.004
            grip = OPEN_CMD if touching else CLOSE_CMD         #   and let go once it touches down
        elif tcp[2] < HOVER_Z - 0.03:                          # just grasped: lift straight up
            target, grip = np.r_[tcp[:2], HOVER_Z], CLOSE_CMD
        else:                                                  # carry it (cube, not hand, to the goal)
            target, grip = np.r_[tcp[:2] + cube_to_goal, HOVER_Z], CLOSE_CMD
    elif on_goal:                                              # cube delivered:
        if width < 0.07 and tcp[2] < PLACE_Z + 0.02:           #   finish opening
            target, grip = np.r_[cube[:2], PLACE_Z], OPEN_CMD
        else:                                                  #   then retreat upwards and wait
            target, grip = np.r_[tcp[:2], HOVER_Z], OPEN_CMD
    else:                                                      # cube on the table, not in hand: go get it
        hand_to_cube = cube[:2] - tcp[:2]
        if width < CUBE_SIZE - 0.01:                           # closed on nothing: open and back off
            target, grip = np.r_[tcp[:2], HOVER_Z], OPEN_CMD
        elif np.linalg.norm(hand_to_cube) > 0.012:             # not above the cube yet
            if tcp[2] < HOVER_Z - 0.04:                        #   low? rise first (don't sweep the cube)
                target = np.r_[tcp[:2], HOVER_Z]
            else:                                              #   fly above it
                target = np.r_[cube[:2], HOVER_Z]
            grip = OPEN_CMD
        elif width > CUBE_SIZE + 0.015 and tcp[2] > GRASP_TRIGGER:
            target, grip = np.r_[cube[:2], GRASP_Z], OPEN_CMD  # above it, open: descend
        else:
            target, grip = np.r_[cube[:2], GRASP_Z], CLOSE_CMD  # down: close the gripper

    delta = target - tcp
    n = np.linalg.norm(delta)
    if n > MAX_STEP:
        delta *= MAX_STEP / n
    return np.r_[delta, grip].astype(np.float32)


# ===============================================================================================
# Running whole episodes
# ===============================================================================================
_ENV = None  # one environment per process (MuJoCo objects can't be sent between processes)


def run_episode(policy, seed: int, action_noise: float = 0.0, render: bool = False,
                move_cube_at: float = None):
    """
    Run one 12 s episode. Returns the observations, the policy's actions, and the outcome.

    action_noise > 0 adds random pushes to the EXECUTED motion while recording the CLEAN action
    (the DART trick): the robot drifts a little off the perfect path and the data shows how the
    policy gets back. Without it, the student only ever sees perfect trajectories.

    move_cube_at = t: at time t the cube is teleported to another random spot (at least 8 cm away),
    as if someone moved it. Only a closed-loop policy (one that looks at the cube) can cope.
    """
    global _ENV
    if render:
        env = PickPlaceEnv(render=True)
    else:
        if _ENV is None:
            _ENV = PickPlaceEnv()
        env = _ENV
    rng = np.random.default_rng(seed)
    obs = env.reset(rng)
    obs_log, act_log = [], []
    for step in range(EPISODE_STEPS):
        if move_cube_at is not None and step == round(move_cube_at / CTRL_DT):
            obs = env.move_cube(rng)
        act = np.asarray(policy(obs), dtype=np.float32)
        obs_log.append(obs)
        act_log.append(act)
        executed = act.copy()
        if action_noise > 0:
            executed[:3] += rng.normal(0.0, action_noise, 3)
        obs = env.step(executed)
    return {"obs": np.array(obs_log), "act": np.array(act_log), "outcome": env.outcome(),
            "seed": seed, "frames": env.frames}


def save_video(path: str, clips, fps: int = 30):
    """clips = [(frames, caption), ...] -> one mp4 with the caption written on every frame."""
    import imageio
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=28)
    out = []
    for frames, caption in clips:
        for f in frames:
            img = Image.fromarray(f)
            ImageDraw.Draw(img).text((20, 15), caption, fill=(255, 255, 255), font=font,
                                     stroke_width=3, stroke_fill=(0, 0, 0))
            out.append(np.asarray(img))
    imageio.mimsave(path, out, fps=fps, codec="libx264", macro_block_size=1)
