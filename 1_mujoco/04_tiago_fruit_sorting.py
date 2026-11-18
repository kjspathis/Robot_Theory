"""
MuJoCo demo 04 -- TIAGo looks at a table, finds the fruit with its head camera, and sorts them
into two boxes: red/pink fruit into the light box, green ones into the dark box.

The scene is laid out like the reference photo (docs/img/tiago_table_reference.png); the robot's
head camera, in the pose of perceive(), sees the same view. See tiago_scene.py for the world.

The pipeline (the same one real mobile manipulators use, in miniature):
  1. PERCEIVE  head camera -> RGB + depth + segmentation -> 3-D position, size, colour per fruit
  2. DECIDE    colour -> which box; order the fruit front to back
  3. for each fruit:
       NAVIGATE  drive the base in front of it
       LOOK      point the head at it and measure it again from close by
       GRASP     choose a grasp the arm can reach (IK), approach, close the gripper, lift
       PLACE     drive to the box, reach over it with the gripper tilted, open
  4. CHECK     which fruit ended up in which box

Run:    source setup/env.sh && python 1_mujoco/04_tiago_fruit_sorting.py
        python 1_mujoco/04_tiago_fruit_sorting.py --only green          # just the green ones
        python 1_mujoco/04_tiago_fruit_sorting.py --only apple_2,peach_1  # chosen fruit
Output: outputs/mujoco/tiago/04_sorting.mp4                 overview + what TIAGo's camera sees
        outputs/mujoco/tiago/04_photo_vs_head_camera.png    the photo next to the simulated view
        outputs/mujoco/tiago/04_detections.png              what the robot detected
"""
import argparse
import os
import time

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import tiago_scene as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "outputs", "mujoco", "tiago"))
REFERENCE_PHOTO = os.path.normpath(os.path.join(HERE, "..", "docs", "img", "tiago_table_reference.png"))

ARM_JOINTS = ["torso_lift_joint"] + [f"arm_{i}_joint" for i in range(1, 8)]  # the IK chain: 8 DoF
ARM_ACTS = ["torso_lift_joint_position"] + [f"arm_position_{i}_position" for i in range(1, 8)]
TUCK = np.array([0.35, 0.20, -1.34, -0.20, 1.94, -1.57, 1.37, 0.0])  # torso up, arm folded (Menagerie "home")
FINGER_OPEN, FINGER_CLOSED = 0.045, 0.0      # per finger [m]: the gripper opens up to 9 cm

PERCEIVE_POSE = (S.TABLE_FRONT - 0.67, 0.0)   # base x, y while looking at the whole table (like the photo)
PERCEIVE_TILT = -0.625                        # head tilt [rad] for that view
WORK_X = S.TABLE_FRONT - 0.30                 # base x while manipulating (base edge 3 cm from the table)
CAMERA_SIZE = (640, 446)                      # head camera resolution, at the photo's aspect ratio
BOX_FOR_COLOUR = {"red": "light_box", "green": "dark_box"}

CTRL_DT, DECIMATION = 0.02, 10                # 50 Hz control, 500 Hz physics


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def quat_of(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


# ===============================================================================================
# Inverse kinematics for the torso + arm (8 joints), same method as demo 02 (damped least squares
# + null-space posture), with random restarts because TIAGo's arm has many local minima.
# ===============================================================================================
class ArmIK:
    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)   # a scratch copy: IK never touches the physics
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dadr = np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.lo = np.array([model.jnt_range[model.joint(j).id][0] for j in ARM_JOINTS])
        self.hi = np.array([model.jnt_range[model.joint(j).id][1] for j in ARM_JOINTS])
        self.base_adr = [model.joint(j).qposadr[0] for j in ("base_x", "base_y", "base_yaw")]
        self.site = model.site("tcp").id
        self.rng = np.random.default_rng(0)

    def fk(self, q, base):
        self.d.qpos[self.base_adr] = base
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, q, p_target, R_target, base, posture, free_yaw=False, iters=150, damping=0.05, null_gain=0.05):
        """
        free_yaw=False: reach the full pose (position + orientation R_target).
        free_yaw=True : only the approach axis (R_target's z column) must match; the gripper may turn
                        freely about it. Right for round fruit, where any finger direction works,
                        and it leaves the 8-joint chain much more room to find a solution.
        """
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        q_target = quat_of(R_target)
        a = R_target[:, 2]
        P = np.eye(3) - np.outer(a, a)                       # removes rotation about the approach axis
        q = q.copy()
        for _ in range(iters):
            p, R = self.fk(q, base)
            if free_yaw:
                rotvec = np.cross(R[:, 2], a)
            else:
                q_cur, q_err, conj, rotvec = quat_of(R), np.empty(4), np.empty(4), np.empty(3)
                mujoco.mju_negQuat(conj, q_cur)
                mujoco.mju_mulQuat(q_err, q_target, conj)
                mujoco.mju_quat2Vel(rotvec, q_err, 1.0)
            err = np.r_[p_target - p, rotvec]
            if np.linalg.norm(err) < 2e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.site)
            J = np.vstack([jacp, P @ jacr if free_yaw else jacr])[:, self.dadr]
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), err)
            N = np.eye(len(q)) - np.linalg.pinv(J) @ J           # exact null-space projector
            q = np.clip(q + dq + N @ (null_gain * (posture - q)), self.lo, self.hi)
        p, R = self.fk(q, base)
        if free_yaw:
            ang = np.degrees(np.arccos(np.clip(R[:, 2] @ a, -1, 1)))
        else:
            ang = np.degrees(np.arccos(np.clip((np.trace(R_target.T @ R) - 1) / 2, -1, 1)))
        return q, np.linalg.norm(p - p_target), ang

    def solve_best(self, p_target, R_target, base, q_near, free_yaw=False, restarts=60):
        """
        Try from q_near first, then from random configurations ("random restarts": a single DLS run
        from a far-away start succeeds only ~1 time in 5 for TIAGo's arm, because joint limits stop
        it). Keep the solution closest to q_near, so that the arm moves as little as possible.
        """
        best = None
        for k in range(restarts):
            q0 = q_near if k == 0 else self.rng.uniform(self.lo, self.hi)
            q, pos_err, ang_err = self.solve(q0, p_target, R_target, base, posture=q_near, free_yaw=free_yaw,
                                             null_gain=0.05 if k == 0 else 0.0)
            if pos_err < 0.003 and ang_err < 2.0:
                dist = np.linalg.norm(q - q_near)
                if best is None or dist < best[1]:
                    best = (q, dist)
                if k == 0 or dist < 1.0:
                    break
        return None if best is None else best[0]


def gripper_frame(approach, closing):
    """Rotation whose columns are the gripper's x, y (finger closing direction), z (approach) axes."""
    z = approach / np.linalg.norm(approach)
    y = closing - (closing @ z) * z
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


# ===============================================================================================
# Perception: TIAGo's head camera (an RGB-D camera, like the real robot's)
# ===============================================================================================
class HeadCamera:
    def __init__(self, model, fruit_names):
        w, h = CAMERA_SIZE
        self.m = model
        self.cam = model.camera("head_camera").id
        self.rgb = mujoco.Renderer(model, h, w)
        self.depth = mujoco.Renderer(model, h, w)
        self.depth.enable_depth_rendering()
        self.seg = mujoco.Renderer(model, h, w)
        self.seg.enable_segmentation_rendering()
        self.f = 0.5 * h / np.tan(np.radians(model.cam_fovy[self.cam]) / 2)   # focal length [px]
        self.fruit_of_geom = {g: model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)
                              if model.body(model.geom_bodyid[g]).name in fruit_names}

    def capture(self, data):
        out = []
        for r in (self.rgb, self.depth, self.seg):
            r.update_scene(data, camera=self.cam)
            out.append(r.render())
        return out  # rgb (H,W,3) uint8, depth (H,W) metres, seg (H,W,2) [object id, object type]

    def pixels_to_world(self, data, us, vs, depth):
        """Back-project pixels with their depth into 3-D world points (pinhole camera model)."""
        w, h = CAMERA_SIZE
        z = depth[vs, us]
        pc = np.stack([(us + 0.5 - w / 2) / self.f * z, -(vs + 0.5 - h / 2) / self.f * z, -z], axis=1)
        R = data.cam_xmat[self.cam].reshape(3, 3)
        return pc @ R.T + data.cam_xpos[self.cam]

    def detect(self, data):
        """
        Returns {fruit name: detection}. The segmentation image plays the role of an object detector
        (on a real robot: YOLO, Mask R-CNN, SAM, ...); everything else is measured from the depth image.
        """
        rgb, depth, seg = self.capture(data)
        geom_ids = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        found = {}
        for name in sorted(set(self.fruit_of_geom.values())):
            ids = [g for g, n in self.fruit_of_geom.items() if n == name]
            vs, us = np.nonzero(np.isin(geom_ids, ids))
            if len(us) < 40:
                continue                                       # not visible (or hardly)
            pts = self.pixels_to_world(data, us, vs, depth)
            top = np.percentile(pts[:, 2], 95)                 # robust: ignores a thin stem sticking up
            # The camera sees only the front of each fruit, but it sees the whole top "cap".
            # For a convex object lying on the table, that cap is right above the object's centre,
            # and its outline has the object's footprint shape (round, or long like an avocado).
            cap = pts[pts[:, 2] > top - 0.008][:, :2]
            centre_xy = cap.mean(0)
            evals, evecs = np.linalg.eigh(np.cov((cap - centre_xy).T))
            long_axis = evecs[:, 1]                            # PCA: direction of largest spread
            elongation = np.sqrt(evals[1] / max(evals[0], 1e-9))
            colour_rgb = rgb[vs, us].mean(0)
            colour = "green" if colour_rgb[1] > colour_rgb[0] else "red"
            found[name] = dict(xy=centre_xy, top=top, long_axis=long_axis, elongated=elongation > 1.3,
                               elongation=elongation,
                               colour=colour, rgb=colour_rgb, pixels=len(us),
                               bbox=(us.min(), vs.min(), us.max(), vs.max()))
        return found, rgb


# ===============================================================================================
# Video: overview camera + what the head camera sees, side by side
# ===============================================================================================
class Recorder:
    def __init__(self, model, speed=2.0, fps=30, enabled=True):
        self.enabled = enabled
        self.every = max(1, round(speed / (fps * model.opt.timestep)))
        self.fps = fps
        if enabled:
            self.over = mujoco.Renderer(model, 560, 800)
            self.head = mujoco.Renderer(model, 558, 800)
            self.font = ImageFont.load_default(size=22)
        self.frames, self.status, self.k = [], "", 0

    def tick(self, data):
        self.k += 1
        if not self.enabled or self.k % self.every:
            return
        self.over.update_scene(data, camera="overview")
        self.head.update_scene(data, camera="head_camera")
        a, b = self.over.render(), self.head.render()
        b = np.pad(b, ((0, 2), (0, 0), (0, 0)))
        img = Image.fromarray(np.concatenate([a, b], axis=1))
        draw = ImageDraw.Draw(img)
        for xy, text in (((12, 10), f"t = {data.time:5.1f} s   {self.status}"), ((812, 10), "TIAGo head camera")):
            draw.text(xy, text, fill=(255, 255, 255), font=self.font, stroke_width=3, stroke_fill=(0, 0, 0))
        self.frames.append(np.asarray(img))

    def save(self, path):
        if self.frames:
            imageio.mimsave(path, self.frames, fps=self.fps, codec="libx264", macro_block_size=1)


# ===============================================================================================
# The robot: low-level motions built on the position servos
# ===============================================================================================
class Tiago:
    def __init__(self, model, data, recorder):
        self.m, self.d, self.rec = model, data, recorder
        self.act = {model.actuator(i).name: i for i in range(model.nu)}
        self.arm_qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.ik = ArmIK(model)

    # ---- basic ----
    def ctrl(self, name, value):
        self.d.ctrl[self.act[name]] = value

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            self.rec.tick(self.d)

    def wait(self, seconds):
        self.step(round(seconds / self.m.opt.timestep))

    def base(self):
        return np.array([self.d.ctrl[self.act[a]] for a in ("base_x_position", "base_y_position", "base_yaw_position")])

    def arm_q(self):
        return np.array([self.d.ctrl[self.act[a]] for a in ARM_ACTS])  # the commanded configuration

    def _interpolate(self, names, start, goal, duration):
        n = max(1, round(duration / CTRL_DT))
        for k in range(1, n + 1):
            for name, v in zip(names, start + min_jerk(k / n) * (goal - start)):
                self.ctrl(name, v)
            self.step(DECIMATION)

    # ---- motions ----
    def move_base(self, x, y, yaw=0.0, speed=0.35):
        start = self.base()
        goal = np.array([x, y, yaw])
        duration = max(1.0, 1.9 * np.linalg.norm(goal[:2] - start[:2]) / speed)
        self._interpolate(["base_x_position", "base_y_position", "base_yaw_position"], start, goal, duration)

    def move_head(self, pan, tilt, duration=0.8):
        start = np.array([self.d.ctrl[self.act["head_1_joint_position"]], self.d.ctrl[self.act["head_2_joint_position"]]])
        self._interpolate(["head_1_joint_position", "head_2_joint_position"], start, np.array([pan, tilt]), duration)

    def look_at(self, point, duration=0.8):
        """Find head pan/tilt that put `point` in the image centre (a few Newton steps on a scratch copy)."""
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.d.qpos
        adr = [self.m.joint("head_1_joint").qposadr[0], self.m.joint("head_2_joint").qposadr[0]]
        cam = self.m.camera("head_camera").id

        def offset(pan_tilt):   # angles of the point away from the image centre (horizontal, vertical)
            d.qpos[adr] = pan_tilt
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_camlight(self.m, d)                  # camera poses are computed here
            v = d.cam_xmat[cam].reshape(3, 3).T @ (np.asarray(point) - d.cam_xpos[cam])
            return np.array([np.arctan2(v[0], -v[2]), np.arctan2(v[1], -v[2])])

        x = d.qpos[adr].copy()
        for _ in range(10):
            e = offset(x)
            J = np.column_stack([(offset(x + dx) - e) / 1e-4 for dx in np.eye(2) * 1e-4])  # numerical Jacobian
            x = np.clip(x - np.linalg.solve(J, e), [-1.3, -1.04], [1.3, 0.78])
        self.move_head(x[0], x[1], duration)

    def gripper(self, opening, seconds=0.7):
        self.ctrl("gripper_left_finger_position", opening)
        self.ctrl("gripper_right_finger_position", opening)
        self.wait(seconds)

    def move_arm_joints(self, q_goal, holding=False):
        """Joint-space move. Its duration follows from a joint speed limit, which is halved while
        carrying fruit: fast swings fling it out of the gripper (5 N per finger)."""
        q_goal = np.asarray(q_goal)
        v_max = 0.5 if holding else 1.0                      # rad/s (m/s for the torso)
        duration = max(1.0, 1.875 * np.abs(q_goal - self.arm_q()).max() / v_max)  # 1.875 = min-jerk peak/mean
        self._interpolate(ARM_ACTS, self.arm_q(), q_goal, duration)

    def move_arm_cartesian(self, p_goal, R_goal, duration=1.0):
        """Straight-line TCP motion: IK at every control step, warm-started from the previous one."""
        base, q = self.base(), self.arm_q()
        p_start, _ = self.ik.fk(q, base)
        n = max(1, round(duration / CTRL_DT))
        for k in range(1, n + 1):
            p = p_start + min_jerk(k / n) * (p_goal - p_start)
            q, _, _ = self.ik.solve(q, p, R_goal, base, posture=q, iters=30)
            for name, v in zip(ARM_ACTS, q):
                self.ctrl(name, v)
            self.step(DECIMATION)

    def tcp(self):
        return self.d.site_xpos[self.m.site("tcp").id].copy()


# ===============================================================================================
# Skills: grasp planning, pick, place
# ===============================================================================================
PAD_CORNERS = np.array([[sx * 0.0275, sy * 0.049, z] for sx in (-1, 1) for sy in (-1, 1)
                        for z in (-0.0675, 0.0275)])  # finger-pad extent in the TCP frame


def grasp_candidates(det, base):
    """
    Grasp candidates, best first: top-down, then tilted away from the robot (reaches further).
    Round fruit: any finger direction works (free_yaw). Elongated fruit (avocado, 9.2 cm long,
    more than the 9 cm gripper): the fingers must close across the short axis, in either of
    the two symmetric ways.
    """
    radial = det["xy"] - np.asarray(base[:2])
    radial /= np.linalg.norm(radial)
    for tilt in (0, 20, 35, 50):
        t = np.radians(tilt)
        if det["elongated"]:
            h = det["long_axis"] * np.sign(det["long_axis"] @ radial or 1.0)   # tilt along the long axis
            for sign in (1, -1):
                closing = sign * np.r_[-h[1], h[0], 0.0]
                yield tilt, gripper_frame(np.r_[np.sin(t) * h, -np.cos(t)], closing), False
        else:
            yield tilt, gripper_frame(np.r_[np.sin(t) * radial, -np.cos(t)], np.r_[-radial[1], radial[0], 0]), True


def grasp_point(det, R):
    """The fruit's middle height, but with the lowest finger-pad corner 8 mm above the table."""
    z = (det["top"] + S.TABLE_HEIGHT) / 2
    lowest = (PAD_CORNERS @ R.T)[:, 2].min()
    return np.r_[det["xy"], max(z, S.TABLE_HEIGHT + 0.008 - lowest)]


def pick(robot, name, det, log):
    base = robot.base()
    for tilt, R, free_yaw in grasp_candidates(det, base):
        p_pre = grasp_point(det, R) - 0.12 * R[:, 2]                  # 12 cm back along the approach
        q_pre = robot.ik.solve_best(p_pre, R, base, robot.arm_q(), free_yaw=free_yaw)
        if q_pre is None:
            continue
        _, R = robot.ik.fk(q_pre, base)                                # the orientation IK chose
        p_grasp = grasp_point(det, R)
        p_pre = p_grasp - 0.12 * R[:, 2]
        q_pre, e1, _ = robot.ik.solve(q_pre, p_pre, R, base, posture=q_pre)
        q_grasp, e2, _ = robot.ik.solve(q_pre, p_grasp, R, base, posture=q_pre)
        if max(e1, e2) > 0.003:
            continue
        log(f"grasping {name} (gripper tilted {tilt} deg)")
        robot.gripper(FINGER_OPEN, 0.1)
        robot.move_arm_joints(q_pre)
        robot.move_arm_cartesian(p_grasp, R, 1.0)
        robot.gripper(FINGER_CLOSED, 0.8)
        robot.move_arm_cartesian(p_grasp + [0, 0, 0.15], R, 1.0)
        return True
    log(f"no reachable grasp for {name}")
    return False


def place(robot, box_name, log):
    bx, by, _ = S.BOXES[box_name]
    base = robot.base()
    p_drop = np.array([bx - 0.03, by, S.TABLE_HEIGHT + S.BOX_HEIGHT + 0.09])
    for tilt in (35, 50, 20):
        t = np.radians(tilt)
        R = gripper_frame(np.array([np.sin(t), 0, -np.cos(t)]), np.array([0, 1.0, 0]))
        q = robot.ik.solve_best(p_drop, R, base, robot.arm_q(), free_yaw=True)
        if q is not None:
            robot.move_arm_joints(q, holding=True)
            robot.gripper(FINGER_OPEN, 0.8)
            return True
    log(f"cannot reach over {box_name}")
    return False


# ===============================================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="all",
                        help="'all', 'red', 'green', or fruit names, e.g. apple_2,peach_1")
    parser.add_argument("--speed", type=float, default=3.0, help="video playback speed")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t_wall = time.time()

    model = S.build(render_size=(1280, 892))
    data = mujoco.MjData(model)
    rec = Recorder(model, speed=args.speed, enabled=not args.no_video)
    robot = Tiago(model, data, rec)
    fruit_names = [f[0] for f in S.FRUITS]
    camera = HeadCamera(model, fruit_names)

    def log(msg):
        rec.status = msg
        print(f"  t={data.time:6.1f}s  {msg}")

    # ---- start: in front of the table, torso up, arm folded, head looking at the table ----
    start = {"base_x": PERCEIVE_POSE[0], "base_y": PERCEIVE_POSE[1], "head_2_joint": PERCEIVE_TILT,
             "gripper_left_finger_joint": FINGER_OPEN, "gripper_right_finger_joint": FINGER_OPEN}
    start.update(dict(zip(ARM_JOINTS, TUCK)))
    for j, v in start.items():
        data.qpos[model.joint(j).qposadr[0]] = v
    for a, v in (("base_x_position", PERCEIVE_POSE[0]), ("base_y_position", PERCEIVE_POSE[1]),
                 ("head_2_joint_position", PERCEIVE_TILT), ("gripper_left_finger_position", FINGER_OPEN),
                 ("gripper_right_finger_position", FINGER_OPEN), *zip(ARM_ACTS, TUCK)):
        robot.ctrl(a, v)
    mujoco.mj_forward(model, data)
    log("looking at the table")
    robot.wait(1.0)

    # ---- 1. PERCEIVE ----
    detections, view = camera.detect(data)
    hi_res = mujoco.Renderer(model, 892, 1280)
    hi_res.update_scene(data, camera="head_camera")
    head_view = hi_res.render()
    save_perception_images(detections, view, head_view, data, model)
    print(f"\nDetected {len(detections)} fruit:")
    print(f"  {'fruit':10s} {'colour':6s} {'-> box':10s} {'estimated x, y [m]':>20s} {'error [cm]':>10s}")
    for name, det in detections.items():
        true_xy = data.xpos[model.body(name).id][:2]
        err = np.linalg.norm(det["xy"] - true_xy) * 100
        print(f"  {name:10s} {det['colour']:6s} {BOX_FOR_COLOUR[det['colour']]:10s} "
              f"{det['xy'][0]:9.3f}, {det['xy'][1]:7.3f} {err:10.1f}")

    # ---- 2. DECIDE: what to pick, where it goes, in which order ----
    if args.only == "all":
        chosen = list(detections)
    elif args.only in ("red", "green"):
        chosen = [n for n, d in detections.items() if d["colour"] == args.only]
    else:
        chosen = [n for n in args.only.split(",") if n in detections]
    chosen.sort(key=lambda n: detections[n]["xy"][0])          # front to back: keep the path clear
    plan = ", ".join(f"{n} -> {BOX_FOR_COLOUR[detections[n]['colour']]}" for n in chosen)
    print(f"\nPlan: {plan}\n")

    # ---- 3. ACT ----
    # The pose in which fruit is carried: hand 42 cm in front of the robot, 1.10 m high (above the
    # boxes). Unfold the arm into it BEFORE approaching: folded, TIAGo's elbow sticks out low in front
    # and would hit the table edge.
    log("unfolding the arm")
    carry = robot.ik.solve_best(np.array([PERCEIVE_POSE[0] + 0.42, 0.0, 1.10]),
                                gripper_frame(np.array([np.sin(0.35), 0, -np.cos(0.35)]), np.array([0, 1.0, 0])),
                                robot.base(), TUCK, free_yaw=True)
    assert carry is not None, "no IK solution for the carry pose"
    robot.move_arm_joints(carry)
    log("driving to the table")
    robot.move_base(WORK_X, 0.0)
    for name in chosen:
        det = detections[name]
        box = BOX_FOR_COLOUR[det["colour"]]
        log(f"going to {name}")
        robot.move_base(WORK_X, float(np.clip(det["xy"][1], -0.5, 0.5)))
        robot.look_at([det["xy"][0], det["xy"][1], S.TABLE_HEIGHT])
        closer, _ = camera.detect(data)                         # measure again, from close by
        if name in closer:
            det = closer[name]
        log(f"picking {name}")
        if not pick(robot, name, det, log):
            robot.move_arm_joints(carry)
            continue
        robot.move_arm_joints(carry, holding=True)
        log(f"carrying {name} to the {box.replace('_', ' ')}")
        robot.move_base(WORK_X, S.BOXES[box][1])
        robot.look_at([S.BOXES[box][0], S.BOXES[box][1], S.TABLE_HEIGHT + S.BOX_HEIGHT])
        log(f"dropping {name} into the {box.replace('_', ' ')}")
        place(robot, box, log)
        robot.move_arm_joints(carry)

    # ---- 4. CHECK ----
    log("done")
    robot.move_base(*PERCEIVE_POSE)
    robot.move_arm_joints(TUCK)
    robot.move_head(0.0, PERCEIVE_TILT)
    robot.wait(1.0)
    print("\nResult:")
    ok = 0
    for name in fruit_names:
        p = data.xpos[model.body(name).id]
        where = "table" if p[2] > S.TABLE_HEIGHT - 0.01 and p[2] < S.TABLE_HEIGHT + 0.06 else "?"
        for box, (bx, by, _) in S.BOXES.items():
            if abs(p[0] - bx) < S.BOX_SIZE / 2 and abs(p[1] - by) < S.BOX_SIZE / 2 and p[2] < S.TABLE_HEIGHT + S.BOX_HEIGHT:
                where = box
        wanted = BOX_FOR_COLOUR[detections[name]["colour"]] if name in chosen else "table"
        ok += where == wanted
        print(f"  {name:10s} is in: {where:10s} (wanted: {wanted:10s}) {'OK' if where == wanted else 'WRONG'}")
    print(f"\n{ok}/{len(fruit_names)} fruit where they should be. "
          f"Simulated {data.time:.0f} s in {time.time() - t_wall:.0f} s.")
    if not args.no_video:
        path = os.path.join(OUT_DIR, "04_sorting.mp4")
        rec.save(path)
        print(f"Saved {path}")


def save_perception_images(detections, view, head_view, data, model):
    """The photo next to the simulated head camera, and the detections drawn on the camera image."""
    font = ImageFont.load_default(size=15)
    img = Image.fromarray(view.copy())
    draw = ImageDraw.Draw(img)
    for name, det in detections.items():
        u0, v0, u1, v1 = det["bbox"]
        colour = (40, 220, 40) if det["colour"] == "green" else (255, 60, 60)
        draw.rectangle([u0 - 2, v0 - 2, u1 + 2, v1 + 2], outline=colour, width=2)
        draw.text((u0, v0 - 34), f"{name}\n{det['colour']} -> {BOX_FOR_COLOUR[det['colour']].split('_')[0]}",
                  fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    img.save(os.path.join(OUT_DIR, "04_detections.png"))
    if os.path.exists(REFERENCE_PHOTO):
        photo = Image.open(REFERENCE_PHOTO).convert("RGB").resize((head_view.shape[1], head_view.shape[0]))
        both = np.concatenate([np.asarray(photo), head_view], axis=1)
        Image.fromarray(both).save(os.path.join(OUT_DIR, "04_photo_vs_head_camera.png"))


if __name__ == "__main__":
    main()
