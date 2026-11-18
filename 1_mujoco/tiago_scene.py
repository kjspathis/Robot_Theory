"""
The world of demo 04: PAL Robotics' TIAGo in front of a table with fruit and two boxes,
laid out like the reference photo (docs/img/tiago_table_reference.png).

Everything is built in Python with MjSpec (as in demo 02):
  * the robot: MuJoCo Menagerie's TIAGo (from PAL's official URDF), with three changes, see build();
  * a 1.30 x 0.72 m white table with an orange edge, two open storage boxes in the back corners,
    eight fruits (2 green peppers, 2 avocados, 2 apples, 2 peaches) made of simple shapes;
  * the room: carpet floor, a white cabinet and a bin in the background, office-like lighting.

World frame: x points from the robot towards the table, y to the robot's left, z up.
"""
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MENAGERIE = os.environ.get("MENAGERIE_DIR", os.path.join(HERE, "..", ".sim_tools", "mujoco_menagerie"))
TIAGO_XML = os.path.join(MENAGERIE, "pal_tiago", "tiago_position.xml")

# ---- Table ------------------------------------------------------------------------------------
TABLE_CENTER = np.array([1.01, 0.0])
TABLE_DEPTH, TABLE_WIDTH, TABLE_HEIGHT = 0.72, 1.30, 0.72      # x, y, top surface z [m]
TABLE_FRONT = TABLE_CENTER[0] - TABLE_DEPTH / 2                # x of the edge facing the robot

# ---- Boxes (open on top), in the back corners like the photo -----------------------------------
BOX_SIZE, BOX_HEIGHT, BOX_WALL = 0.32, 0.30, 0.006
BOXES = {   # name: (centre x, centre y, colour)
    "light_box": (TABLE_FRONT + TABLE_DEPTH - BOX_SIZE / 2 - 0.005, +(TABLE_WIDTH / 2 - BOX_SIZE / 2 - 0.005),
                  [0.84, 0.82, 0.76, 1]),
    "dark_box": (TABLE_FRONT + TABLE_DEPTH - BOX_SIZE / 2 - 0.005, -(TABLE_WIDTH / 2 - BOX_SIZE / 2 - 0.005),
                 [0.16, 0.18, 0.24, 1]),
}

# ---- Fruit: (name, kind, distance from the front edge, y, yaw [deg]) ---------------------------
# Positions were reconstructed from the reference photo: each fruit's pixel was back-projected
# through TIAGo's head camera (standing at PERCEIVE_POSE of demo 04) onto the table plane.
FRUITS = [
    ("pepper_1", "pepper", 0.60, +0.14, 10),
    ("pepper_2", "pepper", 0.62, -0.14, -15),
    ("avocado_1", "avocado", 0.40, -0.01, 15),
    ("avocado_2", "avocado", 0.25, +0.125, -50),
    ("apple_1", "apple", 0.28, -0.15, 0),
    ("apple_2", "apple", 0.14, +0.01, 0),
    ("peach_1", "peach", 0.25, +0.30, 0),
    ("peach_2", "peach", 0.26, -0.33, 0),
]
FRUIT_MASS = {"apple": 0.15, "peach": 0.13, "avocado": 0.17, "pepper": 0.12}

# Geoms added to a spec inherit its top-level default class, and TIAGo's sets contype=0, mass=0,
# type=mesh (fine for robot visuals, wrong for a table). So everything we add uses our own class.
_D = [None]


def _rgba(r, g, b):
    return [r, g, b, 1.0]


def lookat_quat(pos, target):
    """Quaternion of a MuJoCo camera at `pos` looking at `target` (cameras look along their -z axis)."""
    fwd = np.asarray(target, float) - np.asarray(pos, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.column_stack([right, up, -fwd]).flatten())
    return q


def _add_fruit(spec, name, kind, xy, yaw_deg):
    """A fruit = one free body made of a few primitive shapes (spheres, ellipsoids, cylinders)."""
    G = mujoco.mjtGeom
    body = spec.worldbody.add_body()
    body.name = name
    body.add_freejoint().name = name + "_free"
    yaw = np.radians(yaw_deg)
    body.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def part(gtype, size, pos, mat, quat=(1, 0, 0, 0), collide=True):
        g = body.add_geom(default=_D[0])
        g.type, g.size, g.pos, g.quat, g.material = gtype, list(size) + [0] * (3 - len(size)), pos, quat, mat
        g.condim = 6                      # sliding + torsional + rolling friction: round fruit don't roll away
        g.friction = [1.2, 0.01, 0.002]
        if not collide:
            g.contype = g.conaffinity = 0
            g.mass = 0
        return g

    if kind == "apple":                   # slightly flattened red sphere with a stem
        h = 0.035
        part(G.mjGEOM_ELLIPSOID, [0.037, 0.037, h], [0, 0, h], "apple")
        part(G.mjGEOM_CYLINDER, [0.003, 0.008], [0, 0, 2 * h + 0.004], "stem", collide=False)
    elif kind == "peach":
        h = 0.035
        part(G.mjGEOM_ELLIPSOID, [0.036, 0.036, h], [0, 0, h], "peach")
        part(G.mjGEOM_ELLIPSOID, [0.020, 0.030, 0.026], [0.018, 0, h + 0.004], "peach_blush", collide=False)
    elif kind == "avocado":               # elongated, lying on its side: grasp it across the short axis
        h = 0.030
        part(G.mjGEOM_ELLIPSOID, [0.046, 0.031, h], [0, 0, h], "avocado")
    elif kind == "pepper":                # blocky body with four lobes and a stem
        h = 0.036
        part(G.mjGEOM_CYLINDER, [0.031, h], [0, 0, h], "pepper")
        for sx in (-1, 1):
            for sy in (-1, 1):
                part(G.mjGEOM_CAPSULE, [0.021, h - 0.018], [0.016 * sx, 0.016 * sy, h], "pepper")
        part(G.mjGEOM_CYLINDER, [0.007, 0.007], [0, 0, 2 * h + 0.005], "pepper_stem", collide=False)
    body.pos = [xy[0], xy[1], TABLE_HEIGHT + 0.001]
    # mass: spread over the colliding parts
    colliding = [g for g in body.geoms if g.contype]
    for g in colliding:
        g.mass = FRUIT_MASS[kind] / len(colliding)
    return body


def _add_box(spec, name, cx, cy, rgba):
    """An open storage box: a floor and four thin walls, plus a metal handle on the front."""
    G = mujoco.mjtGeom
    body = spec.worldbody.add_body()
    body.name = name
    body.pos = [cx, cy, TABLE_HEIGHT]
    s, w, H = BOX_SIZE / 2, BOX_WALL / 2, BOX_HEIGHT
    mat = name + "_fabric"
    spec.add_material(name=mat, rgba=rgba, specular=0.05, shininess=0.0)
    for size, pos in (([s, s, w], [0, 0, w]),                       # floor
                      ([w, s, H / 2], [s - w, 0, H / 2]),           # back wall
                      ([w, s, H / 2], [-s + w, 0, H / 2]),          # front wall (faces the robot)
                      ([s, w, H / 2], [0, s - w, H / 2]),           # left wall
                      ([s, w, H / 2], [0, -s + w, H / 2])):         # right wall
        g = body.add_geom(default=_D[0])
        g.type, g.size, g.pos, g.material = G.mjGEOM_BOX, size, pos, mat
    for size, pos, m in (([0.003, 0.045, 0.014], [-s - 0.002, 0, 0.20], "metal"),
                         ([0.002, 0.034, 0.007], [-s - 0.0045, 0, 0.20], "handle_hole")):
        g = body.add_geom(default=_D[0])
        g.type, g.size, g.pos, g.material = G.mjGEOM_BOX, size, pos, m
        g.contype = g.conaffinity = 0
    return body


def build(fruits=FRUITS, render_size=(1280, 960)) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(TIAGO_XML)
    _D[0] = spec.add_default("scene", spec.default)
    _D[0].geom.contype, _D[0].geom.conaffinity, _D[0].geom.group = 1, 1, 0
    _D[0].geom.type = mujoco.mjtGeom.mjGEOM_BOX
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC  # elliptic friction cones + high impratio:
    spec.option.impratio = 10                          # MuJoCo's recommended setting for grasping
    spec.visual.global_.offwidth, spec.visual.global_.offheight = render_size
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.38, 0.39, 0.42]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.26]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    spec.stat.extent = 2.0

    # ---------------- robot: three changes to the Menagerie TIAGo ----------------
    # 1) Base: the free joint + wheels become a planar joint (x, y, yaw) driven by position servos.
    #    The real TIAGo drives with two wheels and a navigation stack; here we command the base pose
    #    directly (a common simplification for manipulation demos).
    spec.delete(spec.joint("reference"))
    for j in [j for j in spec.joints if j.name.startswith(("wheel_", "caster_"))]:
        spec.delete(j)                                 # wheels and casters become rigid
    for a in ("wheel_left_joint_vel", "wheel_right_joint_vel"):
        spec.delete(spec.actuator(a))
    spec.delete(spec.key("home"))
    base = spec.body("base_link")
    base.pos = [0, 0, 0.005]
    for name, jtype, axis in (("base_x", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]),
                              ("base_y", mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
                              ("base_yaw", mujoco.mjtJoint.mjJNT_HINGE, [0, 0, 1])):
        j = base.add_joint()
        j.name, j.type, j.axis = name, jtype, axis
        j.damping = [50.0, 0, 0]  # (MuJoCo 4: [linear damping, 2 higher-order terms])
        a = spec.add_actuator()
        a.name, a.target = name + "_position", name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        kp = 20000.0 if jtype == mujoco.mjtJoint.mjJNT_SLIDE else 3000.0
        a.set_to_position(kp=kp, dampratio=1.0)
        a.ctrlrange = [-10, 10] if jtype == mujoco.mjtJoint.mjJNT_SLIDE else [-np.pi, np.pi]
    for b in spec.bodies:                              # the base never touches anything
        if b.name.startswith(("base_link", "wheel_", "caster_")):
            for g in b.geoms:
                g.contype = g.conaffinity = 0
    # 2) Gravity compensation on everything above the base (TIAGo's controllers do this too).
    for b in spec.bodies:
        if b.name.startswith(("torso_", "head_", "arm_", "gripper_")):
            b.gravcomp = 1.0
    # 3) Finger pads: the finger meshes are L-shaped, and MuJoCo collides meshes by their CONVEX
    #    HULL, which would fill the space between the fingers. So the meshes become visual only and
    #    each finger gets a box exactly where its pad is (as Menagerie does for the Panda fingertips).
    for side, sx in (("left", -1), ("right", +1)):
        finger = spec.body(f"gripper_{side}_finger_link")
        for g in finger.geoms:
            g.contype = g.conaffinity = 0
        pad = finger.add_geom(default=_D[0])
        pad.name = f"{side}_pad"
        pad.type, pad.size = mujoco.mjtGeom.mjGEOM_BOX, [0.0041, 0.0275, 0.0475]
        pad.pos = [sx * 0.0041, sx * 0.0025, -0.1712]
        pad.friction = [1.5, 0.02, 0.002]
        pad.condim = 6
        pad.rgba = [0, 0, 0, 0]                        # invisible (the mesh is drawn instead)
        pad.contype = pad.conaffinity = 1
    # The tool centre point: between the finger pads, 2.75 cm from the fingertips.
    tcp = spec.body("arm_7_link").add_site()
    tcp.name, tcp.pos, tcp.size, tcp.rgba = "tcp", [0, 0, 0.27], [0.005, 0, 0], [0, 1, 0, 0]

    # ---------------- materials ----------------
    tex = spec.add_texture(name="carpet", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, width=512, height=512,
                           rgb1=[0.44, 0.50, 0.58], rgb2=[0.44, 0.50, 0.58],
                           mark=mujoco.mjtMark.mjMARK_RANDOM, markrgb=[0.36, 0.42, 0.50], random=0.25)
    floor_mat = spec.add_material(name="carpet", texrepeat=[6, 6], texuniform=True, specular=0.0)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    for name, rgba, spec_, shine in (("table_top", _rgba(0.86, 0.86, 0.86), 0.2, 0.3),
                                     ("table_edge", _rgba(0.86, 0.56, 0.30), 0.2, 0.3),
                                     ("table_leg", _rgba(0.25, 0.26, 0.28), 0.5, 0.5),
                                     ("metal", _rgba(0.78, 0.78, 0.80), 0.8, 0.8),
                                     ("handle_hole", _rgba(0.10, 0.10, 0.10), 0.0, 0.0),
                                     ("cabinet", _rgba(0.92, 0.92, 0.91), 0.1, 0.2),
                                     ("bin", _rgba(0.08, 0.08, 0.09), 0.3, 0.3),
                                     ("apple", _rgba(0.58, 0.04, 0.09), 0.6, 0.7),
                                     ("stem", _rgba(0.30, 0.20, 0.10), 0.1, 0.1),
                                     ("peach", _rgba(0.95, 0.62, 0.52), 0.2, 0.2),
                                     ("peach_blush", _rgba(0.90, 0.45, 0.55), 0.2, 0.2),
                                     ("avocado", _rgba(0.12, 0.21, 0.14), 0.4, 0.5),
                                     ("pepper", _rgba(0.16, 0.40, 0.11), 0.7, 0.8),
                                     ("pepper_stem", _rgba(0.22, 0.32, 0.12), 0.2, 0.2),
                                     ("sticker", _rgba(0.97, 0.97, 0.97), 0.0, 0.0)):
        spec.add_material(name=name, rgba=rgba, specular=spec_, shininess=shine)

    # ---------------- room ----------------
    G = mujoco.mjtGeom
    wb = spec.worldbody
    floor = wb.add_geom(default=_D[0], name="floor", type=G.mjGEOM_PLANE, size=[0, 0, 0.05], material="carpet")
    floor.condim = 3
    light = wb.add_light(name="ceiling_1", pos=[0.4, 0.6, 3.0], dir=[0.25, -0.15, -1], castshadow=True)
    light.diffuse, light.specular = [0.45, 0.45, 0.47], [0.1, 0.1, 0.1]
    light = wb.add_light(name="ceiling_2", pos=[1.6, -0.8, 3.0], dir=[-0.3, 0.2, -1], castshadow=False)
    light.diffuse, light.specular = [0.35, 0.35, 0.35], [0.05, 0.05, 0.05]
    # white cabinet and a dark bin in the background
    wb.add_geom(default=_D[0], type=G.mjGEOM_BOX, size=[0.20, 0.33, 0.38], pos=[TABLE_FRONT + TABLE_DEPTH + 1.15, -0.05, 0.39],
                material="cabinet")
    for sy in (-1, 1):
        wb.add_geom(default=_D[0], type=G.mjGEOM_BOX, size=[0.012, 0.012, 0.006],
                    pos=[TABLE_FRONT + TABLE_DEPTH + 0.94, -0.05 + sy * 0.29, 0.006], material="bin")
    wb.add_geom(default=_D[0], type=G.mjGEOM_CYLINDER, size=[0.15, 0.17, 0], pos=[TABLE_FRONT + TABLE_DEPTH + 1.15, -0.70, 0.17],
                material="bin")

    # ---------------- table ----------------
    table = wb.add_body(name="table", pos=[TABLE_CENTER[0], TABLE_CENTER[1], 0])
    hx, hy = TABLE_DEPTH / 2, TABLE_WIDTH / 2
    table.add_geom(default=_D[0], name="table_top", type=G.mjGEOM_BOX, size=[hx, hy, 0.014],
                   pos=[0, 0, TABLE_HEIGHT - 0.014], material="table_top")
    edge = 0.004  # the orange edge band, as in the photo
    for size, pos in (([edge, hy + edge, 0.014], [-hx - edge, 0, TABLE_HEIGHT - 0.014]),
                      ([edge, hy + edge, 0.014], [hx + edge, 0, TABLE_HEIGHT - 0.014]),
                      ([hx, edge, 0.014], [0, hy + edge, TABLE_HEIGHT - 0.014]),
                      ([hx, edge, 0.014], [0, -hy - edge, TABLE_HEIGHT - 0.014])):
        g = table.add_geom(default=_D[0], type=G.mjGEOM_BOX, size=size, pos=pos, material="table_edge")
        g.contype = g.conaffinity = 0
    for sx in (-1, 1):
        for sy in (-1, 1):
            table.add_geom(default=_D[0], type=G.mjGEOM_BOX, size=[0.02, 0.02, (TABLE_HEIGHT - 0.028) / 2],
                           pos=[sx * (hx - 0.05), sy * (hy - 0.05), (TABLE_HEIGHT - 0.028) / 2], material="table_leg")
    table.add_geom(default=_D[0], type=G.mjGEOM_BOX, size=[0.012, hy - 0.05, 0.03], pos=[-hx + 0.05, 0, TABLE_HEIGHT - 0.06],
                   material="table_leg")

    for name, (cx, cy, rgba) in BOXES.items():
        _add_box(spec, name, cx, cy, rgba)
    for name, kind, depth, y, yaw in fruits:
        _add_fruit(spec, name, kind, (TABLE_FRONT + depth, y), yaw)
        if name == "avocado_1":  # the paper label under it in the photo
            s = wb.add_geom(default=_D[0], type=G.mjGEOM_BOX, size=[0.03, 0.022, 0.0005],
                            pos=[TABLE_FRONT + depth - 0.035, y - 0.02, TABLE_HEIGHT + 0.0005],
                            quat=[np.cos(0.6), 0, 0, np.sin(0.6)], material="sticker")
            s.contype = s.conaffinity = 0

    # ---------------- cameras for the videos ----------------
    for name, pos, target, fovy in (("overview", [-0.35, -1.45, 2.25], [0.85, 0.05, 0.70], 45),):
        cam = wb.add_camera(name=name, pos=pos, fovy=fovy)
        cam.quat = lookat_quat(pos, target)
    return spec.compile()


if __name__ == "__main__":
    m = build()
    print(f"nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody}")
    print("actuators:", [m.actuator(i).name for i in range(m.nu)])
