# 1. MuJoCo

**What it is:** MuJoCo ("Multi-Joint dynamics with Contact") is a physics engine originally written for
robotics and biomechanics research, now open source and maintained by Google DeepMind. It is
a C library with official Python bindings (`pip install mujoco`). It is known for:

* accurate, fast **contact dynamics** on the CPU (convex optimisation-based soft contacts);
* a clean, readable model format (**MJCF**);
* being the reference engine of most RL benchmarks (dm_control, Gymnasium's MuJoCo tasks) and of
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), a curated library of robot models.

Installed here: **mujoco 4.0.1** in the `robosim` conda env.

---

## Run it

```bash
cd /gpu-data3/kspathis/Robot_Theory
source setup/env.sh                              # conda env + EGL + caches
python 1_mujoco/01_hello_mujoco.py               # ~3 s
python 1_mujoco/02_panda_pick_place.py           # ~2 s
```

Outputs (open them in VS Code: the `.mp4` and `.png` files preview directly):

| file | what you see |
|---|---|
| `outputs/mujoco/01_hello.mp4` | box falls and settles, pendulum swings, then a PD controller lifts it |
| `outputs/mujoco/01_hello.png` | box height vs. analytic free fall · pendulum angle · motor torque |
| `outputs/mujoco/02_pick_place.mp4` | Panda picks the red cube and places it on the green marker |
| `outputs/mujoco/02_pick_place.png` | TCP target vs. actual · tracking error · cube height and gripper opening |

Expected terminal output for the pick-and-place:

```
Cube lifted by 22.0 cm, final position [0.451 0.247 0.02 ], 0.4 cm from the goal
TCP tracking error: mean 13.9 mm, max 34.8 mm (IK residual max 1.70 mm)
SUCCESS
```

**Interactive viewer.** `python 1_mujoco/02_panda_pick_place.py --viewer` opens MuJoCo's GUI
(`mujoco.viewer.launch_passive`). It needs a display, so it won't work on this server over plain SSH or
VS Code. On your own laptop (`pip install mujoco`, copy the folder) it works out of the box, and
`python -m mujoco.viewer --mjcf=path/to/scene.xml` lets you drag bodies around with the mouse.

---

## Demo 1 walkthrough: `01_hello_mujoco.py`

1. **MJCF**. The whole world is the XML string at the top. The tags you'll use most:
   * `<option timestep=... gravity=...>` sets global physics settings;
   * `<worldbody>` is the root of the kinematic tree; a `<geom>` placed directly in it is static (the floor);
   * `<body>` is a rigid body. It moves only if it has a joint: `<freejoint/>` (6 DoF) or
     `<joint type="hinge|slide|ball">`;
   * `<geom>` sets shape, mass and collision; `<site>` is a massless reference point;
   * `<actuator>` turns `data.ctrl[i]` into force: `<motor>` (torque), `<position>` (servo), `<general>`;
   * `<sensor>` produces readings in `data.sensordata`.
2. **`MjModel` / `MjData`**. `model = mujoco.MjModel.from_xml_string(xml)` compiles the model,
   and `data = mujoco.MjData(model)` holds the state. Named access is the convenient way in:
   `model.joint("hinge").qposadr`, `data.sensor("box_pos").data`, `model.body("cube").id`.
3. **`mj_forward`** computes everything derived from the state without advancing time. Call it
   after you set `qpos` by hand.
4. **The loop**: write `data.ctrl` → `mujoco.mj_step(model, data)` → read `data.qpos`, `data.sensor(...)`.
   The PD controller is two lines of our own code here. MuJoCo also has built-in `<position>` servos,
   which demo 2 uses.
5. **Rendering**: `mujoco.Renderer(model, h, w)`, then `renderer.update_scene(data, camera)` and `renderer.render()`,
   which returns an RGB `numpy` array. A free camera is set via `MjvCamera` (lookat, distance, azimuth, elevation).

**Things to try**
* Add gravity compensation: `data.ctrl[0] = kp*(target-q) - kd*qd + data.qfrc_bias[hinge_vadr]`.
  The pendulum should reach exactly 90°.
* Raise `timestep` to 0.05 and watch the contact go wrong.
* Change the box `<geom>` to `type="sphere" size="0.1"` and give the floor a slope: a sphere rolls, a box slides.

## Demo 2 walkthrough: `02_panda_pick_place.py`

1. **`build_model()` with `MjSpec`**. Load Menagerie's `scene.xml` (robot + floor + lights) and
   *edit it in Python*: add a `tcp` site between the fingers, a 4 cm cube with a free joint, and a
   non-colliding green goal marker (`contype = conaffinity = 0`). Then `spec.compile()`.
   `MjSpec` is MuJoCo's modern way to build models programmatically. `print(spec.to_xml())` shows the result as XML.
2. **The robot's actuators**. Menagerie's Panda uses `<general ... biastype="affine">` actuators,
   which are position servos computing τ = k_p (ctrl − q) − k_d q̇ inside MuJoCo. So `data.ctrl[:7]`
   are *desired joint angles*. `data.ctrl[7]` drives the gripper through a tendon coupling both
   fingers, scaled 0 (closed) … 255 (open).
3. **`PandaIK`**. Damped-least-squares IK with null-space posture control
   ([concepts §0.6](00_concepts.md#06-kinematics-forward-inverse-and-the-jacobian)). It runs on a
   **separate `MjData`**, so solving IK never disturbs the physics. FK uses `mj_kinematics` +
   `mj_comPos`, and the Jacobian comes from `mj_jacSite`.
4. **The program**. `WAYPOINTS` lists `(TCP target, gripper command, duration)`. For each control
   tick (50 Hz): interpolate the target (minimum jerk) → IK → write `ctrl` → `mj_step` × 10.
5. **Evaluation**. Success = cube lifted > 15 cm, ends within 2 cm of the goal, and rests flat.
   The plot shows the difference between *IK error* (tiny) and *tracking error* (servo lag).

**Things to try**
* Remove the null-space term (`null_gain=0`) and watch the elbow drift.
* Lower the cube friction to 0.3: the cube slips out of the gripper while it's carried.
* Grasp closer to the top of the cube (`GRASP_Z = 0.035`): the grasp gets less stable.
* Replace the waypoints by a circle in the air (target = centre + r·[cos ωt, sin ωt, 0]).

---

## MuJoCo API cheat-sheet

```python
model = mujoco.MjModel.from_xml_path("scene.xml")      # or MjSpec.from_file(...).compile()
data  = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)       # derived quantities, no time step
mujoco.mj_step(model, data)          # one physics step
mujoco.mj_kinematics(model, data)    # FK only
mujoco.mj_jacSite(model, data, jacp, jacr, site_id)   # 3×nv position / rotation Jacobians
data.qpos, data.qvel, data.ctrl, data.xpos[body_id], data.site_xpos[site_id], data.sensordata
data.contact[:data.ncon]             # active contacts
model.opt.timestep, model.nq, model.nv, model.nu
```

**Beyond this repo:** MJX / MuJoCo Warp (batched GPU MuJoCo for RL), `dm_control` (task suite),
`mink` (a nice IK library built on MuJoCo), and MuJoCo Playground (GPU RL environments).
