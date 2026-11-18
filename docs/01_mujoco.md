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
python 1_mujoco/02_panda_pick_place.py           # ~3 s

# demo 3: learn a policy from demonstrations (behavior cloning), then fix it with DAgger
python 1_mujoco/03a_collect_demos.py             # ~15 s  teacher -> demos.npz
python 1_mujoco/03b_train_policy.py              # ~20 s  demos.npz -> policy.pt
python 1_mujoco/03c_run_policy.py                # ~15 s  policy.pt drives the robot (it fails!)
python 1_mujoco/03d_dagger.py                    # ~3 min DAgger -> policy_dagger.pt
python 1_mujoco/03c_run_policy.py --policy policy_dagger.pt                  # now it works
python 1_mujoco/03c_run_policy.py --policy policy_dagger.pt --move-cube 1.5  # even if the cube is moved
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
Cube lifted by 22.0 cm, final position [0.445 0.247 0.02 ], 0.6 cm from the goal
TCP tracking error: mean 14.2 mm, max 34.1 mm (IK residual max 0.10 mm)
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
   The null-space projector `N = I − J⁺J` must use the *exact* pseudo-inverse (`np.linalg.pinv`).
   An earlier version used the damped one: the "stay near home" motion then leaked about 1 mm into
   the TCP on every solve, the IK residual was 1.7 mm instead of 0.1 mm, and IK never converged
   (always 30 iterations, so 5× slower). Demo 3 exposed it: there every target is "current hand + a
   small step", so the 1 mm leaks added up to centimetres.
4. **The program**. `WAYPOINTS` lists `(TCP target, gripper command, duration)`. For each control
   tick (50 Hz): interpolate the target (minimum jerk) → IK → write `ctrl` → `mj_step` × 10.
5. **Evaluation**. Success = cube lifted > 15 cm, ends within 2 cm of the goal, and rests flat.
   The plot shows the difference between *IK error* (tiny) and *tracking error* (servo lag).

**Things to try**
* Remove the null-space term (`null_gain=0`) and watch the elbow drift.
* Lower the cube friction to 0.3: the cube slips out of the gripper while it's carried.
* Grasp closer to the top of the cube (`GRASP_Z = 0.035`): the grasp gets less stable.
* Replace the waypoints by a circle in the air (target = centre + r·[cos ωt, sin ωt, 0]).

## Demo 3: learning a policy from demonstrations (`03a` … `03d`)

Demo 2's controller is written by hand. Demo 3 *learns* one: a neural network watches a teacher,
then drives the robot by itself. This is **imitation learning**, in its simplest form,
**behavior cloning (BC)**. See [concepts §0.12](00_concepts.md#012-from-controller-to-learned-policy)
for the theory.

**The interface** (`pick_place_env.py`). Every policy, teacher or network, is a function
`action = policy(observation)` called at 50 Hz:

| | numbers | meaning |
|---|---|---|
| observation | 9 | hand position (x, y, z), gripper opening, cube position (x, y, z), goal (x, y) |
| action | 4 | hand motion in the next 20 ms (dx, dy, dz; at most 2 cm), gripper (> 0 open, < 0 close) |

The robot side (IK + joint servos, from demo 2) executes the action, so the policy never sees joint
angles. Each episode has a random cube position and a random goal.

**The teacher** (`expert_policy`) is a hand-written closed-loop controller: a few `if`s on the 9
numbers ("cube in hand? above the goal? low enough to grasp?"). Unlike demo 2's clock-driven
program, it has no clock and no memory, so a network that sees the same 9 numbers *can* copy it.
It succeeds in 200/200 episodes.

| step | script | what happens | result on this server |
|---|---|---|---|
| 1 | `03a_collect_demos.py` | teacher runs 200 random episodes (16 in parallel); every (observation, action) pair is saved | 120 000 pairs in 5 s → `demos.npz` |
| 2 | `03b_train_policy.py` | MLP 9 → 256 → 256 → 4 is trained by regression: min ‖π(o) − a‖² | 11 s; on held-out data 99.67 % of gripper decisions right, hand motion within 0.7 mm → `policy.pt` (282 KB) |
| 3 | `03c_run_policy.py` | the network drives the robot on 100 **new** episodes | **0/100**: it never lifts the cube |
| 4 | `03d_dagger.py` | DAgger: the student drives, the teacher labels the states it visits, retrain; 5 rounds | 0 → 94 → 96 → 96 → 99 → **99/100** → `policy_dagger.pt` |
| | `03c_run_policy.py --policy policy_dagger.pt --move-cube 1.5` | the cube is teleported 8+ cm away at t = 1.5 s | **99/100** (the teacher: 100/100) |

**Why plain behavior cloning fails here.** Look at `03c_policy_vs_teacher.png`. The teacher closes
the gripper the moment the hand gets below 2.2 cm. That exact situation (hand low, gripper still
fully open) occurs for **one** step per demonstration, 200 rows out of 120 000. The network blurs
the sharp switch: at 2.1 cm it outputs +0.65 ("open") where the teacher says −1 ("close"), see the
table printed by `03b`. So the student descends a bit further, to 1.7 cm with the gripper open, a
state the teacher **never** visited, and there it keeps outputting +0.5 forever. Small errors lead
to unseen states, where errors grow: this is **covariate shift** (or compounding errors), the
classic weakness of behavior cloning. Low validation loss does not mean a good policy, because
validation data comes from the *teacher's* trajectories, not the student's.

**Why DAgger fixes it.** DAgger (Ross, Gordon & Bagnell, 2011) collects data **where the student
goes**: the student drives, and for every state it visits we ask the teacher "what would you do
here?". The stuck states (hand low, gripper open) now fill most of the new data, every one of them
labelled "close", and one round is enough to go from 0 to 94/100. With a scripted teacher this is free. With a human
teacher it means a person has to label recorded states, which is why practical systems also use
other tricks: noise during demonstrations (**DART**, used in `03a` with 3 mm, which was not
enough here), more data, action chunking, or diffusion policies.

**What the policy file is.** `policy.pt` is TorchScript: the weights (W₁ 256×9, W₂ 256×256,
W₃ 4×256, and biases: 69 380 numbers) plus the normalisation constants and the `forward()` code.
`torch.jit.load("policy.pt")` is all a robot needs. One decision takes about 0.04 ms on one CPU
core, far below the 20 ms control period.

**Changes vs. demo 2 (and why)**
* Gravity compensation on (`build_model(gravity_compensation=True)`), like the real Franka. Since
  the action is "move the hand by Δ from where it is", the hand must stay put when Δ = 0.
* A 10× stiffer gripper spring (~20 N instead of ~2 N). With Menagerie's soft gripper the cube
  slowly slid out, and 74 of 200 teacher runs failed.
* Grasp with the TCP at ~2 cm (the cube's centre). The finger pads span −7 … +10 mm around the TCP,
  so a grasp at 3 cm holds only the top edge.

**Things to try**
* `03a_collect_demos.py --noise 0`: no DART noise. Does plain BC get even worse? Does DAgger still fix it?
* `03b_train_policy.py --hidden 64`: a smaller network (~5 000 weights). Where does it start to fail?
* `03d_dagger.py --rounds 1 --episodes 20`: how little student data is enough?
* After training, widen `CUBE_XY_RANGE` in `pick_place_env.py` (e.g. x from 0.35 to 0.65) and re-run
  `03c`: what does the network do outside the area the teacher ever showed it?

## Demo 4: TIAGo sorts fruit using its camera (`04_tiago_fruit_sorting.py`)

PAL Robotics' **TIAGo** (a mobile manipulator: wheeled base, lifting torso, 7-joint arm, parallel
gripper, RGB-D camera in the head) stands in front of a table laid out like
[the reference photo](img/tiago_table_reference.png). It finds the fruit with its head camera and
sorts them: **red/pink fruit → light box, green fruit → dark box**.

```bash
python 1_mujoco/04_tiago_fruit_sorting.py                         # all 8 fruit, ~50 s
python 1_mujoco/04_tiago_fruit_sorting.py --only green            # only the green ones
python 1_mujoco/04_tiago_fruit_sorting.py --only apple_2,peach_1  # chosen fruit
```

| output (`outputs/mujoco/tiago/`) | what you see |
|---|---|
| `04_photo_vs_head_camera.png` | the photo next to what TIAGo's head camera sees in simulation |
| `04_detections.png` | the camera image with each detected fruit, its colour and its target box |
| `04_sorting.mp4` | overview (left) + head camera (right), played at 3× speed |

Result on this server: **8/8 fruit in the right box**, 205 s simulated in ~45 s. The camera puts
every fruit within 0.5–1.0 cm of its true position.

**Files.** `tiago_scene.py` builds the world (robot, table, boxes, fruit, room).
`04_tiago_fruit_sorting.py` is the robot program. It has four layers, like a real robot's software:

1. **Perception** (`HeadCamera`). The head camera renders RGB, depth and segmentation. The
   segmentation image stands in for an object detector (on a real robot: YOLO, Mask R-CNN, SAM…).
   Everything else is measured from depth:
   * each pixel plus its depth becomes a 3-D point (pinhole model: `x = (u − W/2)·z / f`);
   * the **position** is the centre of the fruit's top "cap". The camera sees only the front of
     each fruit, but it does see the whole cap, and for a convex object the cap is right above the centre;
   * the **orientation** comes from PCA of the cap's outline. From the starting view, the avocados come
     out elongated (ratios 1.37 and 1.72) and all round fruit at most 1.27; the threshold is 1.3;
   * the **colour** is the mean RGB of the mask: green if G > R, otherwise red.
2. **Decisions** (`main`). Colour → box. The fruit are picked front to back, so the arm never
   reaches over fruit it has not picked yet.
3. **Skills** (`pick`, `place`). A **grasp planner** generates candidates (top-down, then the
   gripper tilted 20°, 35°, 50° away from the robot) and keeps the first one the **IK** can reach.
   That is how real grasp planners work: sample candidates, check feasibility. Round fruit may be
   grasped at any wrist rotation (`free_yaw`). The avocado (9.2 cm long, the gripper opens 9 cm)
   must be grasped across its short axis. Fruit are dropped with the gripper tilted 35°: at the
   drop height (1.1 m) that reaches about 0.9 m in front of the robot, against about 0.6 m pointing straight down.
4. **Motions** (`Tiago`). Base, head and arm moves with smooth (minimum-jerk) profiles on position
   servos, the same as demo 2. `look_at` points the head at a point with a few Newton steps.

**How the scene matches the photo.** TIAGo's head camera was placed so that the table edges fall
where they are in the photo: 0.67 m from the table, torso fully up, head tilted −0.625 rad. That
was found by projecting the table corners into the camera for a grid of distances and tilts and
picking the best match. Then each fruit's pixel in the photo was **back-projected** through that
camera onto the table plane, which gives its position on the table. The simulated view uses the
photo's aspect ratio (1.43:1).

**Changes to Menagerie's TIAGo, and why** (in `tiago_scene.build`)
* **Base:** the free joint and the wheels are replaced by a planar joint (x, y, yaw) on position
  servos. The real robot drives its two wheels through a navigation stack; here we command the
  base pose directly, a common simplification for manipulation demos.
* **Gravity compensation** on torso, head and arm, as TIAGo's own controllers do.
* **Finger pads:** the finger meshes are L-shaped, and MuJoCo collides meshes through their
  **convex hull**. The hull would fill the space between the fingers: with the gripper fully
  open, the gap at the middle of the pads would be 6.6 cm instead of 9 cm. So the meshes are only
  drawn, and each finger gets an invisible box exactly where its pad is. Menagerie does the same
  for the Panda's fingertips.

**What went wrong while building it (instructive)**
* **IK from a single starting point** found no grasp for most fruit. TIAGo's arm has joint limits
  that stop damped least squares, and from a far-away start one run succeeds only about 1 time in
  5. Fix: **random restarts** (up to 60), keeping the solution closest to the current arm.
  Also, a "stay near home" posture term combined with joint-limit clipping blocked convergence
  completely (0/20), so it is only used for the first, local attempt.
* **A fixed wrist rotation** made poses unreachable that are easy with a free one. TIAGo's
  shoulder turns one way only (0 … 2.75 rad). So `free_yaw` is used wherever the wrist rotation
  doesn't matter.
* **The folded arm hit the table.** In the "home" pose TIAGo's elbow sticks out low in front, and
  it hit the table edge while the base drove up. Fix: unfold the arm into the carry pose first,
  then approach.
* **Fruit flew away.** A fast joint-space swing (1.5 s) flung three of the eight fruit off the
  table: the gripper holds with only ~5 N per finger. Fix: joint moves are timed from a speed
  limit, halved while carrying (0.5 rad/s).

**Things to try**
* Change the sorting rule `BOX_FOR_COLOUR`, or sort by size (`det["top"]`) instead of colour.
* Shuffle the fruit in `tiago_scene.FRUITS` and check that perception still finds them.
* Make the gripper weaker (`forcerange` of the finger actuators) or the joint speed higher: when does fruit start to slip?
* Remove the re-detection from close by (`closer, _ = camera.detect(data)` in `main`): do the grasps get worse?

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
