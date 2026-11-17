"""
MuJoCo demo 1 -- "hello world": the anatomy of a physics simulator.

What this script teaches
------------------------
1. A model is DESCRIBED in MJCF (MuJoCo's XML format): bodies, joints, geoms, actuators, sensors.
2. MuJoCo splits everything into two objects:
       MjModel  -> the constant description (masses, geometry, timestep ...)  never changes
       MjData   -> the changing state (positions qpos, velocities qvel, controls ctrl, contacts ...)
3. The simulation loop is just:  write data.ctrl  ->  mujoco.mj_step(model, data)  ->  read data.*
4. Rendering is separate from physics: a Renderer turns (model, data) into an RGB image.
5. Always sanity-check a simulator against physics you can compute by hand (free fall here).

The world: a floor, a box dropped from 1 m, and a motorised pendulum. For the first 1.5 s the
pendulum swings freely. After that a PD controller (written by us, 2 lines) drives it to horizontal.

Run:   source setup/env.sh && python 1_mujoco/01_hello_mujoco.py
Output: outputs/mujoco/01_hello.mp4 (video) and outputs/mujoco/01_hello.png (plots)
"""
import os

import imageio
import matplotlib

matplotlib.use("Agg")  # no display: draw plots straight to a file
import matplotlib.pyplot as plt
import mujoco
import numpy as np

OUT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "mujoco"))

# ---------------------------------------------------------------------------------------------
# 1) The model, written in MJCF. Read it top to bottom -- it is the whole world.
# ---------------------------------------------------------------------------------------------
MJCF = """
<mujoco model="hello">
  <!-- Physics options: 2 ms timestep, standard gravity. -->
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual> <global offwidth="960" offheight="540"/> </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".1 .2 .3" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance=".2"/>
  </asset>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <!-- A geom attached directly to the world is static: it never moves. -->
    <geom name="floor" type="plane" size="3 3 0.1" material="grid"/>

    <!-- A free-floating box: <freejoint/> gives it 6 DoF (3 translation + 3 rotation).
         In qpos a free joint takes 7 numbers: xyz position + wxyz quaternion. -->
    <body name="box" pos="0.6 0 1.0">
      <freejoint name="box_free"/>
      <geom type="box" size="0.1 0.1 0.1" rgba="0.9 0.3 0.2 1" mass="1"/>
    </body>

    <!-- A pendulum: a body hanging from a hinge (1 rotational DoF about the y axis). -->
    <body name="pole" pos="-0.4 0 1.2">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0  0 0 -0.6" size="0.04" rgba="0.3 0.7 0.9 1" mass="1"/>
      <geom type="sphere" pos="0 0 -0.6" size="0.08" rgba="0.3 0.7 0.9 1" mass="1"/>
    </body>
    <geom type="cylinder" fromto="-0.4 -0.15 1.2  -0.4 0.15 1.2" size="0.02" rgba=".7 .7 .7 1"/>
  </worldbody>

  <!-- An actuator maps a control signal data.ctrl[i] to a force/torque on a joint.
       <motor> = pure torque: torque = gear * ctrl. -->
  <actuator>
    <motor name="hinge_motor" joint="hinge" gear="1" ctrlrange="-30 30"/>
  </actuator>

  <!-- Sensors are read from data.sensordata after each step. -->
  <sensor>
    <jointpos name="hinge_angle" joint="hinge"/>
    <framepos name="box_pos" objtype="body" objname="box"/>
  </sensor>
</mujoco>
"""


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # -----------------------------------------------------------------------------------------
    # 2) Compile the XML into an MjModel, and allocate an MjData for it.
    # -----------------------------------------------------------------------------------------
    model = mujoco.MjModel.from_xml_string(MJCF)
    data = mujoco.MjData(model)

    print("=== Model summary ===")
    print(f"  timestep          : {model.opt.timestep} s")
    print(f"  bodies (nbody)    : {model.nbody}   (includes the world body)")
    print(f"  qpos size (nq)    : {model.nq}      (7 for the free box + 1 for the hinge)")
    print(f"  qvel size (nv)    : {model.nv}      (6 for the free box + 1 for the hinge)")
    print(f"  actuators (nu)    : {model.nu}")
    print(f"  sensors           : {[model.sensor(i).name for i in range(model.nsensor)]}")

    # Named access: model.joint("hinge").qposadr tells us WHERE in qpos the hinge angle lives.
    hinge_qadr = model.joint("hinge").qposadr[0]
    hinge_vadr = model.joint("hinge").dofadr[0]
    box_qadr = model.joint("box_free").qposadr[0]

    # Initial condition: tilt the pendulum by 60 degrees. Then mj_forward computes all derived
    # quantities (positions of every body, contacts ...) without advancing time.
    data.qpos[hinge_qadr] = np.deg2rad(60)
    mujoco.mj_forward(model, data)

    # -----------------------------------------------------------------------------------------
    # 3) Rendering setup. A free camera is described by where it looks and from how far.
    # -----------------------------------------------------------------------------------------
    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.1, 0.0, 0.6]
    cam.distance, cam.azimuth, cam.elevation = 3.2, 90, -15
    fps = 30
    steps_per_frame = round(1.0 / (fps * model.opt.timestep))  # 2 ms * 17 ~= one video frame

    # -----------------------------------------------------------------------------------------
    # 4) The simulation loop.
    # -----------------------------------------------------------------------------------------
    duration = 4.0
    n_steps = int(duration / model.opt.timestep)
    kp, kd = 40.0, 4.0  # PD gains for the pendulum controller
    target = np.deg2rad(90)  # horizontal
    log_t, log_angle, log_box_z, log_torque = [], [], [], []
    frames = []

    for step in range(n_steps):
        t = data.time
        # ---- controller: decide data.ctrl BEFORE stepping ----
        if t < 1.5:
            data.ctrl[0] = 0.0  # let it swing freely
        else:
            q, qd = data.qpos[hinge_qadr], data.qvel[hinge_vadr]
            data.ctrl[0] = kp * (target - q) - kd * qd  # PD control law
            # (gravity compensation would remove the steady-state error -- try adding
            #  data.qfrc_bias[hinge_vadr] to the torque and compare the plot!)

        # ---- advance physics by one timestep ----
        mujoco.mj_step(model, data)

        # ---- read results ----
        log_t.append(data.time)
        log_angle.append(np.rad2deg(data.sensor("hinge_angle").data[0]))
        log_box_z.append(data.sensor("box_pos").data[2])
        log_torque.append(data.actuator_force[0])

        if step % steps_per_frame == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

    # -----------------------------------------------------------------------------------------
    # 5) Sanity check against physics: a box dropped from z0 hits the floor (its centre at
    #    z = half-size) after t = sqrt(2 (z0 - h) / g).
    # -----------------------------------------------------------------------------------------
    log_t, log_box_z = np.array(log_t), np.array(log_box_z)
    t_hit_theory = np.sqrt(2 * (1.0 - 0.1) / 9.81)
    t_hit_sim = log_t[np.argmax(log_box_z <= 0.1 + 1e-3)]
    print("\n=== Free-fall check ===")
    print(f"  box lands at t = {t_hit_sim:.3f} s (simulated) vs {t_hit_theory:.3f} s (analytic)")
    print(f"  box rests at z = {log_box_z[-1]:.4f} m (expected 0.100, the half-size)")
    print("\n=== Pendulum ===")
    print(f"  final angle = {log_angle[-1]:.1f} deg (target 90 -- PD without gravity comp. sags a bit)")
    print(f"  box qpos (xyz + quat) = {np.round(data.qpos[box_qadr:box_qadr + 7], 3)}")

    # -----------------------------------------------------------------------------------------
    # 6) Save outputs.
    # -----------------------------------------------------------------------------------------
    video = os.path.join(OUT_DIR, "01_hello.mp4")
    imageio.mimsave(video, frames, fps=fps, codec="libx264", macro_block_size=1)

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].plot(log_t, log_box_z, label="simulated")
    tt = log_t[log_t < t_hit_theory]
    ax[0].plot(tt, 1.0 - 0.5 * 9.81 * tt**2, "--", label=r"analytic $z_0 - \frac{1}{2} g t^2$")
    ax[0].set(title="Box height", xlabel="time [s]", ylabel="z [m]")
    ax[0].legend()
    ax[1].plot(log_t, log_angle)
    ax[1].axvline(1.5, color="k", ls=":", label="PD control ON")
    ax[1].axhline(90, color="r", ls="--", label="target")
    ax[1].set(title="Pendulum angle", xlabel="time [s]", ylabel="deg")
    ax[1].legend()
    ax[2].plot(log_t, log_torque)
    ax[2].set(title="Motor torque", xlabel="time [s]", ylabel="N m")
    fig.tight_layout()
    plot = os.path.join(OUT_DIR, "01_hello.png")
    fig.savefig(plot, dpi=110)
    print(f"\nSaved {video}  ({len(frames)} frames)\nSaved {plot}")


if __name__ == "__main__":
    main()
