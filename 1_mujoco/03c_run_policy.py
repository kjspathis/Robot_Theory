"""
MuJoCo demo 3c -- behavior cloning, step 3 of 4: LET THE LEARNED POLICY DRIVE THE ROBOT.

The robot is now controlled by a policy file (the network from step 2) instead of the teacher.
The control loop is exactly the one a real robot would run:

        policy = torch.jit.load("policy.pt")
        every 20 ms:   obs = read sensors          (here: the simulator)
                       act = policy(obs)
                       send act to the robot       (here: env.step)

We test it on 100 episodes it has NEVER seen (new random cube and goal positions) and compare
it with the teacher on exactly the same episodes.

Run:    source setup/env.sh && python 1_mujoco/03c_run_policy.py
        python 1_mujoco/03c_run_policy.py --policy policy_dagger.pt  # the policy from step 4
        python 1_mujoco/03c_run_policy.py --move-cube 1.5            # someone moves the cube at 1.5 s
Output: outputs/mujoco/bc/03c_<policy>.mp4                 the network driving the robot
        outputs/mujoco/bc/03c_<policy>_vs_teacher.png      its decisions vs the teacher's
        (with --move-cube the names end in _movecube)
"""
import argparse
import multiprocessing as mp
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bc_policy as B
import pick_place_env as E


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="policy.pt", help="file in outputs/mujoco/bc/")
    parser.add_argument("--move-cube", type=float, default=None, metavar="T",
                        help="teleport the cube to a new spot at time T [s] (tests closed-loop behaviour)")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count()))
    args = parser.parse_args()
    path = os.path.join(E.OUT_DIR, args.policy)
    name = os.path.splitext(args.policy)[0] + ("_movecube" if args.move_cube is not None else "")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- run 03a_collect_demos.py and 03b_train_policy.py first")

    # --- teacher and student on the same 100 NEW episodes ---
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        teacher = B.run_many(pool, "teacher", B.TEST_SEEDS, args.move_cube)
        student = B.run_many(pool, path, B.TEST_SEEDS, args.move_cube)
    print(f"Ran {2 * len(B.TEST_SEEDS)} test episodes in {time.time() - t0:.1f} s"
          + (f"  (cube moved at t = {args.move_cube} s)" if args.move_cube is not None else ""))
    print(B.table_header())
    print(B.table_row("teacher (script)", teacher))
    print(B.table_row(f"student ({args.policy})", student))

    # --- how fast is one decision? ---
    policy = B.load_policy(path)
    obs = student[0][2][0]
    policy(obs)  # the first call compiles; don't time it
    t0 = time.perf_counter()
    for _ in range(1000):
        policy(obs)
    print(f"One decision of the network takes {(time.perf_counter() - t0):.3f} ms "  # 1000 calls -> s = ms/call
          f"(the control loop allows {E.CTRL_DT * 1000:.0f} ms)")

    # --- video: the network driving the robot on 3 new episodes ---
    clips = []
    for seed in B.TEST_SEEDS[:3]:
        ep = E.run_episode(policy, seed, render=True, move_cube_at=args.move_cube)
        clips.append((ep["frames"], f"{args.policy}, new episode {seed}: {ep['outcome']}"))
    video = os.path.join(E.OUT_DIR, f"03c_{name}.mp4")
    E.save_video(video, clips)
    print(f"Saved {video}")

    # --- plot: along the STUDENT's own trajectory, what did it do vs what would the teacher do? ---
    ep = E.run_episode(policy, B.TEST_SEEDS[0], move_cube_at=args.move_cube)
    o, a_student = ep["obs"], ep["act"]
    a_teacher = np.array([E.expert_policy(x) for x in o])  # the teacher can be asked about ANY state
    t = np.arange(len(o)) * E.CTRL_DT
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    for i, c in enumerate("xyz"):
        ax[0].plot(t, a_teacher[:, i] * 100, "--", color=f"C{i}")
        ax[0].plot(t, a_student[:, i] * 100, color=f"C{i}", label=f"d{c}")
    ax[0].set(title="Hand motion per step: student (solid) vs teacher (dashed)", xlabel="time [s]", ylabel="cm")
    ax[0].legend()
    ax[1].plot(t, a_teacher[:, 3], "--", color="k", label="teacher")
    ax[1].plot(t, a_student[:, 3], color="C3", label="student (raw output)")
    ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].set(title="Gripper command (> 0 open, < 0 close)", xlabel="time [s]")
    ax[1].legend()
    ax[2].plot(t, o[:, 2] * 100, label="hand height [cm]")
    ax[2].plot(t, o[:, 6] * 100, label="cube height [cm]")
    ax[2].plot(t, o[:, 3] * 100, label="gripper opening [cm]")
    ax[2].set(title=f"What happened (episode {B.TEST_SEEDS[0]}: {ep['outcome']})", xlabel="time [s]")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(E.OUT_DIR, f"03c_{name}_vs_teacher.png"), dpi=110)


if __name__ == "__main__":
    main()
