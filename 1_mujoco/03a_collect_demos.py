"""
MuJoCo demo 3a -- behavior cloning, step 1 of 4: COLLECT DEMONSTRATIONS.

The "teacher" (expert_policy in pick_place_env.py, a hand-written controller) performs the
pick-and-place task many times, with a different random cube and goal position every episode.
At every control step (50 Hz) we write down what it SAW and what it DID:

        observation o_t (9 numbers)  ->  action a_t (4 numbers)

Those (o, a) pairs are the whole dataset. In real life the teacher is usually a person
tele-operating the robot; here a script plays that role so that everything runs by itself.

Run:    source setup/env.sh && python 1_mujoco/03a_collect_demos.py
Output: outputs/mujoco/bc/demos.npz              the dataset (open it with numpy)
        outputs/mujoco/bc/03a_expert_demos.mp4   what two of the demonstrations look like
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

import pick_place_env as E


def collect(args):
    seed, noise = args
    ep = E.run_episode(E.expert_policy, seed, action_noise=noise)
    return ep["seed"], ep["outcome"], ep["obs"], ep["act"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--noise", type=float, default=0.003,
                        help="DART noise [m] added to the executed hand motion (0 = perfect demonstrations)")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count()))
    args = parser.parse_args()
    os.makedirs(E.OUT_DIR, exist_ok=True)

    # --- run the teacher; episodes are independent, so run them on several CPU cores at once ---
    t0 = time.time()
    jobs = [(seed, args.noise) for seed in range(args.episodes)]  # training seeds 0..N-1
    with mp.Pool(args.workers) as pool:
        episodes = pool.map(collect, jobs)
    print(f"Ran {args.episodes} expert episodes in {time.time() - t0:.1f} s "
          f"({args.workers} processes, DART noise {args.noise * 1000:.0f} mm)")

    # --- keep only the successful ones: we don't want the student to copy mistakes ---
    good = [ep for ep in episodes if ep[1] == "success"]
    print(f"Successful: {len(good)}/{len(episodes)} (only these are kept)")
    obs = np.concatenate([ep[2] for ep in good])
    act = np.concatenate([ep[3] for ep in good])
    episode = np.concatenate([np.full(len(ep[2]), i) for i, ep in enumerate(good)])

    path = os.path.join(E.OUT_DIR, "demos.npz")
    np.savez_compressed(path, obs=obs, act=act, episode=episode,
                        obs_names=E.OBS_NAMES, act_names=E.ACT_NAMES)
    print(f"Saved {path}: {len(obs)} (observation, action) pairs = {len(good)} episodes x "
          f"{E.EPISODE_STEPS} steps")

    # --- show a few rows, so the dataset is not abstract ---
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    print("\nA few rows of episode 0 (obs = tcp xyz, gripper width, cube xyz, goal xy | "
          "act = dx dy dz [cm], gripper):")
    for t in (0, 100, 160, 200, 300, 400):
        o, a = obs[t], act[t]
        print(f"  t={t * E.CTRL_DT:4.1f}s  obs={o}  ->  act=[{a[0] * 100:5.2f} {a[1] * 100:5.2f} "
              f"{a[2] * 100:5.2f}] {'open' if a[3] > 0 else 'close'}")

    # --- video of two demonstrations ---
    clips = []
    for seed in (0, 1):
        ep = E.run_episode(E.expert_policy, seed, action_noise=args.noise, render=True)
        clips.append((ep["frames"], f"expert demonstration, episode {seed}: {ep['outcome']}"))
    video = os.path.join(E.OUT_DIR, "03a_expert_demos.mp4")
    E.save_video(video, clips)
    print(f"\nSaved {video}")


if __name__ == "__main__":
    main()
