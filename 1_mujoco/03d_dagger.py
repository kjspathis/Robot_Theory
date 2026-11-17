"""
MuJoCo demo 3d -- behavior cloning, step 4 of 4: DAgger, the fix for behavior cloning's big flaw.

Step 3 shows the flaw: the student copies the teacher well on the teacher's OWN trajectories
(99.7 % of gripper decisions right), yet fails on the robot. Small errors take it to states the
teacher never visited -- e.g. hand already below the grasp height with the gripper still open --
and there the network has no data and just keeps doing something wrong. This is called
"covariate shift" or "compounding errors".

DAgger ("Dataset Aggregation", Ross, Gordon & Bagnell 2011) fixes it by collecting data where the
STUDENT goes, not where the teacher goes:

    repeat:
        1. the student drives the robot on new episodes
        2. for every state it visited, ask the teacher "what would you do here?"
        3. add those (state, teacher action) pairs to the dataset
        4. retrain the student on everything

The robot is driven by the student, but it is the teacher's answers that we learn from. With a
human teacher this means a person labels recorded states; with a scripted teacher it is free.

Run:    source setup/env.sh && python 1_mujoco/03d_dagger.py       (after 03a and 03b)
Output: outputs/mujoco/bc/policy_dagger.pt     the improved policy
        outputs/mujoco/bc/demos_dagger.npz     the aggregated dataset
        outputs/mujoco/bc/03d_dagger.png       success rate per round
Then:   python 1_mujoco/03c_run_policy.py --policy policy_dagger.pt   to watch it
"""
import argparse
import multiprocessing as mp
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import bc_policy as B
import pick_place_env as E


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=100, help="student episodes per round")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count()))
    args = parser.parse_args()

    data = np.load(os.path.join(E.OUT_DIR, "demos.npz"))
    obs, act, episode = data["obs"], data["act"], data["episode"]
    student = os.path.join(E.OUT_DIR, "policy.pt")            # round 0 = plain behavior cloning (03b)
    out_policy = os.path.join(E.OUT_DIR, "policy_dagger.pt")
    success = []

    # Create the worker processes BEFORE any training in this process (safer with PyTorch threads).
    with mp.Pool(args.workers) as pool:
        print(B.table_header())
        test = B.run_many(pool, student, B.TEST_SEEDS)
        success.append(sum(r[0] == "success" for r in test))
        print(B.table_row("round 0 (plain BC)", test))

        for rnd in range(1, args.rounds + 1):
            t0 = time.time()
            # 1. the STUDENT drives on new episodes (seeds never used before)
            seeds = [20_000 + 1000 * rnd + i for i in range(args.episodes)]
            runs = B.run_many(pool, student, seeds)
            visited = np.concatenate([r[2] for r in runs])
            # 2. the TEACHER labels every state the student visited
            labels = np.array([E.expert_policy(o) for o in visited], dtype=np.float32)
            # 3. aggregate (new episodes get new ids; train() holds out the highest 10 % of ids)
            new_ids = np.repeat(np.arange(len(runs)), E.EPISODE_STEPS) + episode.max() + 1
            obs, act, episode = (np.concatenate([obs, visited]), np.concatenate([act, labels]),
                                 np.concatenate([episode, new_ids]))
            # 4. retrain from scratch on everything
            model, _ = B.train(obs, act, episode, verbose=False)
            torch.jit.script(model).save(out_policy)
            student = out_policy
            # test on the same 100 test episodes as before
            test = B.run_many(pool, student, B.TEST_SEEDS)
            success.append(sum(r[0] == "success" for r in test))
            print(B.table_row(f"round {rnd} ({len(obs) // 1000}k pairs)", test)
                  + f"   [{time.time() - t0:.0f} s]")

    np.savez_compressed(os.path.join(E.OUT_DIR, "demos_dagger.npz"), obs=obs, act=act, episode=episode,
                        obs_names=E.OBS_NAMES, act_names=E.ACT_NAMES)
    print(f"Saved {out_policy}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(len(success)), success, "o-")
    ax.set(title="DAgger: student success on 100 new episodes", xlabel="round (0 = plain behavior cloning)",
           ylabel="successful episodes", ylim=(-3, 103), xticks=range(len(success)))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(E.OUT_DIR, "03d_dagger.png"), dpi=110)


if __name__ == "__main__":
    main()
