"""
MuJoCo demo 3b -- behavior cloning, step 2 of 4: TRAIN THE POLICY NETWORK.

The policy is a small neural network (an MLP, defined in bc_policy.py) that maps the 9 observation
numbers to the 4 action numbers. "Behavior cloning" = ordinary supervised regression on the
teacher's (o, a) pairs:

        minimize over the weights theta:   mean over the dataset of  || pi_theta(o) - a ||^2

No simulator is needed for this step: it is the same kind of training as any regression network.

The result, policy.pt, is the "physical" policy: a file with 3 weight matrices + 3 bias vectors
(~70k numbers, ~280 KB) plus the normalization constants. Anyone can load and run it with
`torch.jit.load("policy.pt")`, without this repository's code -- like you would on a real robot.

Run:    source setup/env.sh && python 1_mujoco/03b_train_policy.py
Output: outputs/mujoco/bc/policy.pt          the trained policy (TorchScript)
        outputs/mujoco/bc/03b_training.png   loss curves
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import bc_policy as B
import pick_place_env as E


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden", type=int, default=256)
    args = parser.parse_args()

    # --- the dataset from step 1 ---
    data = np.load(os.path.join(E.OUT_DIR, "demos.npz"))
    obs, act, episode = data["obs"], data["act"], data["episode"]
    print(f"Dataset: {len(obs)} (observation, action) pairs from {episode.max() + 1} episodes")

    # --- train (bc_policy.train: Adam, mini-batches of 512, mean squared error) ---
    model, history = B.train(obs, act, episode, epochs=args.epochs, hidden=args.hidden)
    n_weights = sum(p.numel() for p in model.parameters())
    print(f"Network: 9 -> {args.hidden} -> {args.hidden} -> 4  ({n_weights:,} weights)")

    # --- export: TorchScript bundles the weights AND the forward() code into one file ---
    path = os.path.join(E.OUT_DIR, "policy.pt")
    torch.jit.script(model).save(path)
    print(f"Saved {path} ({os.path.getsize(path) / 1024:.0f} KB). What is inside:")
    for name, p in model.named_parameters():
        print(f"    {name:14s} {str(tuple(p.shape)):12s} learned weights")
    for name, b in model.named_buffers():
        print(f"    {name:14s} {str(tuple(b.shape)):12s} fixed constants (normalization)")

    # --- sanity check: load the file back, as a robot would, and compare with the teacher ---
    policy = B.load_policy(path)
    print("\npolicy.pt vs the teacher on a few held-out observations:")
    print("   hand z   gripper  |  teacher: dx dy dz [cm]  grip   |  network: dx dy dz [cm]  grip")
    rows = np.flatnonzero(episode == episode.max())      # last episode = held out
    close = rows[np.argmax(act[rows, 3] < 0)]            # the moment the teacher decides to grasp
    for r in [rows[0], close - 20, close - 2, close - 1, close, close + 3, close + 60]:
        a, a_net = act[r], policy(obs[r])
        print(f"   {obs[r][2] * 100:5.1f} cm  {obs[r][3] * 100:4.1f} cm  |  "
              f"{a[0] * 100:5.2f} {a[1] * 100:5.2f} {a[2] * 100:5.2f}  {'open ' if a[3] > 0 else 'close'}  |  "
              f"{a_net[0] * 100:5.2f} {a_net[1] * 100:5.2f} {a_net[2] * 100:5.2f}  "
              f"{'open ' if a_net[3] > 0 else 'close'} ({a_net[3]:+.2f})")

    # --- plot ---
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ep = np.arange(1, args.epochs + 1)
    ax[0].semilogy(ep, history["train"], label="train")
    ax[0].semilogy(ep, history["val"], label="validation")
    ax[0].set(title="Loss (mean squared error, normalized units)", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(ep, np.array(history["grip_acc"]) * 100)
    ax[1].set(title="Validation: gripper decision correct", xlabel="epoch", ylabel="%")
    ax[2].plot(ep, history["move_err_mm"])
    ax[2].set(title="Validation: hand-motion error per step", xlabel="epoch", ylabel="mm")
    fig.tight_layout()
    fig.savefig(os.path.join(E.OUT_DIR, "03b_training.png"), dpi=110)


if __name__ == "__main__":
    main()
