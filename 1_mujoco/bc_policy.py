"""
Shared code for demo 03: the policy network, how to train it, and how to load and use it.

(It lives in its own file because TorchScript records the module name of the class it saves, and
names starting with a digit, like 03b_train_policy, cannot be loaded back.)
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn

import pick_place_env as E


class Policy(nn.Module):
    """
    observation (9 raw numbers) -> action (4 raw numbers)

    Networks learn best when inputs and outputs are around -1..1, so the observation is normalized
    with the dataset's mean/std and the output is scaled back to metres. Both are stored INSIDE the
    model (as buffers), so the saved file takes the robot's raw numbers directly.
    """

    def __init__(self, obs_mean, obs_std, hidden: int = 256):
        super().__init__()
        self.register_buffer("obs_mean", torch.as_tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.as_tensor(obs_std, dtype=torch.float32))
        self.register_buffer("act_scale", torch.tensor([E.MAX_STEP] * 3 + [1.0]))
        self.net = nn.Sequential(                 # a = W3 relu(W2 relu(W1 x + b1) + b2) + b3
            nn.Linear(len(E.OBS_NAMES), hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, len(E.ACT_NAMES)),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net((obs - self.obs_mean) / self.obs_std) * self.act_scale

    def normalized(self, obs: torch.Tensor) -> torch.Tensor:
        """Output before scaling back (used for the loss, so all 4 outputs count equally)."""
        return self.net((obs - self.obs_mean) / self.obs_std)


def train(obs, act, episode, epochs=40, batch=512, lr=1e-3, hidden=256, verbose=True):
    """
    Behavior cloning = supervised regression:  minimize  mean || pi(o) - a ||^2  over the dataset.
    The last 10 % of EPISODES are held out for validation (not random rows: rows of one episode are
    near-copies of each other, so random rows would make validation look better than it is).
    Returns the trained model and the per-epoch history.
    """
    torch.manual_seed(0)
    torch.set_num_threads(16)
    val = episode >= int(0.9 * (episode.max() + 1))
    model = Policy(obs[~val].mean(0), obs[~val].std(0) + 1e-6, hidden)
    obs_t = torch.from_numpy(obs)
    target = torch.from_numpy(act) / model.act_scale     # actions in -1..1 units
    x_tr, y_tr, x_va, y_va = obs_t[~val], target[~val], obs_t[val], target[val]

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = len(x_tr) // batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    history = {"train": [], "val": [], "grip_acc": [], "move_err_mm": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr))
        total = 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * batch:(i + 1) * batch]
            loss = ((model.normalized(x_tr[idx]) - y_tr[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            pred = model.normalized(x_va)
            history["train"].append(total / steps_per_epoch)
            history["val"].append(((pred - y_va) ** 2).mean().item())
            history["grip_acc"].append(((pred[:, 3] > 0) == (y_va[:, 3] > 0)).float().mean().item())
            history["move_err_mm"].append(((pred[:, :3] - y_va[:, :3]) * E.MAX_STEP).norm(dim=1).mean().item() * 1000)
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"  epoch {epoch:3d}  train loss {history['train'][-1]:.4f}  val loss {history['val'][-1]:.4f}  "
                  f"| val: gripper decision right {history['grip_acc'][-1] * 100:.2f} %, "
                  f"hand-motion error {history['move_err_mm'][-1]:.2f} mm")
    if verbose:
        print(f"Trained on {len(x_tr)} pairs ({(~val).sum() // E.EPISODE_STEPS} episodes) in {time.time() - t0:.0f} s")
    return model, history


_LOADED = {}


def load_policy(path: str):
    """Returns a function obs -> action backed by the saved network. This is all a robot needs."""

    key = (path, os.path.getmtime(path))  # load once per process (again if the file was re-trained)
    if key not in _LOADED:
        torch.set_num_threads(1)          # one tiny network: more threads only add overhead
        _LOADED[key] = torch.jit.load(path)
    net = _LOADED[key]

    def policy(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net(torch.from_numpy(obs)[None])[0].numpy()

    return policy


# ===============================================================================================
# Evaluation (used by 03c and 03d)
# ===============================================================================================
TEST_SEEDS = [10_000 + i for i in range(100)]  # never used to collect training data
OUTCOMES = ["success", "never lifted", "not on goal", "still holding"]


def _episode_job(job):
    who, seed, move_cube_at = job
    policy = E.expert_policy if who == "teacher" else load_policy(who)
    ep = E.run_episode(policy, seed, move_cube_at=move_cube_at)
    o = ep["obs"]
    placed = (np.linalg.norm(o[:, 4:6] - o[:, 7:9], axis=1) < 0.02) & (o[:, 6] < E.CUBE_SIZE / 2 + 0.004)
    t_place = np.argmax(placed) * E.CTRL_DT if placed.any() else np.nan
    return ep["outcome"], t_place, o


def run_many(pool, who: str, seeds, move_cube_at=None):
    """Run `who` ('teacher' or the path of a policy file) on many episodes in parallel.
    Returns [(outcome, time_to_place, observations), ...]."""
    return pool.map(_episode_job, [(who, s, move_cube_at) for s in seeds])


def table_header() -> str:
    return f"{'':26s}" + "".join(f"{o:>15s}" for o in OUTCOMES) + "   time to place"


def table_row(label: str, results) -> str:
    from collections import Counter
    count = Counter(r[0] for r in results)
    times = [r[1] for r in results if not np.isnan(r[1])]
    t = f"{np.mean(times):5.2f} s" if times else "    -"
    return f"{label:26s}" + "".join(f"{count[o]:>11d}/{len(results):<3d}" for o in OUTCOMES) + f"   {t}"
