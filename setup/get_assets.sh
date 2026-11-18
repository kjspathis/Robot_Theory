#!/usr/bin/env bash
# Downloads the robot models from MuJoCo Menagerie (DeepMind's curated robot model collection):
# the Franka Panda (demos 2-3) and PAL Robotics' TIAGo (demo 4). Only these two folders are
# checked out (~40 MB) instead of the whole repository. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .sim_tools && cd .sim_tools
if [ ! -d mujoco_menagerie ]; then
    git clone --depth 1 --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git
    cd mujoco_menagerie
    git sparse-checkout init --cone
else
    cd mujoco_menagerie
fi
git sparse-checkout set franka_emika_panda pal_tiago   # (git 2.25 has no "sparse-checkout add")
git checkout
ls -d "$(pwd)/franka_emika_panda" "$(pwd)/pal_tiago"
