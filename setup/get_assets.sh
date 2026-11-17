#!/usr/bin/env bash
# Downloads the Franka Panda robot model from MuJoCo Menagerie (DeepMind's curated robot
# model collection). Only the panda folder is checked out (~36 MB) instead of the whole repo.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .sim_tools && cd .sim_tools
if [ ! -d mujoco_menagerie ]; then
    git clone --depth 1 --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git
    cd mujoco_menagerie
    git sparse-checkout init --cone
    git sparse-checkout set franka_emika_panda
    git checkout
fi
ls "$(pwd)/franka_emika_panda" 2>/dev/null || ls "$(pwd)/mujoco_menagerie/franka_emika_panda"
