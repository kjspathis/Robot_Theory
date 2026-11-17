#!/usr/bin/env bash
# Re-creates the `robosim` conda env used by the MuJoCo and Genesis demos.
# (Already done once on this server; you only need this to rebuild it or set up another machine.)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .sim_tools/tmp .sim_tools/pip_cache
export TMPDIR="$PWD/.sim_tools/tmp" PIP_CACHE_DIR="$PWD/.sim_tools/pip_cache"   # root disk is full

CONDA=/gpu-data3/kspathis/miniconda3/bin/conda
ENV=/gpu-data3/kspathis/miniconda3/envs/robosim

$CONDA create -y -p "$ENV" python=3.11
# PyTorch built for CUDA 12.8: runs on the 535 driver (CUDA 12.2) via CUDA minor-version
# compatibility. The PyPI default build may be CUDA 13, which needs driver >= 580.
"$ENV/bin/pip" install torch torchvision --index-url https://download.pytorch.org/whl/cu128
"$ENV/bin/pip" install "mujoco==4.0.1" "genesis-world==1.4.5" "imageio[ffmpeg]" matplotlib
"$ENV/bin/python" -c "import mujoco, genesis, torch; print('mujoco', mujoco.__version__, '| genesis', genesis.__version__, '| torch', torch.__version__)"
