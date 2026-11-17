# Source this file before running any demo:
#     source setup/env.sh
#
# It activates the conda env and sets the environment variables every simulator needs on this
# headless server (no monitor / no X display).

export ROBOT_THEORY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SIM_TOOLS="$ROBOT_THEORY/.sim_tools"

# 1) Python env with MuJoCo + Genesis + PyTorch (created by setup/install_robosim.sh)
ROBOSIM_ENV=/gpu-data3/kspathis/miniconda3/envs/robosim
if [ "$CONDA_PREFIX" != "$ROBOSIM_ENV" ]; then
    source /gpu-data3/kspathis/miniconda3/etc/profile.d/conda.sh
    conda activate "$ROBOSIM_ENV"
fi

# 2) Headless rendering. There is no X server for us, so OpenGL must go through EGL, which
#    talks to the NVIDIA driver directly. MuJoCo reads MUJOCO_GL, Genesis (pyrender) reads
#    PYOPENGL_PLATFORM.
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# 3) The root disk (/tmp, /home) is ~100% full. Keep pip temp files and Genesis' compiled-kernel
#    caches on /gpu-data3 instead.
export TMPDIR="$SIM_TOOLS/tmp"
export PIP_CACHE_DIR="$SIM_TOOLS/pip_cache"
export QD_OFFLINE_CACHE_FILE_PATH="$SIM_TOOLS/cache/quadrants"   # Genesis' JIT compiler cache
export GS_CACHE_FILE_PATH="$SIM_TOOLS/cache/genesis"             # Genesis' asset/mesh cache
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$QD_OFFLINE_CACHE_FILE_PATH" "$GS_CACHE_FILE_PATH"

# 4) Use GPU 1 by default (GPU 0 is usually busy with other people's jobs). Override with
#    `CUDA_VISIBLE_DEVICES=0 source setup/env.sh`.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export MUJOCO_EGL_DEVICE_ID=0   # index *within* CUDA_VISIBLE_DEVICES

# 5) Where the MuJoCo Menagerie robot models live (setup/get_assets.sh)
export MENAGERIE_DIR="$SIM_TOOLS/mujoco_menagerie"

echo "[env] robosim env active | MUJOCO_GL=$MUJOCO_GL | GPU=$CUDA_VISIBLE_DEVICES | outputs -> $ROBOT_THEORY/outputs"
