#!/usr/bin/env bash
# Run an Isaac Lab demo inside NVIDIA's official Isaac Lab container.
#
#   bash 3_isaaclab/run_in_container.sh 01_hello_isaac.py
#   bash 3_isaaclab/run_in_container.sh 02_panda_pick_place.py --num_envs 16
#   bash 3_isaaclab/run_in_container.sh shell                  # interactive shell in the container
#
# Why a container? Isaac Sim needs glibc >= 2.34 (Ubuntu 22.04); this server runs Ubuntu 20.04
# (glibc 2.31), so no Isaac Sim pip wheel can be installed on the host. The container brings its
# own Ubuntu 22.04 userland and only borrows the host's NVIDIA driver.
#
# Why version 2.1.0? Isaac Lab 2.1 = Isaac Sim 4.5, the newest Isaac Sim tested with the 535
# driver installed here. (Isaac Sim 5.x wants driver 580.)
#
# Two ways to run the container -- whichever works on this machine:
#   1) docker     -- needs access to /var/run/docker.sock (currently root:root 660, ask an admin
#                    to `chgrp docker /var/run/docker.sock`)
#   2) apptainer  -- rootless; needs `apptainer` on PATH (see docs/03_isaac_lab.md)
set -euo pipefail

IMAGE=nvcr.io/nvidia/isaac-lab:2.1.0
GPU=${GPU:-1}
ROBOT_THEORY="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="$ROBOT_THEORY/.sim_tools/isaac_cache"
SCRIPT=${1:?usage: run_in_container.sh <script.py | shell> [args...]}
shift
EXTRA_ARGS="$*"

# Caches survive between runs (shader cache, downloaded USD assets, pip): the FIRST run downloads
# and compiles a lot (10+ min); later runs start in ~1 min.
mkdir -p "$CACHE"/{kit,ov,pip,glcache,computecache,logs,data,home} "$ROBOT_THEORY/outputs/isaaclab"
# The container runs as root, and /gpu-data3 is NFS with root squashing -> root writes as
# 'nobody'. Make the folders it writes to world-writable.
chmod 777 "$CACHE"/* "$ROBOT_THEORY/outputs/isaaclab"

ISAACLAB=/workspace/isaaclab/isaaclab.sh
if [ "$SCRIPT" = "shell" ]; then
    INNER="bash"
else
    # imageio (video writing) is not part of the Isaac Sim python; install it into the pip cache once.
    INNER="$ISAACLAB -p -m pip install -q 'imageio[ffmpeg]' && \
           $ISAACLAB -p /workspace/Robot_Theory/3_isaaclab/$SCRIPT --headless $EXTRA_ARGS"
fi

if docker info >/dev/null 2>&1; then
    echo "[run_in_container] using docker, image $IMAGE, GPU $GPU"
    TTY=$([ -t 0 ] && echo "-it" || echo "-i")
    exec docker run --rm $TTY --gpus "device=$GPU" --network=host \
        -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
        -v "$CACHE/kit:/isaac-sim/kit/cache:rw" \
        -v "$CACHE/ov:/root/.cache/ov:rw" \
        -v "$CACHE/pip:/root/.cache/pip:rw" \
        -v "$CACHE/glcache:/root/.cache/nvidia/GLCache:rw" \
        -v "$CACHE/computecache:/root/.nv/ComputeCache:rw" \
        -v "$CACHE/logs:/root/.nvidia-omniverse/logs:rw" \
        -v "$CACHE/data:/root/.local/share/ov/data:rw" \
        -v "$ROBOT_THEORY:/workspace/Robot_Theory:rw" \
        --entrypoint bash "$IMAGE" -c "$INNER"

elif command -v apptainer >/dev/null 2>&1; then
    SIF="$ROBOT_THEORY/.sim_tools/isaac-lab_2.1.0.sif"
    export APPTAINER_CACHEDIR="$ROBOT_THEORY/.sim_tools/apptainer_cache"
    export APPTAINER_TMPDIR="$ROBOT_THEORY/.sim_tools/tmp"
    if [ ! -f "$SIF" ]; then
        echo "[run_in_container] building $SIF from docker://$IMAGE (one-off, ~20 GB, 20-40 min)"
        apptainer build "$SIF" "docker://$IMAGE"
    fi
    echo "[run_in_container] using apptainer, GPU $GPU"
    # Apptainer runs as YOU (not root) with a read-only image: bind writable cache folders and use
    # a home folder on /gpu-data3 (the real /home disk is full). ~/.cache (USD assets, shaders) and
    # pip --user installs then persist in .sim_tools/isaac_cache/home.
    INNER="${INNER//-m pip install -q/-m pip install --user -q}"
    exec env CUDA_VISIBLE_DEVICES="$GPU" ACCEPT_EULA=Y PRIVACY_CONSENT=Y \
        apptainer exec --nv --containall --writable-tmpfs \
        --home "$CACHE/home" \
        --bind "$CACHE/kit:/isaac-sim/kit/cache" \
        --bind "$ROBOT_THEORY:/workspace/Robot_Theory" \
        "$SIF" bash -c "$INNER"
else
    cat >&2 <<'EOF'
[run_in_container] No usable container runtime:
  * docker is installed but /var/run/docker.sock is root:root 660 -> permission denied.
    Ask an admin:  sudo chgrp docker /var/run/docker.sock   (you are already in group 'docker')
  * apptainer is not installed. A rootless install is possible (user namespaces are enabled
    on this kernel) -- see docs/03_isaac_lab.md, section "Getting a container runtime".
EOF
    exit 1
fi
