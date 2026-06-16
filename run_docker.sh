#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  run_docker.sh  —  Build and launch PointCloudBranchPruneAnnotator in Docker
#
#  Usage:
#    ./run_docker.sh <SCRIPT_TO_RUN> [path/to/dataset]
#
#  Available Scripts:
#    - Annotator.py              : Main app to annotate 3D pruning points
#    - SceneLabeler.py           : Rapidly label whole scenes (Grass/Artifact/None)
#    - ArtifactFilterExplorer.py : Test and tune flying-pixel noise filters
#
#  Examples:
#    ./run_docker.sh Annotator.py
#    ./run_docker.sh SceneLabeler.py ./Archive
#    ./run_docker.sh ArtifactFilterExplorer.py ./Archive
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

IMAGE_NAME="branch-clustering-app"
CONTAINER_NAME="branch-annotator"

if [ "$#" -lt 1 ]; then
    echo "Usage: ./run_docker.sh <SCRIPT_TO_RUN> [path/to/dataset]"
    echo "Example: ./run_docker.sh SceneLabeler.py ./Archive"
    exit 1
fi

SCRIPT_TO_RUN="$1"

# ── Determine Dataset Path ───────────────────────────────────────────────────
DATA_DIR="${2:-$(pwd)/example_data}"

# Convert to absolute path if it's relative
if [[ "$DATA_DIR" != /* ]]; then
    DATA_DIR="$(pwd)/$DATA_DIR"
fi

if [ ! -d "$DATA_DIR" ]; then
    echo "[Error] The directory '$DATA_DIR' does not exist."
    exit 1
fi

echo "Using dataset directory: $DATA_DIR"

# ── Allow the Docker daemon to connect to the host X server ─────────────────
xhost +local:docker > /dev/null 2>&1

# ── Build ────────────────────────────────────────────────────────────────────
echo "========================================"
echo "Building Docker image (if necessary)..."
echo "========================================"
docker build -t "${IMAGE_NAME}" .

# ── Detect NVIDIA GPU support ─────────────────────────────────────────────────
GPU_FLAGS=""
if docker info 2>/dev/null | grep -qi "nvidia"; then
    echo "NVIDIA GPU detected. Enabling NVIDIA Container Toolkit flags..."
    GPU_FLAGS="--gpus all --runtime=nvidia"
fi

# ── Run ──────────────────────────────────────────────────────────────────────
echo "========================================"
echo "Running GUI in Docker..."
echo "========================================"
docker run --rm \
    --name "${CONTAINER_NAME}" \
    ${GPU_FLAGS} \
    \
    `# X11 display forwarding` \
    -e DISPLAY="${DISPLAY}" \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    \
    `# Mount the user's data folder to /data inside the container` \
    -v "${DATA_DIR}:/data:rw" \
    \
    `# DRI device access for hardware-accelerated rendering (optional)` \
    $([ -d /dev/dri ] && echo "--device /dev/dri" || true) \
    \
    "${IMAGE_NAME}" \
    python "${SCRIPT_TO_RUN}" /data

# ── Revoke X11 access ────────────────────────────────────────────────────────
xhost -local:docker > /dev/null 2>&1
