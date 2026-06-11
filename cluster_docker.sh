#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  cluster_docker.sh  —  Run DBSCAN Clustering via Docker
#
#  Usage:
#    ./cluster_docker.sh [path/to/dataset]
#
#  If no path is provided, it defaults to the 'example_data' folder.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

IMAGE_NAME="branch-clustering-app"

# ── Determine Dataset Path ───────────────────────────────────────────────────
DATA_DIR="${1:-$(pwd)/example_data}"

# Convert to absolute path if it's relative
if [[ "$DATA_DIR" != /* ]]; then
    DATA_DIR="$(pwd)/$DATA_DIR"
fi

if [ ! -d "$DATA_DIR" ]; then
    echo "[Error] The directory '$DATA_DIR' does not exist."
    exit 1
fi

echo "========================================"
echo "Running Clustering on: $DATA_DIR"
echo "========================================"

# Build the image quietly if it doesn't exist
docker build -q -t "${IMAGE_NAME}" . > /dev/null

# Run the clustering script in the container.
# We mount the data folder to /data read-write so the .npz files are saved to the host.
docker run --rm \
    -v "${DATA_DIR}:/data:rw" \
    "${IMAGE_NAME}" \
    python clusterPly.py /data

echo "========================================"
echo "Clustering complete! You can now run:"
echo "./run_docker.sh \"$1\""
