#!/bin/bash
set -e

# Build the docker image
echo "========================================"
echo "Building Docker image..."
echo "========================================"
docker build -t branch-clustering-app .

echo ""
echo "========================================"
echo "Running application in Docker..."
echo "========================================"

# Allow local connections to X11 server for GUI rendering
xhost +local:docker

# Run the container:
# -it : Interactive mode with TTY
# --rm : Clean up the container when done
# --net=host : Share the host's network
# -e DISPLAY=$DISPLAY : Pass the display variable to the container
# -v /tmp/.X11-unix:/tmp/.X11-unix:rw : Share the X11 socket for rendering
# -v "$PWD:/app/workspace" : Mount current directory so you can access your PLY files in the app
# Determine the correct GPU flags
# If nvidia-smi is available, we assume an NVIDIA GPU is present
if command -v nvidia-smi &> /dev/null; then
    echo "NVIDIA GPU detected. Enabling NVIDIA Container Toolkit flags..."
    # The NVIDIA_DRIVER_CAPABILITIES env var is crucial for OpenGL (Open3D) to work in Docker
    GPU_FLAGS="--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all"
else
    echo "Using standard GPU pass-through (--device /dev/dri)..."
    GPU_FLAGS="--device /dev/dri"
fi

docker run -it --rm \
    --net=host \
    -e DISPLAY=$DISPLAY \
    -e QT_X11_NO_MITSHM=1 \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$PWD:/app/workspace" \
    $GPU_FLAGS \
    branch-clustering-app

# Revoke local X11 connection access for security after the app closes
xhost -local:docker
