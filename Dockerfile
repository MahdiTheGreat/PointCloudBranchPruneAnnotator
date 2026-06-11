# Use an official Python 3.12 slim image
FROM python:3.12-slim

# Set environment variables to prevent Python from writing pyc files and to keep stdin/stdout unbuffered
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies required for PyQt5 and Open3D GUI
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libxkbcommon-x11-0 \
    libxcb-cursor0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-xinerama0 \
    libxcb-shape0 \
    libxcb-util1 \
    libxcb-xfixes0 \
    libxcb-shm0 \
    libxcb-sync1 \
    libxcb-xkb1 \
    libx11-xcb1 \
    libdbus-1-3 \
    libfontconfig1 \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency resolution
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# Set the working directory
WORKDIR /app

# Copy the pyproject.toml and uv.lock first (for caching)
COPY pyproject.toml uv.lock ./

# Install project dependencies using uv
RUN uv sync

# Copy the rest of the application
COPY . .

# Ensure the container uses the virtual environment created by uv
ENV PATH="/app/.venv/bin:$PATH"

# Run the application by default
CMD ["python", "PointCloudBranchPruneAnnotator.py"]
