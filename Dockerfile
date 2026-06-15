# ── PointCloudBranchPruneAnnotator ──────────────────────────────────────────
# GUI desktop application (PyQt5 + Open3D) running inside Docker with X11.
# Build:  docker build -t branch-clustering-app .
# Run:    ./run_docker.sh
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.10-slim

# Prevent .pyc files and force stdout/stderr to be unbuffered
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ── System dependencies ──────────────────────────────────────────────────────
# libgl1, libglib2.0-0 → OpenCV / Open3D rendering
# libxcb-* → Qt5 xcb platform plugin
# libgomp1 → Open3D OpenMP runtime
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
    fonts-noto-color-emoji \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── uv (fast Python package manager) ────────────────────────────────────────
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# ── Python dependencies (cached layer) ──────────────────────────────────────
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync

# ── Application source ───────────────────────────────────────────────────────
COPY . .

# Add the project venv to PATH so `python` resolves to the venv interpreter
ENV PATH="/app/.venv/bin:$PATH"

# ── Entrypoint ───────────────────────────────────────────────────────────────
CMD ["python", "Annotator.py"]
