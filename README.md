# 3BOT: Point Cloud Branch Prune Annotator Toolkit

Welcome to the **3BOT Toolkit**! Whether you are a student, researcher, or developer, this guide is written to help you easily understand and run the entire pipeline. 

This toolkit is designed to process, register, and annotate raw 3D Point Cloud scans of trees for robotic pruning. We take raw, unaligned depth scans captured by a robot in the field and merge them into a single, perfectly aligned 3D model of a tree.

---

## 🌟 1. Introduction & Core Concepts

If you are new to the project, start here! The overarching challenge in robotic tree pruning is **Registration**—the math required to align multiple messy, noisy 3D scans together. 

Because organic trees don't have perfectly flat walls or sharp corners, traditional alignment algorithms struggle. To solve this, we rely on **Physical Spherical Markers**.

### The "Marker" Concept
Before scanning a tree, physical spherical markers are hung on the branches. These act as our undeniable "ground truth." 
- `MarkerExtractor.py` scans the raw Point Clouds to find these spheres. 
- It uses an advanced algorithm (ICP) to snap a perfect 3D CAD model (`helios2DepthMarker.stl`) onto the scan, revealing the exact sub-millimeter `(x, y, z)` center of the sphere in the real world.
- If an algorithm correctly aligns the branches, the centers of the markers in Scan A will perfectly overlap the markers in Scan B. 

---

## 🚀 2. The Master Optimization Pipeline

We use an advanced algorithm called **TEASER++** to align the trees. But TEASER++ requires 6 complex mathematical parameters (like `noise_bound` and `cbar2`) to work correctly.

Instead of guessing these numbers, we use **Optuna** (a machine learning hyperparameter tuner) to automatically find the perfect parameters. We built a fully automated orchestration script called `run_teaser_pipeline.py`.

### The 5 Phases of the Pipeline
When you run the script, it automatically chains together 5 phases:
1. **Optimization Phase**: Optuna tries hundreds of different parameters, minimizing the Euclidean distance (error) between the physical markers.
2. **Validation Evaluation**: Validates the best parameters on a held-out set to ensure they didn't overfit.
3. **Test Evaluation**: Tests the final parameters on a completely blind test set.
4. **Baseline Comparison**: Pits our optimized TEASER++ directly against the standard "RANSAC + ICP" baseline to prove our method is mathematically superior.
5. **Archiving (Optional)**: Automatically copies the entire dataset into the `results` folder so your exact data splits are permanently reproducible.

### How to Run the Pipeline
Ensure your virtual environment is active (we use `uv`). 

```bash
uv run run_teaser_pipeline.py \
  --base-dir Archive_Filtered/helios/B \
  --target Filtered__noGrass/marker_captures \
  --n-trials 200 \
  --n-jobs 4
```

**Parameters:**
- `--base-dir`: The root folder containing your tree captures.
- `--target`: The specific subfolder inside each tree where the captures are stored (e.g. `marker_captures` or `Filtered__noGrass/marker_captures`).
- `--n-trials`: How many parameter combinations to try (200 is standard for a full overnight run).
- `--n-jobs`: How many trees to evaluate at the exact same time (4 is a safe default to prevent RAM crashes).
- `--archive`: *(Optional)* Add this flag if you want to copy the 13GB training data into your final results folder.

---

## 🌙 3. How to Run Training Overnight (Crucial!)

If you run the script normally and log out of your laptop, Linux (`systemd`) will forcefully kill the process! To prevent this, you must run your overnight jobs inside an immortal terminal called **`tmux`**.

### Step-by-Step Overnight Execution
1. Create a persistent terminal session:
   ```bash
   tmux new -s overnight_opt
   ```
2. Run your pipeline command (e.g., `uv run run_teaser_pipeline.py ...`).
3. **Detach safely**: Press `Ctrl+B`, let go, and then press `D`. 
   You will drop back to your normal terminal. You can now safely close your laptop or completely log out!
4. **Return tomorrow**: When you log back in, type:
   ```bash
   tmux attach -t overnight_opt
   ```
   You will instantly pop back into the terminal exactly where you left off.

### Monitoring Live Progress Online
While the script is running inside `tmux`, you can open a *second* terminal and launch the interactive web dashboard:
```bash
uv run optuna-dashboard sqlite:///results_trials200_trees30/teaser_opt.db --host 0.0.0.0 --port 8080
```
Open `http://<YOUR_IP>:8080` in your web browser to watch live, interactive graphs of the optimization converging!

---

## 👁️ 4. Visual Debugging

If you want to actually *see* the math working, you can use the custom visualization script we built: `visualize_marker_error.py`.

This script loads two raw point clouds, uses TEASER++ to align them, and draws the exact Euclidean Error distance so you can see how far off the algorithm was.

```bash
uv run visualize_marker_error.py
```

**Legend:**
- 🔵 **Blue Tree**: The Target tree (this never moves).
- 🟡 **Yellow Tree**: The Source tree *after* TEASER++ rotated and shifted it.
- 🟢 **Green Ball**: The true, mathematically perfect ground-truth location of the physical marker.
- 🔴 **Red Ball**: Where TEASER++ guessed the marker should be.
- 🔴 **Red Line**: The actual Error Distance that Optuna is trying to minimize.

---

## 🛠️ 5. Manual GUI Tools

This toolkit also contains various graphical tools for manual annotation and dataset building. 

### Annotation Workflow (`Annotator.py`)
1. **Browse Folder**: Select the dataset folder containing the PLY files.
2. **Pick Points (Stage 1)**: In the 3D Viewer, use **Shift + Left Click** to pick exactly **two points on the same branch**:
   - **1st Point**: The exact pruning location.
   - **2nd Point**: Any point on the same branch (used as a seed to identify the cluster).
   - Press **Q** to generate the virtual gripper.
3. **Pilot the Gripper (Stage 2)**: A first-person review window opens. Use `WASD`/`RF` to pilot the cuboid into position with full 6-DOF control. Press **C** to confirm the cut-plane.
4. **Review Cluster (Stage 3)**: The clustered branch is displayed in orange. Press **C** to accept the cluster and save the annotation to a JSON file.

### Reconstruction Labeling (`ReconstructionLabeler.py`)
A tool for visually reviewing the quality of merged point-cloud reconstructions. We specifically engineered this viewer for long labeling sessions by focusing on ergonomics and eye strain reduction.
1. Select the root dataset folder.
2. For each tree, view the ICP reconstruction (`I`), the TEASER reconstruction (`T`), or overlay both (`Enter`).
   - **Ergonomic Viewing**: The 3D viewer uses a darker, non-red color palette designed specifically to prevent eye strain.
   - **Enhanced Depth Perception**: The viewer renders point clouds with a lightweight, non-intensive shadow effect to make organic branch textures easier to read.
3. Assign Labels: Press `T` (Good), `F` (Bad), or `U` (Unsure).
4. Press `N` to jump to the next unlabeled tree. The dynamic progress bar will instantly update to reflect your labeling status.

### Filtering & Preprocessing (`FilterExplorer.py` / `SceneLabeler.py`)
- **FilterExplorer.py**: A GUI tool to browse artifact-labeled point clouds and apply modular flying-pixel/outlier filters. Features a mathematically sound angle-based shadow point filter.
  - **Selective Filtering Workflow**: When you run the filter, the GUI allows you to select a specific label. The algorithm will strictly filter files matching that label, while seamlessly copying all remaining unlabeled files over, perfectly preserving your original directory structure (saving the output to an `Archive_Filtered` folder).
- **SceneLabeler.py**: A standalone rapid keyboard-driven tool for assigning high-level scene categories (e.g., "Grass", "Artifact") to entire `.ply` scenes.

---

## Installation

The application requires **Python 3.10+**.

Using `uv` (recommended):

```bash
# Sync all dependencies from pyproject.toml into a local virtual environment
uv sync

# Run any of the applications
uv run Annotator.py
```

> **Platform Note:** Open3D only provides pre-built wheels for **64-bit Windows** (`AMD64`) and **64-bit Linux** (`x86_64`). Running on 32-bit systems or macOS is not supported.

## Running via Docker (Linux)

For a fully isolated environment that avoids complex system dependencies (especially Qt/X11 requirements), you can use the provided `Dockerfile` and `run_docker.sh` wrapper script. 

The `run_docker.sh` script automatically:
1. Builds the Docker image.
2. Detects and enables NVIDIA GPU support if available.
3. Forwards your X11 display so the GUI renders directly on your host machine.
4. Mounts your dataset folder into the container.

### How to use:

```bash
# Usage: ./run_docker.sh <SCRIPT_TO_RUN> [path/to/dataset]

# Example 1: Run the main annotator with the default example_data
./run_docker.sh Annotator.py

# Example 2: Run a specific tool and mount your custom dataset folder
./run_docker.sh SceneLabeler.py ./Archive
```

Available GUI scripts supported by this container include `Annotator.py`, `SceneLabeler.py`, and `FilterExplorer.py`.

## Windows Executable
Standalone Windows executables can be built using the provided `build_windows.bat` script. This bundles the Python runtime and all heavy dependencies into a single, highly efficient portable folder (`builtApplication\PointCloudTools`), requiring no installation by end users.

By modifying the `PointCloudBranchPruneAnnotator.spec` file, you can easily configure which scripts are built (e.g., `Annotator.py`, `FilterExplorer.py`). They will all compile into this same `PointCloudTools` folder and share the large dependencies, giving you additional executables without multiplying disk space usage!
