# 3BOT: Point Cloud Branch Prune Annotator Toolkit

## Overview
This application is a comprehensive toolkit designed to process, register, filter, and annotate 3D point clouds of trees for robotic pruning tasks. 

It is a modernized, expanded version of the original annotation tool from the paper **"3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)**. The workflow is folder-based, covering the entire pipeline from raw sensor captures to final annotated pruning points.

---

## Toolkit Architecture

The toolkit is divided into four main stages of the pipeline: Filtering, Registration, Optimization/Evaluation, and Annotation.

### 1. Filtering & Preprocessing
- **`FilterExplorer.py`**: A GUI tool to browse artifact-labeled point clouds, apply modular flying-pixel/outlier filters, and compare results side-by-side in Open3D. Uses a mathematically sound angle-based shadow point filter.
- **`ArchiveValidator.py`**: A utility script to compare directory structures and validate that the dataset is intact (e.g., checking if all files in the raw dataset exist in the filtered dataset).

### 2. Registration & Reconstruction
- **`createOnePCDfromMultiplePLYs_Helios_Teaser.py`**: The core reconstruction script. It reads raw Time-of-Flight (ToF) `.ply` captures of a single tree and registers them together into unified merged point clouds. It outputs two independent reconstructions per tree: one using TEASER++ (global registration) and one using ICP (local refinement).

### 3. Registration Optimization & Evaluation
- **`run_teaser_pipeline.py`**: The master orchestration script. Automatically chains together the 5-phase optimization workflow (Optimization, Validation, Testing, Baseline Comparison, and Archiving) allowing for fully automated overnight training.
- **`MarkerExtractor.py`**: Detects physical fiducial marker centroids from Helios ToF PLY point clouds. These spherical markers act as physical ground-truth reference points for registration accuracy.
- **`TeaserOptimizer.py`**: Uses Optuna (Bayesian TPE search) to optimize TEASER++ hyperparameters by minimizing the marker registration error on a held-out validation set.
- **`TeaserEvaluator.py`**: Compares different registration methods (Optimized TEASER++, Stock TEASER++, and RANSAC+ICP) on regular marker-free captures, evaluating inlier fitness, RMSE, correspondence set size, and processing time.

### 4. Annotation & Labeling (GUI Tools)
- **`Annotator.py`**: The main GUI application for pruning point annotations. Features on-the-fly branch clustering, first-person 3D gripper simulation, and structured JSON output per tree.
- **`SceneLabeler.py`**: A standalone rapid keyboard-driven tool for assigning high-level scene categories (e.g., "Grass", "Artifact") to entire `.ply` scenes.
- **`ReconstructionLabeler.py`**: A GUI tool for visually reviewing and labeling the quality of the merged point-cloud reconstructions. It allows users to quickly flip between, overlay, and evaluate the TEASER++ vs. ICP outputs, assigning binary labels to each.

---

## Installation

The application requires **Python 3.10+** and the following packages: `numpy`, `open3d`, `scikit-learn`, `scipy`, `PyQt5`, `optuna` (for optimization), and `teaserpp_python` (for registration).

Using `uv` (recommended):

```bash
# Sync all dependencies from pyproject.toml into a local virtual environment
uv sync

# Run any of the applications
uv run Annotator.py
```

> **Platform Note:** Open3D only provides pre-built wheels for **64-bit Windows** (`AMD64`) and **64-bit Linux** (`x86_64`). Running on 32-bit systems or macOS is not supported.

---

## Usage Workflows

You can run any of the tools locally using `uv` or inside an isolated container using Docker (`./run_docker.sh <SCRIPT_NAME>`).

### Annotation Workflow (`Annotator.py`)
1. **Browse Folder**: Select the dataset folder containing the PLY files.
2. **Pick Points (Stage 1)**: In the 3D Viewer, use **Shift + Left Click** to pick exactly **two points on the same branch**:
   - **1st Point**: The exact pruning location.
   - **2nd Point**: Any point on the same branch (used as a seed to identify the cluster).
   - Press **Q** to generate the virtual gripper.
3. **Pilot the Gripper (Stage 2)**: A first-person review window opens. Use `WASD`/`RF` to pilot the cuboid into position with full 6-DOF control. Press **C** to confirm the cut-plane.
4. **Review Cluster (Stage 3)**: The clustered branch is displayed in orange. Press **C** to accept the cluster and save the annotation to a JSON file.

### Reconstruction Labeling (`ReconstructionLabeler.py`)
1. **Browse Folder**: Select the root dataset folder.
2. **Review Reconstructions**: For each tree, you can view the ICP reconstruction (`I`), the TEASER reconstruction (`T`), or overlay both (`Enter`). 
3. **Assign Labels**: In the 3D viewer, press `T` (True/Good), `F` (False/Bad), or `U` (Unknown/Unsure).
4. **Fast Navigation**: Press `N` to jump to the next unlabeled tree. State and window positions are automatically saved.

### Scene Labeling (`SceneLabeler.py`)
Quickly assign full-scene labels to raw captures to build filtering datasets. Double-click a file to open it, and press `G` (Grass), `A` (Artifact), `B` (Both), or `N` (None).

---

## Under the Hood: Smart Logic & Efficiencies

### 1. Graph-Based Branch Clustering (`Annotator.py`)
The primary clustering mechanism is a **Radius Graph** (connected-components). The virtual cuboid severs the branch from the trunk via half-space exclusion. The algorithm then floods out from the seed point through the graph, stopping precisely at the cut-plane and cleanly isolating the target branch. It uses **Dynamic Parameter Scaling** (auto-tuning the clustering radius based on the median nearest-neighbour distance of the specific file).

### 2. Flying Pixel Artifacts & Shadow Points Filter (`FilterExplorer.py`)
Shadow points (flying pixels) are common physical artifacts in Time-of-Flight sensors appearing at depth discontinuities. We implemented an **Angle-based Shadow Points Filter**:
- **Real Surfaces** face the camera (normal vector is parallel to the viewing ray).
- **Flying Pixels** stretch outwards (normal vector is nearly perpendicular to the viewing ray).
By computing the dot product between the normalized viewing ray and the surface normal, we filter out points whose normals are perpendicular to the sensor, successfully removing flying pixels purely by their geometric angle. Normals are computed rapidly on-the-fly using PCA (Principal Component Analysis).

### 3. Bayesian Hyperparameter Optimization (`TeaserOptimizer.py`)
Instead of relying on arbitrary default parameters, we use physical fiducial markers (spheres) placed in the scene as geometric ground truth. **Optuna** drives hundreds of registration trials, adjusting TEASER++ parameters (like `noise_bound` and `cbar2`), and evaluates them by measuring the Euclidean distance between the aligned markers.

---

## Windows Executable
A standalone Windows executable can be built using the provided `build_windows.bat` script. This uses PyInstaller to bundle the Python runtime and all dependencies into a single portable folder (`dist\PointCloudBranchPruneAnnotator`), requiring no installation by end users.
