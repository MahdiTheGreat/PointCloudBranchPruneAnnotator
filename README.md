# Annotator

## Overview
This application is a toolkit designed to annotate 3D point clouds of trees for robotic pruning tasks. It processes `.ply` files by clustering individual branches on-the-fly and allows users to interactively annotate pruning points per branch using a first-person 3D gripper simulator.

It is a modified, modernized version of the original annotation tool from the paper **"3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)**. The workflow is folder-based: all PLY files in a dataset folder are annotated together, and each PLY file's annotations are saved to a separate `.json` file with the same base name (e.g., `tree_1.ply` → `tree_1.json`).

---

## Toolkit Architecture

### `Annotator.py` — Interactive Annotation App
The main GUI application for pruning point annotations. Select a dataset folder, pick which PLY files to annotate, pilot a virtual gripper to confirm pruning poses, and save structured annotations to per-file JSON files. Supports viewing, editing, and deleting annotations per file. Clustering is performed on-the-fly per annotation, so no pre-clustering step is required.

### `SceneLabeler.py` — Scene Labeling App
A standalone tool designed specifically for assigning high-level categories (e.g., "Grass", "Artifact") to entire `.ply` scenes. It recursively traverses target folders (`Filtered__noGrass`), discovers all `.ply` files, and allows extremely rapid keyboard-driven labeling. All scene-level labels are centralized in a single `scene_labels.json` file.

### `scratch/verify_labels.py` — Verification Script
A utility script that randomly samples 20 labeled scenes from `scene_labels.json` and plays them back in a 3D viewer, clearly displaying the assigned label so you can manually verify your dataset.

---

## Features
- **On-the-fly Clustering**: Clusters are detected automatically when confirming a pruning location. The default algorithm is a **Radius Graph** (connected-components); DBSCAN is available as a legacy alternative.
- **Folder-Based Workflow**: Browse a folder and see all PLY files with their annotation status (Ready or Annotated).
- **First-Person Gripper Piloting**: The review stage acts like a flight simulator — pilot the cuboid into position with full 6-DOF control.
- **Annotation Management**: Open a dialog per file to view, delete individual annotations, or clear all annotations for that file.
- **Structured JSON Output**: Each PLY file gets its own `.json` file containing pruning point index, cut-plane transformation matrix, and branch point indices.
- **Dynamic Parameter Scaling**: Clustering radius is auto-tuned to the file's point density (median nearest-neighbour distance × a user-adjustable multiplier).
- **Cross-Platform**: Runs natively on **Windows** (64-bit) and **Linux** (x86_64). A standalone Windows `.exe` can also be built with the included `build_windows.bat`.

---

## Requirements

The application requires **Python 3.10+** and the following packages:
- `numpy`
- `open3d`
- `scikit-learn`
- `scipy`
- `PyQt5`

> **Platform Note:** Open3D only provides pre-built wheels for **64-bit Windows** (`AMD64`) and **64-bit Linux** (`x86_64`). Running on 32-bit systems or macOS is not supported.
>
> The naming here is a known historical quirk: Python reports `AMD64` for *all* 64-bit x86 CPUs on Windows (Intel included), because AMD invented the 64-bit x86 extension and the name was baked into Windows tooling before Intel adopted it. Similarly, Python reports `win32` as the platform identifier on all versions of Windows — both 32-bit and 64-bit — because the core Windows API has been called "Win32" since Windows 95.

---

## Installation

Using `uv` (recommended):

```bash
# Sync all dependencies from pyproject.toml into a local virtual environment
uv sync

# Run the application
uv run Annotator.py
```

Alternatively, using `pip`:

```bash
pip install numpy open3d scikit-learn scipy PyQt5
python Annotator.py
```

---

## Windows Executable

A standalone Windows executable can be built using the provided `build_windows.bat` script. This script uses **PyInstaller** (`--onedir` flag) to bundle the Python runtime and all dependencies (like Open3D and PyQt5) into a single folder (`dist\PointCloudBranchPruneAnnotator`).

**Important Notes for Windows:**
- **No Installation Required:** End users do not need to install Python or any dependencies to run the built `.exe`.
- **System Requirements:** The application requires a **64-bit Windows** system (Windows 10 or Windows 11) and basic OpenGL graphics drivers for the 3D viewer.
- **Build Machine Matters:** PyInstaller executables are forward-compatible but not always backward-compatible with older Windows versions. Build on the **oldest Windows version you intend to support** (e.g., build on Windows 10 to guarantee it runs on both Windows 10 and 11).
- **C++ Redistributable:** In rare cases on fresh Windows installations, users may need to install the Microsoft Visual C++ Redistributable if the bundled DLLs are not sufficient.

---

## Usage

You can run any of the tools locally using `uv` or inside an isolated container using Docker.

### Local Execution
```bash
uv run Annotator.py [optional_folder_path]
uv run SceneLabeler.py [optional_folder_path]
uv run FilterExplorer.py [optional_folder_path]
```

### Docker Execution
The `run_docker.sh` wrapper script automatically builds the image, passes through your X11 display (for the GUI), mounts your dataset folder into the container, and enables NVIDIA GPU acceleration if available.

```bash
./run_docker.sh <SCRIPT_NAME> [path_to_dataset]
```

**Examples:**
```bash
./run_docker.sh Annotator.py
./run_docker.sh SceneLabeler.py ./Archive
./run_docker.sh FilterExplorer.py ./Archive
```

If a dataset folder path is provided as the second argument, it is automatically mounted into the container and loaded by the tool on startup.

---

## Annotation Workflow

1. **Browse Folder**: Click "Browse Folder…" to select the dataset folder.
2. **File List**: The list shows every `.ply` file with one of two statuses:
   - `○ Ready` — no annotations yet.
   - `✅ Annotated` — has one or more saved annotations.
3. **Annotate a File**: Select a ready/annotated file and click "Annotate Selected File".
4. **Pick Points (Stage 1)**: In the 3D Viewer:
   - **Shift + Left Click** to pick exactly **two points on the same branch**:
     - **1st Point** — The exact pruning location.
     - **2nd Point** — Any point on the same coloured branch (used to identify the cluster).
   - Press **Q** or **Escape** to generate the virtual gripper.
   - Press **Q** with **0 picks** to finish and close this file's session.
5. **Pilot the Gripper (Stage 2)**: A first-person review window opens. The camera can be moved independently from the gripper. A solid orange sphere marks the original pruning point, and a solid cyan/blue sphere marks the seed point. Additionally, a **solid blue arrow** protruding from the center of the cuboid explicitly displays the Z-axis direction to help ensure it points toward the branch.
6. **Confirm, Discard, or Skip Cluster**:
   - Press **C** to confirm the cut-plane and proceed to cluster review.
   - Press **X** to discard and retry placing the cuboid.
   - Press **B** to accept the gripper placement but skip clustering entirely.
   - Press **T** to recenter the camera on the gripper.
7. **Review Cluster (Stage 3)**: If confirmed in Stage 2, the cluster is displayed in orange.
   - Press **C** to accept the cluster and save the annotation.
   - Press **X** to reject the cluster and return to Stage 2 to reposition the cuboid.

---

## Scene Labeler Workflow

1. **Browse Folder**: Run `uv run python SceneLabeler.py` and select the dataset root folder (e.g., `Archive`).
2. **File List**: The app scans for all `.ply` files inside folders named `Filtered__noGrass` and displays them.
3. **Open Viewer**: Double-click a file (or press `Enter`) to open the 3D Viewer.
4. **Assign Labels**:
   - `G` — Grass
   - `A` or `Enter` — Artifact
   - `B` — Both
   - `N` — None
   - `S` — Skip to next file
   - `Q` — Quit the viewer
5. **Fast GUI Labeling**: If you know the label from the filename, use the on-screen buttons or the identical keyboard shortcuts directly in the main GUI to skip the 3D viewer. Use `U` to jump to the next unlabeled file.
6. **Persistence**: The camera angle is saved between scenes, and all labels are automatically saved using relative paths into `scene_labels.json` in the root folder. You can also export to CSV.

---

## Under the Hood: Smart Logic & Efficiencies

To make the annotation process robust and seamless across point clouds of varying densities, the application uses several smart calculations under the hood:

### 1. Interactive Dynamic Parameter Scaling

Every time a file is loaded, the application measures the **median** nearest-neighbour (NN) distance across all points. The UI exposes a multiplier so you can tune the effective clustering radius — a multiplier of 2.5 means the clustering radius is exactly 2.5× the median NN distance.

**Why median instead of mean?** The median is robust to isolated noise and outlier points that would otherwise inflate the threshold significantly.

**Known limitation — non-uniform point clouds:** `compute_nearest_neighbor_distance()` returns the distance to each point's single nearest neighbour. On point clouds where density varies significantly (e.g., a very dense trunk scan combined with sparse outer branches), the *median* of these distances will be dominated by the densest region of the cloud. This causes the auto-computed radius to be **too small** for sparse branch sections, potentially causing the clusterer to fail to connect distant-but-connected points on those sections. If this happens:
- Increase the **Radius Mult** (or **Eps Mult**) spinner in the Clustering Settings panel to compensate.
- Or re-annotate after downsampling the dense region of the point cloud to make density more uniform.

### 2. Graph-Based Branch Clustering
The primary clustering mechanism is a **Radius Graph** (connected-components), with DBSCAN available as a legacy alternative:
1. **Graph Construction**: The algorithm creates a graph connecting any two points closer than the radius threshold, preventing the cluster from leaping across gaps between adjacent branches.
2. **Connected Components**: The virtual cuboid severs the branch from the trunk via half-space exclusion. The algorithm then floods out from the seed point through the graph, stopping precisely at the cut-plane and cleanly isolating the target branch.

### 3. Half-Space Exclusion (Clean Cuts)
Before running the clusterer, the application masks out the entire half-space on the opposite side of the cut-plane from the seed point. Points that fall exactly *on* the cut-plane are also excluded (using `<= 0` rather than `< 0`), preventing any cross-cut bleed.

To strictly enforce a deterministic Z-axis direction in the output data, the seed point proximity to the cut-plane is checked with an **epsilon tolerance** (`1e-6`) rather than an exact zero comparison. This correctly catches numerically near-zero cases that floating-point arithmetic would miss. If the seed is detected to be too close to the plane, a warning dialog blocks the operation and forces you to reposition the cuboid.

### 4. Right-Handed Transformation Matrix
The saved 4×4 transformation matrix always has a **right-handed** rotation component (determinant = +1). If the cuboid's raw Z-axis happens to point away from the branch (seed point on the wrong side), the app corrects this by flipping **both the X and Z columns** together. Flipping two columns preserves `det(R) = +1`, producing a valid rotation rather than a reflection.

### 5. Overhead Edge-On Viewing
Pressing the **T** key in Stage 2 snaps the camera to look directly *down* at the center of the gripper from above. Because the virtual cut-plane is so thin, viewing it edge-on makes it appear as a sharp line cutting across the branch, allowing easy verification of the cut angle.

### 6. Mutually Exclusive Labels & Hierarchical Annotation
During the clustering phase, the algorithm explicitly excludes any points that belong to previously saved annotations. This creates "invisible walls" that prevent the algorithm from bleeding into neighboring branches that have already been labeled, ensuring mutually exclusive instance labels.

**Hierarchical Annotation Strategy**: Because of this exclusion logic, you can annotate a tree hierarchically to solve difficult boundary problems. If a parent branch and a child branch merge smoothly, it can be difficult for the clustering algorithm to know where to stop. By annotating the smaller child branches *first*, those points become locked. Then, when you annotate the parent branch later, the clustering algorithm will naturally stop exactly at the boundary of the child branches since it is physically blocked from claiming those points.

---

## Controls

### Stage 1: 3D Picking Viewer
| Action | Control |
|--------|---------|
| Pick a point | Shift + Left Click |
| Undo last pick | Shift + Right Click |
| Generate gripper / End session | Q or Escape |
| Rotate view | Mouse drag |
| Zoom | Scroll wheel |
| Pan | Ctrl + drag |

### Stage 2: Gripper Review Viewer (First-Person Flight Sim)
| Action | Control |
|--------|---------|
| Pitch Up / Down | W / S |
| Yaw Left / Right | A / D |
| Roll CCW / CW | Q / E |
| Strafe Up / Down | Up / Down Arrow |
| Strafe Left / Right | Left / Right Arrow |
| Thrust Forward / Backward | R / F |
| Confirm & Proceed to Clustering | C |
| Discard & Retry | X |
| Skip Clustering & Save | B |
| Recenter Camera | T |

### Stage 3: Cluster Review Viewer
| Action | Control |
|--------|---------|
| Accept Cluster & Save | C |
| Reject Cluster & Reposition | X |

---

## Output Format

Annotations are saved in a separate `.json` file for each `.ply` file in the dataset folder. For example, `tree_1.ply` will generate `tree_1.json`:

```json
{
  "annotations": [
    {
      "annotation_id": 1,
      "transformation_matrix": [
        [1.0, 0.0, 0.0, -0.019],
        [0.0, 1.0, 0.0, -0.27],
        [0.0, 0.0, 1.0, -0.8],
        [0.0, 0.0, 0.0, 1.0]
      ],
      "branch_point_count": 14200,
      "branch_point_indices": [
        71560, 71561, 71562
      ]
    }
  ]
}
```

### Field Descriptions

| Field | Description |
|-------|-------------|
| `annotation_id` | Unique 1-based identifier for the annotation |
| `transformation_matrix` | 4×4 rigid-body matrix capturing the precise position and orientation of the cut-plane cuboid. The Z-axis is strictly enforced to point outward toward the pruned branch, and the rotation component is always right-handed (det = +1). |
| `branch_point_count` | Number of points in the annotated branch cluster (0 if clustering was skipped) |
| `branch_point_indices` | List of point indices in the branch cluster (empty list if clustering was skipped) |

---

## Validation & Testing

You can visually and mathematically validate your output JSON data using the included testing script:

```bash
uv run test_transformation.py --folder example_data
```

This script reads every `.ply` and `.json` pair in a folder, loads them into a single 3D window, and overlays all annotations simultaneously. It acts as a purely visual audit, allowing you to manually verify that the cut-planes align correctly with the branches and that the Z-axes point outward appropriately.

---

## Extending the App: Adding Custom Algorithms

The app uses a dynamic plugin architecture for clustering. There is no hardcoded list of algorithms; instead, the UI dynamically loads them at runtime using Python's subclass discovery (`BaseClustering.__subclasses__()`).

The base blueprint (`BaseClustering`) and the currently active built-in algorithms (`RadiusGraphClustering` and `DBSCANClustering`) are defined in `Annotator.py` starting around **line 197**.

To add a new algorithm, you do not need to touch the UI code. Simply subclass `BaseClustering` anywhere in `Annotator.py` (e.g., alongside the others):

```python
class MyNewClustering(BaseClustering):
    name = "My Custom Algorithm"

    def create_ui(self):
        # (Optional) Create and return a QWidget containing any tunable parameters.
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.addWidget(QLabel("My Parameter:"))
        self.spin = QDoubleSpinBox()
        layout.addWidget(self.spin)
        return page

    def get_kwargs(self, avg_dist: float):
        # (Optional) Read your UI parameters and return them as kwargs for cluster().
        return {
            "my_param": self.spin.value() * avg_dist
        }

    def cluster(self, points, seed_idx, exclude_mask, **kwargs):
        # Perform clustering and return a 1D array of indices belonging to the branch.
        my_param = kwargs.get("my_param", 0.05)
        # ... logic ...
        return kept_indices
```

The app will automatically discover your class on startup, add its `name` to the UI dropdown menu, display its parameter widget, and route data to its `.cluster()` method.

---

## Related Work

Based on the dataset annotation workflow from:
> *"3BOT: A Dataset for Robotic Pruning of Trees"* — Sensors, 2025

---

## Flying Pixel Artifacts & Shadow Points Filter

### What are Shadow Points in a Point Cloud?

Shadow points (also widely known in the industry as "flying pixels," "mixed pixels," or "ghost points") are common visual artifacts found in 3D point clouds. They appear as a streak, web, or "shadow" of fake data points floating in mid-air, typically stretching between the sharp edge of a foreground object and the background behind it.

### Why do they happen?

This is fundamentally a physical hardware limitation at depth discontinuities. 3D sensors, like Time-of-Flight (ToF) cameras and LiDAR, project light and measure the time or phase shift of the reflection.

* When the sensor points exactly at the sharp edge of a foreground object, a single pixel's field of view is split.
* Part of the light pulse hits the foreground object, while the rest travels past the edge and hits the background.
* The sensor receives reflected photons from two different distances for that single pixel.
* Because a single pixel can only output one depth value, the sensor mathematically averages the two returning signals. The resulting calculation places a false 3D point in the empty space between the foreground and the background.

### Filtering Approach

We implemented an **Angle-based Shadow Points Filter** in the Artifact Filter Explorer to counteract this. The concept relies on viewing geometry:
1. **Flying Pixels** form an artificial surface that stretches outwards from the camera. The normal vector ($\vec{n}$) of this surface is nearly perpendicular to the viewing ray ($\vec{v}$) connecting the camera origin to the point.
2. **Real Surfaces** face the camera, so their normal vectors point back towards the camera, meaning they are nearly parallel (or anti-parallel) to the viewing ray.

### Mathematical Formulation & Implementation Comparison
If we let $\hat{v}$ be the normalized viewing ray and $\hat{n}$ be the normalized surface normal, we compute the dot product:
$$|\hat{n} \cdot \hat{v}| = |\cos(\theta)|$$

- For **flying pixels**, the angle $\theta \approx 90^\circ$, so $|\hat{n} \cdot \hat{v}| \approx 0$.
- For **real surfaces**, the angle $\theta \approx 0^\circ$ or $180^\circ$, so $|\hat{n} \cdot \hat{v}| \approx 1$.

We filter out flying pixels by enforcing the threshold: **Keep points where $|\hat{n} \cdot \hat{v}| \ge \sin(\epsilon)$**, where $\epsilon$ is the **Removal Zone Half-Width** — the angular half-width of the band around 90° that is treated as artifact. The two expressions are equivalent:

$$|\hat{n} \cdot \hat{v}| \ge \sin(\epsilon) \iff |\theta - 90°| \ge \epsilon$$

So a value of $\epsilon = 10°$ removes all points whose normal is within 10° of being exactly perpendicular to the viewing ray (i.e., the band $80° \text{–} 100°$ is removed). The `sin` converts the degree parameter into the cosine domain in which the dot product lives.

When researching existing implementations of this filter, we found two main approaches:
* **Point Cloud Library (PCL - `shadowpoints.hpp`)**: Computes `abs(dot(normal, pt))`. **Crucially, it does not normalize the point vector.** This means its filtering value is actually $|\vec{v}| \cdot |\cos(\theta)|$. Consequently, the threshold becomes *distance-dependent*—a point 2 meters away requires twice the threshold of a point 1 meter away. This is a known mathematical quirk/flaw in PCL.
* **libpointmatcher (`Shadow.cpp`)**: Computes `abs(dot(normal, pt.normalized()))`. This correctly isolates the angular component ($\cos(\theta)$) and uses an angle-based threshold `eps = sin(maxAngle)`, ensuring distance-invariant filtering.

Our custom Open3D implementation in `FilterExplorer.py` follows the mathematically sound approach of `libpointmatcher`, successfully removing flying pixels purely by their geometric angle relative to the sensor origin.

---

### How Are Normals Computed? (They Are Not Stored in the File)

The PLY files in this dataset contain only `x`, `y`, `z` per point — there are no `nx`, `ny`, `nz` fields. Normals are **computed on the fly** inside `estimate_normals()` every time the filter runs.

Open3D uses the standard **PCA (Principal Component Analysis) on the local neighbourhood** method. For every point $p_i$, it:

1. **Finds the k nearest neighbours** using a KD-Tree (`knn` parameter, default 30).
2. **Computes the 3×3 covariance matrix** $\mathbf{C}$ of those neighbours' positions after subtracting their centroid $\bar{p}$:

$$\mathbf{C} = \frac{1}{k} \sum_{j=1}^{k} (p_j - \bar{p})(p_j - \bar{p})^\top$$

3. **Finds the eigenvector of the smallest eigenvalue** of $\mathbf{C}$. This is the direction of least spread — perpendicular to the locally fitted plane — and is the surface normal.

4. **Orients the sign** via `orient_normals_towards_camera_location()`, which flips any normal pointing away from the sensor so all normals consistently face the camera.

#### Why PCA Recovers the True Surface Normal

PCA on a set of points finds the axes of maximum spread. For points lying on a locally flat surface patch, the neighbours spread widely *in the plane of the surface* (two large eigenvalues) but hardly at all *perpendicular to it* (one tiny eigenvalue). The eigenvector of the smallest eigenvalue — the direction the surface is "thin" in — is exactly the surface normal:

| Eigenvalue | Eigenvector | Meaning |
|---|---|---|
| $\lambda_1$ (largest) | $\hat{e}_1$ | Primary in-plane direction (e.g., branch axis) |
| $\lambda_2$ (middle) | $\hat{e}_2$ | Secondary in-plane direction |
| $\lambda_3$ (smallest) | $\hat{e}_3$ | **Surface normal** — direction of minimum spread |

This is identical to fitting a plane to the neighbourhood by least squares — both methods produce the same normal vector. PCA does not invent the normal; it recovers the geometric surface normal from the statistical structure of the point positions.

#### Why This Breaks Down for Flying Pixels (and Why That Helps Us)

Flying pixels do not lie on any real surface. They are scattered in a wedge/fan shape radiating outward from the camera. Their neighbourhood has spread in the radial (depth) direction and the lateral direction, so the direction of minimum variance ends up pointing roughly **sideways to the camera ray**. Consequently:

- The estimated normal of a **flying pixel cluster** ends up nearly **perpendicular to the viewing ray** → small $|\cos\theta|$ → **removed** by the filter.
- The estimated normal of a **real branch surface** points roughly **back toward the camera** → large $|\cos\theta|$ → **kept** by the filter.

The filter exploits this structural difference in normal orientation to separate artifact from geometry without needing any confidence or intensity channel.

If a flying pixel is completely isolated and surrounded by real points, its local covariance will be dominated by the real surface neighbourhood, giving it a "real-looking" normal. Such isolated stray points may survive the shadow filter — this is where a secondary radius outlier removal pass is useful.

---

### Automatic Near-Field Noise Filtering

ToF sensors frequently capture internal reflections or raw lens noise exactly at or near the camera origin `(0, 0, 0)`. The `FilterExplorer.py` includes an automatic minimum origin distance filter to remove these without touching the branches. 

If the **Min Origin Distance (m) [0 = Auto]** parameter is left at `0.0`, the script dynamically detects the front edge of the branch in every scan:
1. It bins the point cloud into a 1D depth histogram radiating away from the camera.
2. It scans outward looking for the first "dense peak" (the start of the tree).
3. It sets a cutoff distance just in front of that peak, safely wiping out the near-field camera noise.

You can tune the exact behavior of this auto-detection using three exposed UI parameters:
- **Auto-Detect Bin Size (m)**: (Default: `0.05m`). The thickness of each depth slice used for the histogram analysis. `5cm` is highly optimized because it matches the physical thickness of a typical branch. Slices thinner than this spread points too thin to reliably trigger the density threshold, while thicker slices reduce the precision of the final cutoff distance.
- **Auto-Detect Peak Threshold (%)**: (Default: `1.0%`). How dense a depth layer needs to be before it is recognized as the "start of the tree". Camera noise near the origin is extremely sparse, while the physical tree is massively dense. A `1.0%` threshold acts as a robust separator that completely ignores the sparse ghost points but immediately triggers when hitting the solid matter of the tree. You should only need to lower this if scanning objects that are extremely far away or take up almost none of the camera's field of view.
- **Auto-Detect Safety Buffer (m)**: (Default: `0.15m`). The safety distance subtracted from the detected peak. Setting this to `0.15m` ensures the threshold is placed 15cm *in front* of the tree, creating a generous safe zone so that forward-sticking leaves or twigs are not accidentally deleted.
