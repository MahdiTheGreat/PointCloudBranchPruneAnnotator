# Annotator

## Overview
This application is a toolkit designed to annotate 3D point clouds of trees for robotic pruning tasks. It processes `.ply` files by clustering individual branches on-the-fly and allows users to interactively annotate pruning points per branch using a first-person 3D gripper simulator.

It is a modified, modernized version of the original annotation tool from the paper **"3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)**. The workflow is folder-based: all PLY files in a dataset folder are annotated together, and each PLY file's annotations are saved to a separate `.json` file with the same base name (e.g., `tree_1.ply` → `tree_1.json`).

---

## Single-Script Architecture

### `Annotator.py` — Interactive Annotation App
The main GUI application. Select a dataset folder, pick which PLY files to annotate, pilot a virtual gripper to confirm pruning poses, and save structured annotations to per-file JSON files. Supports viewing, editing, and deleting annotations per file. Clustering is performed on-the-fly per annotation, so no pre-clustering step is required.

---

## Features
- **On-the-fly Clustering**: Clusters are detected automatically when confirming a pruning location. The default algorithm is a **Radius Graph** (connected-components); DBSCAN is available as a legacy alternative.
- **Folder-Based Workflow**: Browse a folder and see all PLY files with their annotation status (Ready or Annotated).
- **First-Person Gripper Piloting**: The review stage acts like a flight simulator — pilot the cuboid into position with full 6-DOF control.
- **Annotation Management**: Open a dialog per file to view, delete individual annotations, or clear all annotations for that file.
- **Structured JSON Output**: Each PLY file gets its own `.json` file containing pruning point index, cut-plane transformation matrix, and branch point indices.
- **Dynamic Parameter Scaling**: Clustering radius is auto-tuned to the file's point density (median nearest-neighbour distance × a user-adjustable multiplier).

---

## Requirements

The application requires Python 3.8+ and the following packages:
- `numpy`
- `open3d`
- `scikit-learn`
- `scipy`
- `PyQt5`

---

## Installation

Using `uv` (recommended):

```bash
# Create a virtual environment and install dependencies
uv venv
uv pip install numpy open3d scikit-learn scipy PyQt5
```

---

## Windows Executable

A standalone Windows executable can be built using the provided `build_windows.bat` script. This script uses **PyInstaller** (`--onedir` flag) to bundle the Python runtime and all dependencies (like Open3D and PyQt5) into a single folder (`dist\PointCloudBranchPruneAnnotator`).

**Important Notes for Windows:**
- **No Installation Required:** End users do not need to install Python or any dependencies to run the built `.exe`.
- **System Requirements:** The application is built for 64-bit systems and requires a modern Windows OS (Windows 8.1/10/11) along with basic OpenGL graphics drivers for the 3D viewer.
- **C++ Redistributable:** In rare cases on fresh Windows installations, users may need to install the Microsoft Visual C++ Redistributable if the bundled DLLs are not sufficient.

---

## Usage

```bash
uv run Annotator.py [optional_folder_path]
```

If a folder path is provided as a command-line argument it is loaded immediately on startup.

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
7. **Review Cluster (Stage 3)**: If confirmed in Stage 2, the DBSCAN cluster is displayed in orange.
   - Press **C** to accept the cluster and save the annotation.
   - Press **X** to reject the cluster and return to Stage 2 to reposition the cuboid.

---

## Under the Hood: Smart Logic & Efficiencies

To make the annotation process robust and seamless across point clouds of varying densities, the application uses several smart calculations under the hood:

### 1. Interactive Dynamic Parameter Scaling
Every time a file is loaded the application measures the **median** nearest-neighbour distance across all points. This median (rather than the mean) is robust to isolated noise/outlier points that would otherwise inflate the threshold. The UI exposes a multiplier so you can tune the effective radius — a multiplier of 2.5 means the clustering radius is exactly 2.5× the median point spacing, guaranteeing robust results regardless of scan density.

### 2. Graph-Based Branch Clustering
The primary clustering mechanism is a **Radius Graph** (connected-components), with DBSCAN available as a legacy alternative:
1. **Graph Construction**: The algorithm creates a graph connecting any two points closer than the radius threshold, preventing the cluster from leaping across gaps between adjacent branches.
2. **Connected Components**: The virtual cuboid severs the branch from the trunk via half-space exclusion. The algorithm then floods out from the seed point through the graph, stopping precisely at the cut-plane and cleanly isolating the target branch.

### 3. Half-Space Exclusion (Clean Cuts)
Before running the clusterer, the application masks out the entire half-space on the opposite side of the cut-plane from the seed point. Points that fall exactly *on* the cut-plane are also excluded, preventing any cross-cut bleed. To strictly enforce a deterministic Z-axis direction in the output data, if the seed point itself is mathematically detected to lie perfectly flat on the cut-plane, a warning dialog blocks the operation (even if you attempt to "Skip" the cluster) and forces you to reposition the cuboid.

### 4. Overhead Edge-On Viewing
Pressing the **T** key in Stage 2 snaps the camera to look directly *down* at the center of the gripper from above. Because the virtual cut-plane is so thin, viewing it edge-on makes it appear as a sharp line cutting across the branch, allowing easy verification of the cut angle.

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
| `transformation_matrix` | 4x4 matrix capturing the precise position and orientation of the cut-plane cuboid. The Z-axis is strictly enforced to point outwards toward the pruned branch. |
| `branch_point_count` | Number of points in the annotated branch cluster |
| `branch_point_indices` | List of point indices in the branch cluster |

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
