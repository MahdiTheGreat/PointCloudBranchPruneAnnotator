# Annotator

## Overview
This application is a toolkit designed to annotate 3D point clouds of trees for robotic pruning tasks. It processes `.ply` files by clustering individual branches using the DBSCAN algorithm on-the-fly and allows users to interactively annotate pruning points per branch using a first-person 3D gripper simulator.

It is a modified, modernized version of the original annotation tool from the paper **"3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)**. The workflow is folder-based: all PLY files in a dataset folder are annotated together, and all annotations are saved in a single shared `annotations.json` file.

---

## Single-Script Architecture

### `Annotator.py` — Interactive Annotation App
The main GUI application. Select a dataset folder, pick which PLY files to annotate, pilot a virtual gripper to confirm pruning poses, and save structured annotations to a shared JSON file. Supports viewing, editing, and deleting annotations per file. Clustering is performed on-the-fly per annotation, so no pre-clustering step is required.

---

## Features
- **On-the-fly DBSCAN Clustering**: Clusters are detected automatically when confirming a pruning location.
- **Folder-Based Workflow**: Browse a folder and see all PLY files with their annotation status (Ready or Annotated).
- **Color-Coded Branches**: Each DBSCAN cluster is assigned a unique color. Noise points are dark grey.
- **First-Person Gripper Piloting**: The review stage acts like a flight simulator — the camera is physically attached to the gripper as you pilot it into position with full 6-DOF control.
- **Cluster Validation**: Both picked points must belong to the same branch cluster or the annotation is rejected.
- **Annotation Management**: Open a dialog per file to view, delete individual annotations, or clear all annotations for that file.
- **Structured JSON Output**: All annotations across the folder are stored in a single `annotations.json` containing pruning point coordinates, cuboid center, cuboid rotation, and branch point indices.

---

## Requirements

The application requires Python 3.8+ and the following packages:
- `numpy`
- `open3d`
- `scikit-learn`
- `PyQt5`

---

## Installation

Using `uv` (recommended):

```bash
# Create a virtual environment and install dependencies
uv venv
uv pip install numpy open3d scikit-learn PyQt5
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
5. **Pilot the Gripper (Stage 2)**: A first-person review window opens. The camera can be moved independently from the gripper. A cyan sphere marks the original pruning point.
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

### 1. Dynamic Parameter Scaling
Instead of using hardcoded global values, the application calculates the point cloud's "resolution" every time a file is loaded by measuring the average nearest-neighbor distance. 
*(Note: The average nearest-neighbor calculation is currently hardcoded to $k=1$, meaning it only measures the distance to the single closest point. The scale multipliers below are also hardcoded).*
- The clustering radius (`DBSCAN_EPS`) is scaled to **2.5x** this average.
- The virtual shear thickness (`CUBOID_HEIGHT`) is scaled to **1.5x** this average.
This ensures the cuts are perfectly proportioned regardless of point density.

### 2. Half-Space Exclusion (Clean Cuts)
To guarantee that a pruning cut strictly isolates the chosen branch, the application throws away the rest of the tree before running DBSCAN!
It computes which side of the cut-plane the "seed point" sits on, and explicitly masks out the entire opposite half-space (the rest of the tree). This guarantees a perfectly sharp cluster edge at the cut-plane and significantly speeds up DBSCAN by feeding it fewer points.

### 3. Overhead Edge-On Viewing
Pressing the **T** key in Stage 2 snaps the camera to look directly *down* at the center of the gripper from above. Because the virtual cut-plane is so thin, looking at it directly from the side makes it appear as a sharp line cutting across your branch, allowing you to easily verify the exact angle of the cut.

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
  "dbscan_eps": 0.02,
  "dbscan_min_samples": 10,
  "cuboid_height": 0.0025,
  "cuboid_side": 0.04,
  "annotations": [
    {
      "annotation_id": 1,
      "pruning_point_index": 71560,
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
| `pruning_point.point_index` | Zero-based index of the pruning point in the original `.ply` point array |
| `pruning_point.coordinates_xyz` | XYZ position of the pruning point in metres |
| `cuboid_center` | XYZ position of the cut-plane cuboid centre |
| `cuboid_rotation` | 3x3 rotation matrix for the cuboid |
| `branch_point_count` | Number of points in the annotated branch cluster |
| `branch_point_indices` | List of point indices in the branch cluster |

---

## Related Work

Based on the dataset annotation workflow from:
> *"3BOT: A Dataset for Robotic Pruning of Trees"* — Sensors, 2025
