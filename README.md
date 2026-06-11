# PointCloudBranchPruneAnnotator

## Overview
This application is a two-script toolkit designed to annotate 3D point clouds of trees for robotic pruning tasks. It processes `.ply` files by clustering individual branches using the DBSCAN algorithm and allows users to interactively annotate pruning points per branch using a first-person 3D gripper simulator.

It is a modified, modernized version of the original annotation tool from the paper **"3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)**. The workflow is folder-based: all PLY files in a dataset folder are clustered and annotated together, and all annotations are saved in a single shared `annotations.json` file.

---

## Two-Script Architecture

### 1. `clusterPly.py` — Batch Clustering (run first)
This standalone CLI script scans a folder, runs DBSCAN on every `.ply` file it finds, and saves the resulting cluster labels as a companion `.npz` file alongside each PLY. This pre-computation step means the main app never needs to wait for clustering.

### 2. `PointCloudBranchPruneAnnotator.py` — Interactive Annotation App
The main GUI application. Select a dataset folder, pick which PLY files to annotate, pilot a virtual gripper to confirm pruning poses, and save structured annotations to a shared JSON file. Supports viewing, editing, and deleting annotations per file.

---

## Features
- **Batch DBSCAN Clustering**: Pre-cluster an entire folder of PLY files in one command.
- **Folder-Based Workflow**: Browse a folder and see all PLY files with their annotation status (Ready, Annotated, or Missing Clusters).
- **Color-Coded Branches**: Each DBSCAN cluster is assigned a unique color. Noise points are dark grey.
- **First-Person Gripper Piloting**: The review stage acts like a flight simulator — the camera is physically attached to the gripper as you pilot it into position with full 6-DOF control.
- **Cluster Validation**: Both picked points must belong to the same branch cluster or the annotation is rejected.
- **Annotation Management**: Open a dialog per file to view, delete individual annotations, or clear all annotations for that file.
- **Structured JSON Output**: All annotations across the folder are stored in a single `annotations.json` containing pruning point coordinates, cluster IDs, branch point lists, and the 4×4 gripper transformation matrix.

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

## Usage

### Step 1: Cluster all PLY files in a folder

```bash
uv run clusterPly.py /path/to/dataset_folder
```

This creates a `<stem>_clusters.npz` file alongside each `.ply`. This step only needs to be run once per folder (or re-run after adding new PLY files).

You can also cluster a single file:
```bash
uv run clusterPly.py /path/to/single_file.ply
```

### Step 2: Run the Annotation App

```bash
uv run PointCloudBranchPruneAnnotator.py [optional_folder_path]
```

If a folder path is provided as a command-line argument it is loaded immediately on startup.

---

## Annotation Workflow

1. **Browse Folder**: Click "Browse Folder…" to select the dataset folder.
2. **File List**: The list shows every `.ply` file with one of three statuses:
   - `○ Ready` — clusters exist, no annotations yet.
   - `✅ Annotated` — has one or more saved annotations.
   - `⚠️ Missing clusters` — `.npz` file absent; run `clusterPly.py` first.
3. **Annotate a File**: Select a ready/annotated file and click "Annotate Selected File".
4. **Pick Points (Stage 1)**: In the 3D Viewer:
   - **Shift + Left Click** to pick exactly **two points on the same branch**:
     - **1st Point** — The exact pruning location.
     - **2nd Point** — Any point on the same coloured branch (used to identify the cluster).
   - Press **Q** or **Escape** to generate the virtual gripper.
   - Press **Q** with **0 picks** to finish and close this file's session.
5. **Pilot the Gripper (Stage 2)**: A first-person review window opens. The camera is locked onto the gripper. A cyan sphere marks the original pruning point.
6. **Save, Discard, or Toggle View**: 
   - Press **C** to confirm (saves pose to JSON).
   - Press **X** to discard and retry.
   - Press **T** to toggle camera tracking (detaches camera to allow free-viewing while piloting).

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
| Confirm & Save | C |
| Discard & Retry | X |
| Toggle Camera Tracking | T |

---

## Output Format

All annotations are saved in `<dataset_folder>/annotations.json`:

```json
{
  "folder": "/path/to/dataset_folder",
  "dbscan_eps": 0.02,
  "dbscan_min_samples": 10,
  "files": {
    "tree_1.ply": {
      "n_clusters": 77,
      "dbscan_eps": 0.02,
      "dbscan_min_samples": 10,
      "annotations": [
        {
          "annotation_id": 1,
          "pruning_point": {
            "point_index": 71560,
            "coordinates_xyz": [-0.019, -0.27, -0.8]
          },
          "gripper_transform": [
            [1.0, 0.0, 0.0, -0.019],
            [0.0, 1.0, 0.0, -0.27],
            [0.0, 0.0, 1.0, -0.8],
            [0.0, 0.0, 0.0,  1.0]
          ],
          "branch_cluster_id": 21,
          "branch_point_count": 11659,
          "branch_points": [
            {"point_index": 71561, "coordinates_xyz": [-0.019, -0.271, -0.8]}
          ]
        }
      ]
    }
  }
}
```

### Field Descriptions

| Field | Description |
|-------|-------------|
| `pruning_point.point_index` | Zero-based index of the pruning point in the original `.ply` point array |
| `pruning_point.coordinates_xyz` | XYZ position of the pruning point in metres |
| `gripper_transform` | 4×4 homogeneous transformation matrix encoding the final gripper pose: top-left 3×3 = rotation (right/up/fwd axes), top-right 3×1 = translation (gripper centre position) |
| `branch_cluster_id` | DBSCAN cluster ID of the annotated branch |
| `branch_point_count` | Number of points in the annotated branch cluster |
| `branch_points` | List of every point index + coordinate in the branch cluster |

---

## Related Work

Based on the dataset annotation workflow from:
> *"3BOT: A Dataset for Robotic Pruning of Trees"* — Sensors, 2025
