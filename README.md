# Branch Clustering & Annotation Tool

## Overview
This application is designed to process 3D point clouds of trees or branches, segment individual branches using the DBSCAN clustering algorithm, and allow users to interactively annotate specific points on the branches in a 3D environment. 

It is a modified, modernized version of the original annotation tool from the paper **"3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)**. This new version directly reads `.ply` point cloud files, automatically clusters the branches, colors them differently for easy visualization, and outputs the picked coordinates to a structured JSON file.

## Features
- **Direct PLY Loading**: Load `.ply` point cloud files directly via the UI or command line.
- **DBSCAN Clustering**: Automatically groups points into distinct branches based on spatial proximity.
- **Color-Coded Branches**: Each detected branch is assigned a unique, visually distinct color. Noise points are colored dark grey.
- **Interactive 3D Viewer**: Uses Open3D's visualizer to allow users to interactively rotate, zoom, pan, and pick points on the point cloud.
- **JSON Output**: Selected points are saved alongside the original `.ply` file in a structured JSON format containing point indices, XYZ coordinates, and their associated cluster IDs.

## Requirements

The application requires Python 3.8+ and the following packages:
- `numpy`
- `open3d`
- `scikit-learn`
- `PyQt5`

## Installation

Using `uv` to create a virtual environment and install dependencies:

```bash
# Create a virtual environment with uv
uv venv

# Activate the virtual environment
# On Linux/macOS:
source .venv/bin/activate
# On Windows:
# .venv\Scripts\activate

# Install the required packages
uv pip install numpy open3d scikit-learn PyQt5
```

## Usage

You can run the application by executing the script. If you provide a `.ply` file as a command-line argument, it will load it automatically. Otherwise, you can use the "Browse..." button in the UI.

```bash
python3 branchClusteringApp.py [path_to_file.ply]
```

### Workflow

1. **Load a File**: Open a `.ply` point cloud file using the file dialog or by passing it as an argument.
2. **Adjust Parameters (Optional)**: 
   - **Epsilon (radius)**: The maximum distance between two samples for one to be considered as in the neighborhood of the other. Increase this if branches appear fragmented.
   - **Min. samples**: The number of samples (or total weight) in a neighborhood for a point to be considered as a core point. Increase this to ignore small noisy regions.
3. **Cluster Branches**: Click the **"Cluster Branches"** button to run the DBSCAN algorithm. The UI will show the number of detected branches.
4. **Annotate**: Click **"Start Annotation"** to enter the iterative annotation loop.
5. **Pick Points**: In the 3D viewer, hold **Shift + Left Click** to pick exactly two points:
   - **1st Point**: The Pruning Point.
   - **2nd Point**: A hint point anywhere on the target branch to identify the cluster.
6. **Review Gripper**: Press **Q** after picking the points to generate a simulated 3D gripper at the pruning point. A new window will open allowing you to inspect the gripper.
7. **Save & Next**: In the review window, press **C** to confirm the placement (saving the points to JSON) or **X** to discard and retry. The viewer will then reopen for the next branch. Press **Q** with 0 picks to finish the session.

### Controls in the 3D Viewer (Picking Step)
- **Shift + Left Click**: Pick a point.
- **Shift + Right Click**: Undo the last pick.
- **Q / Escape**: Confirm picks and proceed to the gripper review step.
- **Mouse Drag**: Rotate the point cloud.
- **Scroll Wheel**: Zoom in and out.
- **Ctrl + Mouse Drag**: Pan the view.

### Controls in the Review Viewer (Gripper Step)
- **W / S**: Pitch (Rotate around X-axis)
- **A / D**: Yaw (Rotate around Y-axis)
- **Q / E**: Roll (Rotate around Z-axis)
- **C**: Confirm gripper placement and save to JSON.
- **X**: Discard gripper placement and pick points again.

## Output Format

The output is saved as a JSON file (`<original_filename>_annotations.json`) with the following structure:

```json
{
  "ply_file": "tree_1_V_0075_merged_teaser.ply",
  "n_clusters": 5,
  "dbscan_eps": 0.02,
  "dbscan_min_samples": 10,
  "annotations": [
    {
      "point_index": 12345,
      "coordinates_xyz": [0.12, 1.45, -0.89],
      "cluster_id": 2
    }
  ]
}
```
