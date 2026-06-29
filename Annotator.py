"""
Annotator
=========
Folder-based annotation workflow:
  1. Select a folder containing PLY point cloud files.
  2. Select a file and click "Annotate" to open the 3-D picking viewer.
  3. Annotations are stored separately for each PLY file (same name as the PLY file and .json extension).
  4. Select an already-annotated file and click "Manage Annotations" to view,
     delete individual annotations, or clear all annotations for that file.

No pre-clustering required — clustering is performed on-the-fly per annotation.

Annotation workflow (per file)
-------------------------------
Each round in the 3-D viewer:
  Stage 1 — Point Picking:
    1. Shift + Left Click on the PRUNING POINT  (1st pick)
    2. Shift + Left Click on ANY POINT ON THE SAME BRANCH  (2nd pick / cluster seed)
    3. Press Q — a cut-plane cuboid is generated at the pruning point.

  Stage 2 — Cuboid Placement (first-person flight-sim view):
    Pilot the cuboid to the exact cut plane on the branch:
    • Orientation: W/S Pitch  |  A/D Yaw  |  Q/E Roll
    • Translation: Arrow Keys Strafe  |  R/F Thrust
    • Press C to confirm (runs clustering → Stage 3).  X to discard and retry.
    • Press B to skip clustering entirely (saves annotation with 0 branch points).

  Stage 3 — Cluster Review:
    • The clustered branch is highlighted in orange.
    • Press C to accept and save.  X to reject and reposition the cuboid.

  Press Q with 0 picks (Stage 1) to finish annotating the current file.

Based on:
  "3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)
"""

import sys
import os
import json
import copy
import datetime
from typing import Optional, Set, Tuple, List, Dict

# --- Redirect stdout and stderr to a log file AND terminal ---
try:
    class DualLogger(object):
        def __init__(self, filename, stream):
            self.terminal = stream
            self.log = open(filename, "a", encoding="utf-8")

        def write(self, message):
            if self.terminal is not None:
                try:
                    self.terminal.write(message)
                except Exception:
                    pass
            try:
                self.log.write(message)
                self.log.flush()
            except Exception:
                pass

        def flush(self):
            if self.terminal is not None:
                try:
                    self.terminal.flush()
                except Exception:
                    pass
            try:
                self.log.flush()
            except Exception:
                pass

    log_path = "annotator_app.log"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n\n--- App Started at {datetime.datetime.now()} ---\n")
        
    sys.stdout = DualLogger(log_path, sys.stdout)
    sys.stderr = DualLogger(log_path, sys.stderr)
except Exception as e:
    print(f"Failed to setup dual logging: {e}")
# ------------------------------------------------

# Force X11 (xcb) backend on GNOME Wayland (Linux only)
if sys.platform.startswith("linux"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    os.environ["XDG_SESSION_TYPE"] = "x11"
    os.environ["GDK_BACKEND"]      = "x11"
    if "WAYLAND_DISPLAY" in os.environ:
        del os.environ["WAYLAND_DISPLAY"]

import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN
from sklearn.neighbors import radius_neighbors_graph
from scipy.sparse.csgraph import connected_components
from abc import ABC, abstractmethod

from PyQt5.QtCore    import Qt, QSize
from PyQt5.QtGui     import QFont, QCloseEvent, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QGroupBox, QMessageBox, QProgressBar,
    QListWidget, QListWidgetItem, QDialog,
    QAbstractItemView, QFrame, QComboBox, QDoubleSpinBox, QSpinBox, QStackedWidget,
    QScrollArea, QSizePolicy
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DBSCAN_EPS         = 0.02       # fallback radius used only when avg point distance cannot be computed
DBSCAN_MIN_SAMPLES = 10         # minimum points per cluster (DBSCAN only)

# Cuboid (cut-plane) dimensions
CUBOID_HEIGHT = 0.0025          # fallback height along the branch axis; normally avg_dist * 1.5
CUBOID_SIDE   = 0.08            # square cross-section side length

# Display colours  (RGB in [0, 1])
COLOR_TREE         = np.array([0.55, 0.75, 0.35])   # all non-annotated points
COLOR_PAST_BRANCH  = np.array([0.20, 0.55, 0.55])   # previously annotated branches
COLOR_ACTIVE       = np.array([1.00, 0.60, 0.10])   # cluster found in current round

STATUS_READY     = "ready"      # no annotations yet
STATUS_ANNOTATED = "annotated"  # has at least 1 annotation

STATUS_ICONS = {
    STATUS_READY:     "○",
    STATUS_ANNOTATED: "✅",
}
STATUS_TIPS = {
    STATUS_READY:     "Ready to annotate",
    STATUS_ANNOTATED: "Has annotations — click Manage to review/delete",
}



# ---------------------------------------------------------------------------
# Cuboid geometry helpers
# ---------------------------------------------------------------------------

def _branch_axes(direction: np.ndarray):
    """Return an orthonormal frame (x_axis, y_axis, z_axis) where z points along *direction*."""
    dir_norm = np.linalg.norm(direction)
    z_axis   = direction / dir_norm if dir_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    helper   = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis   = helper - np.dot(helper, z_axis) * z_axis
    x_axis  /= np.linalg.norm(x_axis)
    y_axis   = np.cross(z_axis, x_axis)
    return x_axis, y_axis, z_axis


def create_cuboid_mesh(
    position: np.ndarray, direction: np.ndarray, height: float = CUBOID_HEIGHT, side: float = CUBOID_SIDE, R_matrix: np.ndarray = None
) -> o3d.geometry.TriangleMesh:
    if R_matrix is not None:
        R = R_matrix
    else:
        x_axis, y_axis, z_axis = _branch_axes(direction)
        R = np.column_stack((x_axis, y_axis, z_axis))

    s, h = side, height
    box  = o3d.geometry.TriangleMesh.create_box(width=s, height=s, depth=h)
    box.translate([-s / 2, -s / 2, -h / 2])
    box.paint_uniform_color([0.90, 0.30, 0.10])
    
    arrow = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=s * 0.015, cone_radius=s * 0.04, cylinder_height=s * 1.2, cone_height=s * 0.3
    )
    arrow.paint_uniform_color([0.0, 0.0, 1.0])
    box += arrow
    
    box.compute_vertex_normals()
    box.rotate(R, center=(0, 0, 0))
    box.translate(position)
    return box


def points_inside_cuboid(
    points: np.ndarray,
    center: np.ndarray,
    R: np.ndarray,          # 3x3 rotation matrix: columns = x, y, z axes of cuboid
    side: float = CUBOID_SIDE,
    height: float = CUBOID_HEIGHT,
) -> np.ndarray:
    """
    Boolean mask — True for every point strictly inside the oriented cuboid.
    Projects each point into the cuboid's local frame and checks half-extents.
    """
    rel        = points - center            # (N, 3)
    local      = rel @ R                    # project into cuboid frame
    inside     = (
        (np.abs(local[:, 0]) <= side   / 2) &
        (np.abs(local[:, 1]) <= side   / 2) &
        (np.abs(local[:, 2]) <= height / 2)
    )
    return inside


# ---------------------------------------------------------------------------
# On-the-fly clustering
# ---------------------------------------------------------------------------

class BaseClustering(ABC):
    name: str = "Unnamed Clustering"

    def create_ui(self) -> QWidget:
        """Create and return a QWidget containing the UI for this algorithm's parameters."""
        return QWidget()
        
    def get_kwargs(self, avg_dist: float) -> dict:
        """Read the UI parameters and return the kwargs needed for clustering."""
        return {}

    @abstractmethod
    def cluster(
        self,
        points: np.ndarray,
        seed_idx: int,
        exclude_mask: np.ndarray,
        **kwargs
    ) -> Optional[np.ndarray]:
        pass

class RadiusGraphClustering(BaseClustering):
    name = "Radius Graph (Recommended for Branches)"

    def create_ui(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Radius Mult:"))
        self.spin_mult = QDoubleSpinBox()
        self.spin_mult.setRange(0.1, 10.0)
        self.spin_mult.setSingleStep(0.1)
        self.spin_mult.setValue(4.0)
        self.spin_mult.setStyleSheet("background: #16213e; color: #e0e0e0;")
        layout.addWidget(self.spin_mult)
        layout.addStretch()
        return page

    def get_kwargs(self, avg_dist: float) -> dict:
        return {"eps": avg_dist * self.spin_mult.value()}

    def cluster(self, points: np.ndarray, seed_idx: int, exclude_mask: np.ndarray, **kwargs) -> Optional[np.ndarray]:
        if exclude_mask[seed_idx]: return None
        eps = kwargs.get("eps", DBSCAN_EPS)
        kept_indices = np.where(~exclude_mask)[0]
        kept_points  = points[kept_indices]
        print(f"  [RadiusGraph] eps={eps:.5f}")
        print(f"  [RadiusGraph] Building graph for {len(kept_points):,} points (after masking).")
        graph = radius_neighbors_graph(kept_points, radius=eps, mode='connectivity', include_self=True, n_jobs=-1)
        print(f"  [RadiusGraph] Finding connected components...")
        n_components, labels = connected_components(csgraph=graph, directed=False, return_labels=True)
        print(f"  [RadiusGraph] Found {n_components:,} independent components in the graph.")
        # kept_indices is always sorted ascending (np.where on a boolean array guarantees this),
        # so np.searchsorted is valid here. The guard on the next line catches any miss.
        seed_kept_pos = np.searchsorted(kept_indices, seed_idx)
        if seed_kept_pos >= len(kept_indices) or kept_indices[seed_kept_pos] != seed_idx: return None
        seed_label = labels[seed_kept_pos]
        result = kept_indices[labels == seed_label]
        print(f"  [RadiusGraph] Extracted target component of size {len(result):,}.")
        return result

class DBSCANClustering(BaseClustering):
    name = "DBSCAN (Legacy, strict radius)"

    def create_ui(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Eps Mult:"))
        self.spin_mult = QDoubleSpinBox()
        self.spin_mult.setRange(0.1, 10.0)
        self.spin_mult.setSingleStep(0.1)
        self.spin_mult.setValue(4.0)
        self.spin_mult.setStyleSheet("background: #16213e; color: #e0e0e0;")
        layout.addWidget(self.spin_mult)
        layout.addSpacing(15)
        layout.addWidget(QLabel("Min Samples:"))
        self.spin_min_samples = QSpinBox()
        self.spin_min_samples.setRange(1, 100)
        self.spin_min_samples.setValue(10)
        self.spin_min_samples.setStyleSheet("background: #16213e; color: #e0e0e0;")
        layout.addWidget(self.spin_min_samples)
        layout.addStretch()
        return page

    def get_kwargs(self, avg_dist: float) -> dict:
        return {
            "eps": avg_dist * self.spin_mult.value(),
            "min_samples": self.spin_min_samples.value()
        }

    def cluster(self, points: np.ndarray, seed_idx: int, exclude_mask: np.ndarray, **kwargs) -> Optional[np.ndarray]:
        if exclude_mask[seed_idx]: return None
        eps = kwargs.get("eps", DBSCAN_EPS)
        min_samples = kwargs.get("min_samples", DBSCAN_MIN_SAMPLES)
        kept_indices = np.where(~exclude_mask)[0]
        kept_points  = points[kept_indices]
        print(f"  [DBSCAN] eps={eps:.5f}, min_samples={min_samples}")
        print(f"  [DBSCAN] Running on {len(kept_points):,} points (after masking).")
        db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(kept_points)
        labels = db.labels_
        # kept_indices is always sorted ascending (np.where on a boolean array guarantees this),
        # so np.searchsorted is valid here. The guard on the next line catches any miss.
        seed_kept_pos = np.searchsorted(kept_indices, seed_idx)
        if seed_kept_pos >= len(kept_indices) or kept_indices[seed_kept_pos] != seed_idx: return None
        seed_label = labels[seed_kept_pos]
        if seed_label == -1: return None
        result = kept_indices[labels == seed_label]
        print(f"  [DBSCAN] Found cluster of size {len(result):,}.")
        return result


# ---------------------------------------------------------------------------
# Cuboid review (first-person flight-sim view)
# ---------------------------------------------------------------------------

def review_cuboid(
    pcd: o3d.geometry.PointCloud,
    cuboid_mesh: o3d.geometry.TriangleMesh,
    position: np.ndarray,
    direction: np.ndarray,
    height: float,
    start_side: float = CUBOID_SIDE
) -> tuple[str, np.ndarray, np.ndarray, float]:
    """
    Stage 2: Pilot Gripper.
    Returns (action, center, R, final_side).
    """
    action = ["discard"]
    state = {
        "pos":      position.copy(),
        "fwd":      direction / np.linalg.norm(direction),
        "up":       np.array([0.0, 1.0, 0.0]),
        "right":    np.array([1.0, 0.0, 0.0]),
        "zoom":     0.05,
    }
    height_state = [height]

    # Ensure orthogonal initial frame
    if abs(np.dot(state["fwd"], state["up"])) > 0.99:
        state["up"] = np.array([1.0, 0.0, 0.0])
    state["right"] = np.cross(state["fwd"], state["up"])
    state["right"] /= np.linalg.norm(state["right"])
    state["up"] = np.cross(state["right"], state["fwd"])

    def update_camera(vis, init=False, force=False):
        if not init and not force:
            return
        vc = vis.get_view_control()
        if vc is not None:
            vc.set_lookat(state["pos"])
            vc.set_front(state["up"])
            vc.set_up(state["fwd"])
            if init:
                vc.set_zoom(state["zoom"])

    def on_discard(vis):
        action[0] = "discard"
        return False

    def on_confirm(vis):
        action[0] = "confirm"
        return False

    def on_skip(vis):
        action[0] = "skip"
        return False

    def on_recenter_camera(vis):
        update_camera(vis, force=True)
        return False

    def get_rot_cb(axis, sign):
        def cb(vis):
            angle = np.radians(3 * sign)
            rot_axis = [state["right"], state["up"], state["fwd"]][axis]
            R = o3d.geometry.get_rotation_matrix_from_axis_angle(rot_axis * angle)
            cuboid_mesh.rotate(R, center=state["pos"])
            vis.update_geometry(cuboid_mesh)
            state["fwd"] = R @ state["fwd"]
            state["up"] = R @ state["up"]
            state["right"] = R @ state["right"]
            update_camera(vis)
            return False
        return cb

    def get_trans_cb(axis, sign):
        def cb(vis):
            step = 0.003 * sign
            delta = [state["right"], state["up"], state["fwd"]][axis] * step
            state["pos"] += delta
            cuboid_mesh.translate(delta, relative=True)
            vis.update_geometry(cuboid_mesh)
            update_camera(vis)
            return False
        return cb

    def get_resize_cb(delta_height):
        def cb(vis):
            nonlocal cuboid_mesh
            new_height = max(0.01, height_state[0] + delta_height)
            height_state[0] = new_height
            print(f"Resizing gripper thickness to {new_height:.3f} (delta: {delta_height})")
            R_current = np.column_stack((state["right"], state["up"], state["fwd"]))
            new_mesh = create_cuboid_mesh(state["pos"], state["fwd"], height=new_height, side=CUBOID_SIDE, R_matrix=R_current)
            
            # Remove old mesh and add new one to avoid C++ VBO segmentation faults
            vis.remove_geometry(cuboid_mesh, reset_bounding_box=False)
            cuboid_mesh = new_mesh
            vis.add_geometry(cuboid_mesh, reset_bounding_box=False)
            
            return False
        return cb

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        window_name=(
            "Stage 2: Pilot Gripper  |  C: Confirm  X: Discard  B: Skip Cluster  T: Recenter Camera  +/-: Resize Height  "
            "|  W/S Pitch  A/D Yaw  Q/E Roll  |  Arrows Strafe  R/F Thrust"
        ),
        width=1280, height=720,
    )
    vis.add_geometry(pcd)
    vis.add_geometry(cuboid_mesh)

    max_ext = pcd.get_axis_aligned_bounding_box().get_max_extent()
    marker = o3d.geometry.TriangleMesh.create_sphere(radius=max_ext * 0.006, resolution=30)
    marker.paint_uniform_color([1.0, 0.6, 0.0])
    marker.compute_vertex_normals()
    marker.translate(position)
    vis.add_geometry(marker)

    seed_coord = position + direction
    seed_marker = o3d.geometry.TriangleMesh.create_sphere(radius=max_ext * 0.006, resolution=30)
    seed_marker.paint_uniform_color([0.0, 0.6, 1.0])
    seed_marker.compute_vertex_normals()
    seed_marker.translate(seed_coord)
    vis.add_geometry(seed_marker)

    pcd_ext = np.linalg.norm(pcd.get_axis_aligned_bounding_box().get_extent())
    cub_ext = np.linalg.norm(cuboid_mesh.get_axis_aligned_bounding_box().get_extent())
    if pcd_ext > 1e-6:
        state["zoom"] = max(0.01, min((cub_ext / pcd_ext) * 3.5, 1.0))

    update_camera(vis, init=True)

    opt = vis.get_render_option()
    if opt:
        opt.point_size = 3.0
        opt.background_color = np.array([0.05, 0.05, 0.05])
        opt.light_on = True

    running = [True]
    def make_action_cb(act_val):
        orig = {"confirm": on_confirm, "discard": on_discard, "skip": on_skip}[act_val]
        def cb(vis):
            orig(vis)
            running[0] = False
            return False
        return cb

    vis.register_key_callback(ord('C'), make_action_cb("confirm"))
    vis.register_key_callback(ord('X'), make_action_cb("discard"))
    vis.register_key_callback(ord('B'), make_action_cb("skip"))
    vis.register_key_callback(ord('T'), on_recenter_camera)
    vis.register_key_callback(ord('W'), get_rot_cb(0, -1))
    vis.register_key_callback(ord('S'), get_rot_cb(0,  1))
    vis.register_key_callback(ord('A'), get_rot_cb(1, -1))
    vis.register_key_callback(ord('D'), get_rot_cb(1,  1))
    vis.register_key_callback(ord('Q'), get_rot_cb(2,  1))
    vis.register_key_callback(ord('E'), get_rot_cb(2, -1))
    vis.register_key_callback(265, get_trans_cb(1,  1))
    vis.register_key_callback(264, get_trans_cb(1, -1))
    vis.register_key_callback(263, get_trans_cb(0,  1))
    vis.register_key_callback(262, get_trans_cb(0, -1))
    vis.register_key_callback(ord('R'), get_trans_cb(2,  1))
    vis.register_key_callback(ord('F'), get_trans_cb(2, -1))
    vis.register_key_callback(43, get_resize_cb(0.01))
    vis.register_key_callback(61, get_resize_cb(0.01))
    vis.register_key_callback(334, get_resize_cb(0.01))
    vis.register_key_callback(45, get_resize_cb(-0.01))
    vis.register_key_callback(333, get_resize_cb(-0.01))

    # Manual event loop so update_geometry() triggers an immediate repaint
    while running[0]:
        if not vis.poll_events():
            break
        if running[0]:
            vis.update_renderer()
    vis.destroy_window()

    final_center = state["pos"].copy()
    fwd = state["fwd"] / np.linalg.norm(state["fwd"])
    right = state["right"] - np.dot(state["right"], fwd) * fwd
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    final_R = np.column_stack((right, up, fwd))
    return action[0], final_center, final_R, height_state[0]


def review_cuboid_refinement(
    pcd: o3d.geometry.PointCloud,
    cuboid_mesh: o3d.geometry.TriangleMesh,
    position: np.ndarray,
    direction: np.ndarray,
    height: float,
) -> tuple[str, np.ndarray, np.ndarray, float]:
    """
    Stage 4: Pilot Gripper for Refinement.
    Returns (action, center, R, final_height).
    """
    action = ["discard"]
    state = {
        "pos":      position.copy(),
        "fwd":      direction / np.linalg.norm(direction),
        "up":       np.array([0.0, 1.0, 0.0]),
        "right":    np.array([1.0, 0.0, 0.0]),
        "zoom":     0.05,
    }
    height_state = [height]

    # Ensure orthogonal initial frame
    if abs(np.dot(state["fwd"], state["up"])) > 0.99:
        state["up"] = np.array([1.0, 0.0, 0.0])
    state["right"] = np.cross(state["fwd"], state["up"])
    state["right"] /= np.linalg.norm(state["right"])
    state["up"] = np.cross(state["right"], state["fwd"])

    def update_camera(vis, init=False, force=False):
        if not init and not force:
            return
        vc = vis.get_view_control()
        if vc is not None:
            vc.set_lookat(state["pos"])
            vc.set_front(state["up"])
            vc.set_up(state["fwd"])
            if init:
                vc.set_zoom(state["zoom"])

    def on_discard(vis):
        action[0] = "discard"
        return False

    def on_add(vis):
        action[0] = "add"
        return False

    def on_remove(vis):
        action[0] = "remove"
        return False

    def get_rot_cb(axis, sign):
        def cb(vis):
            angle = np.radians(3 * sign)
            rot_axis = [state["right"], state["up"], state["fwd"]][axis]
            R = o3d.geometry.get_rotation_matrix_from_axis_angle(rot_axis * angle)
            cuboid_mesh.rotate(R, center=state["pos"])
            vis.update_geometry(cuboid_mesh)
            state["fwd"] = R @ state["fwd"]
            state["up"] = R @ state["up"]
            state["right"] = R @ state["right"]
            update_camera(vis)
            return False
        return cb

    def get_trans_cb(axis, sign):
        def cb(vis):
            step = 0.003 * sign
            delta = [state["right"], state["up"], state["fwd"]][axis] * step
            state["pos"] += delta
            cuboid_mesh.translate(delta, relative=True)
            vis.update_geometry(cuboid_mesh)
            update_camera(vis)
            return False
        return cb
        
    def get_resize_cb(delta_height):
        def cb(vis):
            nonlocal cuboid_mesh
            new_height = max(0.01, height_state[0] + delta_height)
            height_state[0] = new_height
            print(f"Resizing gripper thickness to {new_height:.3f} (delta: {delta_height})")
            R_current = np.column_stack((state["right"], state["up"], state["fwd"]))
            new_mesh = create_cuboid_mesh(state["pos"], state["fwd"], height=new_height, side=CUBOID_SIDE, R_matrix=R_current)
            
            # Remove old mesh and add new one to avoid C++ VBO segmentation faults
            vis.remove_geometry(cuboid_mesh, reset_bounding_box=False)
            cuboid_mesh = new_mesh
            vis.add_geometry(cuboid_mesh, reset_bounding_box=False)
            
            return False
        return cb

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        window_name=(
            "Refine Gripper  |  C: Add Region  X: Remove Region  Z: Discard  +/-: Resize Height  "
            "|  W/S Pitch  A/D Yaw  Q/E Roll  |  Arrows Strafe  R/F Thrust"
        ),
        width=1280, height=720,
    )
    vis.add_geometry(pcd)
    vis.add_geometry(cuboid_mesh)

    max_ext = pcd.get_axis_aligned_bounding_box().get_max_extent()
    marker = o3d.geometry.TriangleMesh.create_sphere(radius=max_ext * 0.006, resolution=30)
    marker.paint_uniform_color([1.0, 0.6, 0.0])
    marker.compute_vertex_normals()
    marker.translate(position)
    vis.add_geometry(marker)

    seed_coord = position + direction
    seed_marker = o3d.geometry.TriangleMesh.create_sphere(radius=max_ext * 0.006, resolution=30)
    seed_marker.paint_uniform_color([0.0, 0.6, 1.0])
    seed_marker.compute_vertex_normals()
    seed_marker.translate(seed_coord)
    vis.add_geometry(seed_marker)

    pcd_ext = np.linalg.norm(pcd.get_axis_aligned_bounding_box().get_extent())
    cub_ext = np.linalg.norm(cuboid_mesh.get_axis_aligned_bounding_box().get_extent())
    if pcd_ext > 1e-6:
        state["zoom"] = max(0.01, min((cub_ext / pcd_ext) * 3.5, 1.0))

    update_camera(vis, init=True)

    opt = vis.get_render_option()
    if opt:
        opt.point_size = 3.0
        opt.background_color = np.array([0.05, 0.05, 0.05])
        opt.light_on = True

    running = [True]
    def make_action_cb(act_val):
        orig = {"add": on_add, "remove": on_remove, "discard": on_discard}[act_val]
        def cb(vis):
            orig(vis)
            running[0] = False
            return False
        return cb

    vis.register_key_callback(ord('C'), make_action_cb("add"))
    vis.register_key_callback(ord('X'), make_action_cb("remove"))
    vis.register_key_callback(ord('Z'), make_action_cb("discard"))
    vis.register_key_callback(ord('W'), get_rot_cb(0, -1))
    vis.register_key_callback(ord('S'), get_rot_cb(0,  1))
    vis.register_key_callback(ord('D'), get_rot_cb(1,  1))
    vis.register_key_callback(ord('A'), get_rot_cb(1, -1))  # Yaw Left restored!
    vis.register_key_callback(ord('Q'), get_rot_cb(2,  1))
    vis.register_key_callback(ord('E'), get_rot_cb(2, -1))
    vis.register_key_callback(265, get_trans_cb(1,  1))
    vis.register_key_callback(264, get_trans_cb(1, -1))
    vis.register_key_callback(263, get_trans_cb(0,  1))
    vis.register_key_callback(262, get_trans_cb(0, -1))
    vis.register_key_callback(ord('R'), get_trans_cb(2,  1))
    vis.register_key_callback(ord('F'), get_trans_cb(2, -1))
    vis.register_key_callback(43, get_resize_cb(0.01))
    vis.register_key_callback(61, get_resize_cb(0.01))
    vis.register_key_callback(334, get_resize_cb(0.01))
    vis.register_key_callback(45, get_resize_cb(-0.01))
    vis.register_key_callback(333, get_resize_cb(-0.01))

    # Manual event loop so update_geometry() triggers an immediate repaint
    while running[0]:
        if not vis.poll_events():
            break
        if running[0]:
            vis.update_renderer()
    vis.destroy_window()

    final_center = state["pos"].copy()
    fwd = state["fwd"] / np.linalg.norm(state["fwd"])
    right = state["right"] - np.dot(state["right"], fwd) * fwd
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    final_R = np.column_stack((right, up, fwd))
    
    return action[0], final_center, final_R, height_state[0]


def review_final_cluster(pcd: o3d.geometry.PointCloud, cluster_idxs: np.ndarray) -> str:
    """
    Stage 5: Final Review.
    Shows current cluster in orange. User can use keys to accept, discard, or undo.
    """
    import copy
    display = copy.deepcopy(pcd)
    colors = np.asarray(display.colors)
    if len(cluster_idxs) > 0:
        colors[cluster_idxs] = COLOR_ACTIVE
    display.colors = o3d.utility.Vector3dVector(colors)
    
    action = ["none"]
    def on_accept(vis):
        action[0] = "accept"
        vis.close()
        return False
    def on_discard(vis):
        action[0] = "discard"
        vis.close()
        return False
    def on_undo(vis):
        action[0] = "undo"
        vis.close()
        return False
        
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        window_name="Final Review  |  C: Accept & Save  X: Discard Branch  U: Undo Last Refinement",
        width=1280, height=720,
    )
    vis.add_geometry(display)
    
    opt = vis.get_render_option()
    if opt:
        opt.point_size = 3.0
        opt.background_color = np.array([0.05, 0.05, 0.05])
        opt.light_on = True

    vc = vis.get_view_control()
    if vc is not None:
        center = display.get_center()
        vc.set_lookat(center)
        vc.set_front([0, 0, 1])
        vc.set_up([0, 1, 0])
        vc.set_zoom(0.8)
        
    vis.register_key_callback(ord('C'), on_accept)
    vis.register_key_callback(ord('X'), on_discard)
    vis.register_key_callback(ord('U'), on_undo)
    
    vis.run()
    vis.destroy_window()
    return action[0]


# ---------------------------------------------------------------------------
# Interactive point picker
# ---------------------------------------------------------------------------

_vis_global: Optional[o3d.visualization.VisualizerWithEditing] = None


def pick_points(pcd: o3d.geometry.PointCloud, window_name: str = "Pick Points") -> list:
    global _vis_global
    _vis_global = o3d.visualization.VisualizerWithEditing()
    _vis_global.create_window(window_name=window_name, width=1280, height=720)
    _vis_global.add_geometry(pcd)
    opt = _vis_global.get_render_option()
    if opt:
        opt.point_size = 3.0
        opt.background_color = np.array([0.05, 0.05, 0.05])
        opt.light_on = True
        
    vc = _vis_global.get_view_control()
    if vc is not None:
        center = pcd.get_center()
        vc.set_lookat(center)
        vc.set_front([0, 0, 1])
        vc.set_up([0, 1, 0])
        vc.set_zoom(0.8)
    _vis_global.run()
    _vis_global.destroy_window()
    return list(_vis_global.get_picked_points())


# ---------------------------------------------------------------------------
# Annotation Management Dialog
# ---------------------------------------------------------------------------

class ManageAnnotationsDialog(QDialog):
    """Dialog to review, delete individual, or delete all annotations for a file."""

    def __init__(self, ply_name: str, annotations: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Manage Annotations — {ply_name}")
        self.setMinimumSize(700, 400)
        self._annotations = list(annotations)  # local working copy

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 16, 16, 16)

        info = QLabel(
            f"<b>{len(self._annotations)}</b> annotation(s) for <b>{ply_name}</b>.<br>"
            "Select one or more entries below and click Delete Selected, or clear all."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._list.setStyleSheet(
            "QListWidget { background: #16213e; color: #e0e0e0; font-size: 11pt; }"
            "QListWidget::item:selected { background: #2980b9; color: white; }"
        )
        self._populate_list()
        layout.addWidget(self._list)

        btn_row = QHBoxLayout()
        self._btn_del = QPushButton("🗑  Delete Selected")
        self._btn_del.setStyleSheet(
            "background: #c0392b; color: white; border-radius: 5px; padding: 6px 14px;"
        )
        self._btn_del.clicked.connect(self._delete_selected)
        btn_row.addWidget(self._btn_del)

        self._btn_del_all = QPushButton("🗑  Delete ALL for this File")
        self._btn_del_all.setStyleSheet(
            "background: #922b21; color: white; border-radius: 5px; padding: 6px 14px;"
        )
        self._btn_del_all.clicked.connect(self._delete_all)
        btn_row.addWidget(self._btn_del_all)

        btn_row.addStretch()
        btn_close = QPushButton("Close")
        btn_close.setStyleSheet(
            "background: #2c3e50; color: white; border-radius: 5px; padding: 6px 14px;"
        )
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        self.setStyleSheet("""
            QDialog { background: #1a1a2e; color: #e0e0e0; }
            QLabel  { color: #e0e0e0; font-size: 11pt; }
        """)

    def _populate_list(self):
        self._list.clear()
        for ann in self._annotations:
            npts = ann.get("branch_point_count", "?")
            aid  = ann.get("annotation_id", "?")
            text = (
                f"[{aid}]  {npts:,} branch pts" if isinstance(npts, int)
                else f"[{aid}]  {npts} branch pts"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, aid)
            self._list.addItem(item)

    def _delete_selected(self):
        selected = self._list.selectedItems()
        if not selected:
            QMessageBox.information(self, "Nothing Selected", "Please select annotation(s) to delete.")
            return
        ids_to_remove = {item.data(Qt.UserRole) for item in selected}
        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Delete {len(ids_to_remove)} annotation(s)?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self._annotations = [a for a in self._annotations if a.get("annotation_id") not in ids_to_remove]
            self._populate_list()

    def _delete_all(self):
        if not self._annotations:
            return
        reply = QMessageBox.question(
            self, "Confirm Delete All",
            "Delete ALL annotations for this file?\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self._annotations = []
            self._populate_list()

    def get_remaining_annotations(self) -> list:
        return self._annotations



# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class BranchAnnotationWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Annotator")
        self.setGeometry(100, 100, 860, 660)
        self.setMinimumSize(860, 660)

        self._folder_path: str = ""
        self._ply_files:   List[str] = []          # just basenames

        # Per-file active state (populated when user selects a file)
        self._active_ply_name: str = ""
        self._active_raw_pcd:  Optional[o3d.geometry.PointCloud] = None

        # Folder-wide annotations (keyed by ply basename)
        self._folder_annotations: Dict[str, dict] = {}

        # Per-session annotation state for the active file
        self._annotations:             list = []
        # Set of original point *indices* belonging to already-annotated branches
        self._annotated_point_indices: Set[int] = set()

        # Dynamic clustering parameters (computed per-file)
        self.dbscan_eps:    float = DBSCAN_EPS
        self.cuboid_height: float = CUBOID_HEIGHT

        # Instantiate all available clustering algorithms automatically
        self._clustering_algos = [
            cls() for cls in BaseClustering.__subclasses__()
        ]
        if not self._clustering_algos:
            raise RuntimeError("No clustering algorithms found! Subclass BaseClustering.")

        self._build_ui()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(12)
        root.setContentsMargins(20, 20, 20, 20)

        # Title
        title = QLabel("Annotator")
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title.setStyleSheet("color: #2ecc71;")
        root.addWidget(title)

        instructions = QLabel(
            "Welcome to Annotator!\n\n"
            "Stage 1: Point Picking\n"
            "1. Select a folder containing PLY files.\n"
            "2. Select a PLY file and click 'Annotate Selected File'.\n"
            "3. Shift + Left Click to pick exactly 2 points on the SAME branch:\n"
            "   • First point: The exact pruning location.\n"
            "   • Second point: Any point on the same branch (cluster seed).\n"
            "4. Press Q — a cut-plane cuboid spawns at the pruning point.\n\n"
            "Stage 2: Pilot Cuboid (First-Person View)\n"
            "W/S (Pitch) | A/D (Yaw) | Q/E (Roll) | Arrows (Strafe) | R/F (Thrust) | +/- (Resize Height)\n"
            "• C = Confirm & cluster  |  X = Discard  |  B = Skip Cluster  |  T = Recenter Camera\n\n"
            "Stage 3: Refine Cluster\n"
            "The cluster is shown in orange. Pick 2 points to refine, or 0 points (Q) to Review/Undo/Discard.\n"
            "• After picking 2 points, the Stage 4 Refinement Gripper opens.\n\n"
            "Stage 4: Refinement Gripper\n"
            "W/S (Pitch) | A/D (Yaw) | Q/E (Roll) | Arrows (Strafe) | R/F (Thrust) | +/- (Resize Height)\n"
            "• C = Add region to cluster  |  X = Remove region from cluster  |  Z = Discard refinement\n\n"
            "Stage 5: Final Review (Appears after you pick 0 points in Stage 3)\n"
            "• C = Accept & Save  |  X = Discard Branch  |  U = Undo Last Refinement"
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("color: #aaa; font-size: 10pt; background: transparent;")

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(instructions)
        scroll_area.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        scroll_area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        scroll_area.setMaximumHeight(180)

        root.addWidget(scroll_area)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine); sep.setStyleSheet("color: #333;")
        root.addWidget(sep)

        # Folder selection
        folder_grp = QGroupBox("Dataset Folder")
        folder_row = QHBoxLayout(folder_grp)
        self._lbl_folder = QLabel("No folder selected.")
        self._lbl_folder.setStyleSheet("color: #ccc;")
        folder_row.addWidget(self._lbl_folder, stretch=1)
        btn_browse = QPushButton("Browse Folder…")
        btn_browse.setFixedWidth(130)
        btn_browse.clicked.connect(self._browse_folder)
        folder_row.addWidget(btn_browse)
        root.addWidget(folder_grp)

        # File list
        list_grp    = QGroupBox("PLY Files")
        list_layout = QVBoxLayout(list_grp)



        self._file_list = QListWidget()
        self._file_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self._file_list.setStyleSheet(
            "QListWidget { background: #16213e; color: #e0e0e0; font-size: 11pt; }"
            "QListWidget::item:selected { background: #2980b9; color: white; }"
            "QListWidget::item:hover    { background: #1f3a5f; }"
        )
        self._file_list.itemSelectionChanged.connect(self._on_file_selection_changed)
        list_layout.addWidget(self._file_list)

        root.addWidget(list_grp, stretch=1)

        # Clustering algorithm selection and parameters
        algo_grp = QGroupBox("Clustering Settings")
        algo_layout = QVBoxLayout(algo_grp)
        
        # Algorithm Dropdown
        combo_layout = QHBoxLayout()
        self._combo_algo = QComboBox()
        for algo in self._clustering_algos:
            self._combo_algo.addItem(algo.name)
            
        self._combo_algo.setStyleSheet(
            "QComboBox { background: #16213e; color: #e0e0e0; font-size: 11pt; padding: 4px; border: 1px solid #444; border-radius: 4px; }"
            "QComboBox::drop-down { border: 0px; }"
        )
        combo_layout.addWidget(QLabel("Algorithm:"))
        combo_layout.addWidget(self._combo_algo)
        combo_layout.addStretch()
        algo_layout.addLayout(combo_layout)
        
        # Dynamic Parameters Stack
        self._stacked_params = QStackedWidget()
        
        for algo in self._clustering_algos:
            self._stacked_params.addWidget(algo.create_ui())
            
        algo_layout.addWidget(self._stacked_params)
        root.addWidget(algo_grp)
        
        self._combo_algo.currentIndexChanged.connect(self._stacked_params.setCurrentIndex)

        # Action buttons
        btn_row = QHBoxLayout()

        self._btn_annotate = QPushButton("▶  Annotate Selected File")
        self._btn_annotate.setEnabled(False)
        self._btn_annotate.setFixedHeight(40)
        self._btn_annotate.setStyleSheet(
            "font-size: 13pt; background: #2980b9; color: white; border-radius: 6px;"
        )
        self._btn_annotate.clicked.connect(self._start_annotation)
        btn_row.addWidget(self._btn_annotate)

        self._btn_manage = QPushButton("🗂  Manage Annotations…")
        self._btn_manage.setEnabled(False)
        self._btn_manage.setFixedHeight(40)
        self._btn_manage.setStyleSheet(
            "font-size: 13pt; background: #8e44ad; color: white; border-radius: 6px;"
        )
        self._btn_manage.clicked.connect(self._manage_annotations)
        btn_row.addWidget(self._btn_manage)

        root.addLayout(btn_row)

        # Progress / status
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setVisible(False)
        root.addWidget(self._progress)

        self._lbl_status = QLabel("Ready.")
        self._lbl_status.setWordWrap(True)
        self._lbl_status.setStyleSheet("color: #aaa; font-style: italic;")
        root.addWidget(self._lbl_status)

        self._lbl_result = QLabel("")
        self._lbl_result.setWordWrap(True)
        self._lbl_result.setStyleSheet("color: #f1c40f; font-size: 11pt;")
        root.addWidget(self._lbl_result)

        # Global stylesheet
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #1a1a2e; color: #e0e0e0;
                                   font-family: 'Segoe UI', Arial, sans-serif; font-size: 11pt; }
            QGroupBox { border: 1px solid #444; border-radius: 6px;
                        margin-top: 10px; padding: 8px; font-size: 11pt; color: #ccc; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px;
                               padding: 0 4px; color: #2ecc71; }
            QPushButton { border-radius: 5px; padding: 6px 14px; }
            QPushButton:hover    { opacity: 0.85; }
            QPushButton:disabled { background: #444; color: #777; }
            QProgressBar { border: 1px solid #555; border-radius: 4px;
                           background: #16213e; height: 14px; }
            QProgressBar::chunk { background: #2ecc71; }
        """)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _rebuild_annotated_indices(self):
        """Recompute _annotated_point_indices from the current _annotations list."""
        self._annotated_point_indices = set()
        for ann in self._annotations:
            for idx in ann.get("branch_point_indices", []):
                self._annotated_point_indices.add(int(idx))

    @staticmethod
    def _build_transformation_matrix(
        cub_R: np.ndarray, cub_center: np.ndarray, seed_sign: float
    ) -> np.ndarray:
        """
        Build a 4x4 rigid-body transformation matrix from a cuboid rotation and center.

        If *seed_sign* is negative the raw Z-axis points away from the branch, so we
        flip columns X and Z together.  Flipping exactly two columns preserves
        det(R) = +1 (right-handed frame) while reversing the Z direction.
        """
        final_R = cub_R.copy()
        if seed_sign < 0:
            # Flip Z to point toward the branch (seed) side of the cut.
            # Simultaneously flip X to keep det(R) = +1 (right-handed frame).
            final_R[:, 0] = -final_R[:, 0]
            final_R[:, 2] = -final_R[:, 2]
        T = np.eye(4)
        T[:3, :3] = final_R
        T[:3, 3]  = cub_center
        print(f"  [Transform] Final matrix computed. Translation: "
              f"({cub_center[0]:.4f}, {cub_center[1]:.4f}, {cub_center[2]:.4f})")
        return T

    def _commit_annotation(
        self,
        T_matrix: np.ndarray,
        cub_center: np.ndarray,
        cluster_idxs: Optional[np.ndarray],
    ) -> None:
        """
        Append one annotation entry, update in-memory state, save to disk, and
        refresh the result label.  *cluster_idxs* is None (or empty) for skip.
        """
        skipped      = cluster_idxs is None or len(cluster_idxs) == 0
        point_count  = 0 if skipped else int(len(cluster_idxs))
        point_list   = [] if skipped else cluster_idxs.tolist()

        ann_entry = {
            "annotation_id":        len(self._annotations) + 1,
            "transformation_matrix": T_matrix.tolist(),
            "branch_point_count":   point_count,
            "branch_point_indices": point_list,
        }
        self._annotations.append(ann_entry)

        if not skipped:
            for i in cluster_idxs:
                self._annotated_point_indices.add(int(i))

        out_path = self._save_active_file_annotations()

        label = (
            f"✔  [{len(self._annotations)}]  Cluster skipped  →  saved."
            if skipped else
            f"✔  [{len(self._annotations)}]  {point_count:,} branch pts detected  →  saved."
        )
        self._lbl_result.setText(label)
        QApplication.processEvents()

        branch_info = "0 (skipped)" if skipped else f"{point_count:,}"
        print(
            f"[Annotation {len(self._annotations)}] "
            f"Center=({cub_center[0]:.2f},{cub_center[1]:.2f},{cub_center[2]:.2f})  "
            f"Branch pts={branch_info}  → {out_path}"
        )

    # ------------------------------------------------------------------
    # Folder / file management
    # ------------------------------------------------------------------

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Dataset Folder", self._folder_path or os.path.dirname(os.path.abspath(__file__))
        )
        if folder:
            self._load_folder(folder)

    def _load_folder(self, folder: str):
        self._folder_path = folder
        self._lbl_folder.setText(folder)

        self._folder_annotations = {}

        # Enumerate PLY files
        self._ply_files = sorted(
            f for f in os.listdir(folder) if f.lower().endswith(".ply")
        )

        # Load existing per-file annotations if present
        for ply_name in self._ply_files:
            base_name, _ = os.path.splitext(ply_name)
            ann_path = os.path.join(folder, f"{base_name}.json")
            if os.path.isfile(ann_path):
                try:
                    with open(ann_path) as fh:
                        data = json.load(fh)
                    self._folder_annotations[ply_name] = data
                except Exception as e:
                    print(f"Error loading {ann_path}: {e}")

        self._refresh_file_list()
        self._lbl_status.setText(
            f"Loaded folder: {folder}  —  {len(self._ply_files)} PLY file(s) found."
        )
        self._btn_annotate.setEnabled(False)
        self._btn_manage.setEnabled(False)

    def _make_file_row_widget(self, name: str, anns: list) -> "QWidget":
        """Build a small widget used as the visual content for one PLY row."""
        row = QWidget()
        row.setStyleSheet("background: transparent;")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(6, 3, 6, 3)
        layout.setSpacing(8)

        # Filename label
        lbl_name = QLabel(name)
        lbl_name.setStyleSheet("color: #e0e0e0; font-size: 11pt;")
        layout.addWidget(lbl_name, stretch=1)

        # Status badge
        if anns:
            badge_text  = f"✅  {len(anns)} annotation(s)"
            badge_color = "#2ecc71"
        else:
            badge_text  = "○  Ready"
            badge_color = "#888888"

        lbl_status = QLabel(badge_text)
        lbl_status.setStyleSheet(
            f"color: {badge_color}; font-size: 9pt; "
            "border: 1px solid rgba(255,255,255,0.12); border-radius: 4px; "
            "padding: 1px 6px;"
        )
        lbl_status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(lbl_status)

        return row

    def _refresh_file_list(self):
        self._file_list.clear()
        for name in self._ply_files:
            anns = self._folder_annotations.get(name, {}).get("annotations", [])
            tip  = STATUS_TIPS[STATUS_ANNOTATED if anns else STATUS_READY]

            # Invisible item that carries the data and selection mechanics
            item = QListWidgetItem()
            item.setData(Qt.UserRole, name)
            item.setToolTip(tip)
            # Give the item enough height for the custom widget
            item.setSizeHint(QSize(0, 36))
            self._file_list.addItem(item)
            self._file_list.setItemWidget(item, self._make_file_row_widget(name, anns))

    def _on_file_selection_changed(self):
        items = self._file_list.selectedItems()
        if not items:
            self._btn_annotate.setEnabled(False)
            self._btn_manage.setEnabled(False)
            return
        name = items[0].data(Qt.UserRole)
        anns = self._folder_annotations.get(name, {}).get("annotations", [])
        # Any PLY file can be annotated — no .npz prerequisite
        self._btn_annotate.setEnabled(True)
        self._btn_manage.setEnabled(bool(anns))

    # ------------------------------------------------------------------
    # Load active file
    # ------------------------------------------------------------------

    def _load_active_file(self, ply_name: str) -> bool:
        """Load PLY for the selected file. Returns False on failure."""
        ply_path = os.path.join(self._folder_path, ply_name)
        self._lbl_status.setText(f"Loading {ply_name} …")
        QApplication.processEvents()

        try:
            pcd = o3d.io.read_point_cloud(ply_path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))
            return False

        if len(pcd.points) == 0:
            QMessageBox.warning(self, "Empty File", f"{ply_name} contains no points.")
            return False

        # Fast normal estimation for cheap shading/shadow effect
        # Re-estimate if normals are completely absent, or if they exist but are all zeros [0,0,0]
        has_valid_normals = pcd.has_normals() and np.abs(np.asarray(pcd.normals)[0]).sum() > 1e-6
        if not has_valid_normals:
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=10))
            pcd.orient_normals_towards_camera_location(pcd.get_center() + np.array([0, 0, 10]))

        # Calculate average point distance to set dynamic sizing
        distances = pcd.compute_nearest_neighbor_distance()
        if len(distances) > 0:
            self.avg_dist = float(np.median(distances))  # median is robust to outlier/noise points; mean is not
            print(f"[{ply_name}] Calculated avg point distance: {self.avg_dist:.5f}")
            self.dbscan_eps = self.avg_dist * 4.0
            self.cuboid_height = self.avg_dist * 1.5
        else:
            self.avg_dist = DBSCAN_EPS / 4.0
            self.dbscan_eps = DBSCAN_EPS
            self.cuboid_height = CUBOID_HEIGHT

        self._active_ply_name = ply_name
        self._active_raw_pcd  = pcd

        # Restore existing annotations for this file
        file_data = self._folder_annotations.get(ply_name, {})
        self._annotations = list(file_data.get("annotations", []))
        # Rebuild the set of already-annotated point indices from stored data
        self._rebuild_annotated_indices()

        self._lbl_status.setText(
            f"Loaded {ply_name}  ({len(pcd.points):,} pts). "
            f"Existing annotations: {len(self._annotations)}."
        )
        return True

    # ------------------------------------------------------------------
    # Annotation save
    # ------------------------------------------------------------------

    def _save_active_file_annotations(self):
        """Write active file annotations to a per-file JSON."""
        base_name, _ = os.path.splitext(self._active_ply_name)
        ann_path = os.path.join(self._folder_path, f"{base_name}.json")

        file_data = {
            "annotations":        self._annotations,
        }

        # Keep folder memory updated for UI badges
        self._folder_annotations[self._active_ply_name] = file_data

        with open(ann_path, "w") as fh:
            json.dump(file_data, fh, indent=2)
            
        return ann_path

    # ------------------------------------------------------------------
    # Annotation loop
    # ------------------------------------------------------------------

    def _build_display_pcd(self) -> o3d.geometry.PointCloud:
        """Return a copy of the raw PCD coloured for display.

        - All points: COLOR_TREE (single uniform green)
        - Points belonging to previously annotated branches: COLOR_PAST_BRANCH (teal)
        """
        pts = np.asarray(self._active_raw_pcd.points)
        colors = np.tile(COLOR_TREE, (len(pts), 1))
        if self._annotated_point_indices:
            idx_arr = np.fromiter(self._annotated_point_indices, dtype=np.int64)
            colors[idx_arr] = COLOR_PAST_BRANCH
        display = copy.deepcopy(self._active_raw_pcd)
        display.colors = o3d.utility.Vector3dVector(colors)
        return display

    def _start_annotation(self):
        items = self._file_list.selectedItems()
        if not items:
            return
        ply_name = items[0].data(Qt.UserRole)

        if not self._load_active_file(ply_name):
            return

        self._btn_annotate.setEnabled(False)
        self._btn_manage.setEnabled(False)

        all_points = np.asarray(self._active_raw_pcd.points)   # (N, 3) float64

        while True:
            round_num_display = len(self._annotations) + 1
            n_done = len(self._annotations)

            # ------ Stage 1: point picking --------------------------------
            win_title = (
                f"[{ply_name}]  Round {round_num_display}  |  "
                f"{n_done} annotation(s) saved  |  "
                "Shift+Click: 1st=pruning pt, 2nd=branch seed  |  Q=generate cuboid"
            )
            self._lbl_status.setText(
                f"[Round {round_num_display}]  Shift+Click the PRUNING POINT (1st), "
                "then a point on the SAME BRANCH (2nd). "
                "Press Q to place the cuboid. Pick 0 points + Q to finish."
            )
            QApplication.processEvents()

            display_pcd = self._build_display_pcd()
            picked      = pick_points(display_pcd, window_name=win_title)
            n_picked    = len(picked)

            if n_picked == 0:
                self._lbl_status.setText(
                    f"Annotation session ended. {len(self._annotations)} annotation(s) saved."
                )
                print(f"\n[Annotation] Session ended. {len(self._annotations)} saved.")
                break

            if n_picked == 1:
                QMessageBox.warning(
                    self, "Only 1 Point Picked",
                    "You picked only 1 point, but exactly 2 are required:\n\n"
                    "  1st  →  pruning point\n"
                    "  2nd  →  any point on the SAME branch (cluster seed)\n\n"
                    "Tip: to end the session, press Q without picking anything.\n\n"
                    "The viewer will reopen — please try again."
                )
                continue

            if n_picked > 2:
                QMessageBox.warning(
                    self, f"Too Many Points ({n_picked})",
                    f"You picked {n_picked} points, but exactly 2 are required.\n\n"
                    "Tip: use Shift + Right Click to undo a pick.\n\n"
                    "The viewer will reopen — please try again."
                )
                continue

            pruning_idx   = int(picked[0])
            seed_idx      = int(picked[1])

            if pruning_idx in self._annotated_point_indices or seed_idx in self._annotated_point_indices:
                QMessageBox.warning(
                    self, "Point Already Annotated",
                    "One or both of the points you picked belong to an already annotated branch (teal colour).\n\n"
                    "Please pick points on a fresh (green) branch.\n\n"
                    "The viewer will reopen."
                )
                continue

            pruning_coord = all_points[pruning_idx].tolist()
            seed_coord    = all_points[seed_idx].tolist()
            direction     = np.array(seed_coord) - np.array(pruning_coord)
            
            print(f"  [Stage 1] Picked pruning point: ({pruning_coord[0]:.4f}, {pruning_coord[1]:.4f}, {pruning_coord[2]:.4f})")
            print(f"  [Stage 1] Picked seed point: ({seed_coord[0]:.4f}, {seed_coord[1]:.4f}, {seed_coord[2]:.4f})")
            print(f"  [Stage 1] Initial cut direction: ({direction[0]:.4f}, {direction[1]:.4f}, {direction[2]:.4f})")

            if np.linalg.norm(direction) < 1e-6:
                QMessageBox.warning(
                    self, "Points Too Close",
                    "The two picked points are in the same position.\n\n"
                    "Please pick two distinct points.\n\nThe viewer will reopen."
                )
                continue

            # ------ Stage 2 & 3 Loop -------------------------------------
            final_height = self.cuboid_height
            while True:
                # Always refresh clustering parameters from the UI spinners at the
                # start of each cuboid placement attempt (fixes stale params on skip path).
                algo = self._clustering_algos[self._combo_algo.currentIndex()]
                algo_kwargs = algo.get_kwargs(getattr(self, 'avg_dist', DBSCAN_EPS / 4.0))

                cuboid_mesh = create_cuboid_mesh(np.array(pruning_coord), direction, height=final_height, side=CUBOID_SIDE)

                self._lbl_status.setText(
                    f"[Round {round_num_display}]  Stage 2: Place cuboid. "
                    "C = Confirm, X = Discard, B = Skip Cluster."
                )
                QApplication.processEvents()

                try:
                    action, cub_center, cub_R, final_height = review_cuboid(
                        display_pcd, cuboid_mesh, np.array(pruning_coord), direction, height=final_height
                    )
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    raise e

                if action == "discard":
                    self._lbl_status.setText(
                        f"[Round {round_num_display}]  Cuboid discarded. Please pick points again."
                    )
                    QApplication.processEvents()
                    break

                # Compute seed_sign to ensure Z points towards branch
                normal_vec = cub_R[:, 2]
                seed_vec = np.array(seed_coord) - cub_center
                dot = float(np.dot(seed_vec, normal_vec))
                seed_sign = np.sign(dot)

                if abs(dot) < 1e-6:
                    # Seed point is numerically on (or extremely close to) the cut plane —
                    # cannot reliably determine which half-space the branch is in.
                    # Force the user to reposition the cuboid instead of silently recording bad data.
                    QMessageBox.warning(
                        self, "Seed Point On Cut Plane",
                        "The branch seed point lies exactly on the cut plane.\n\n"
                        "It is impossible to determine which side of the cut the branch is on, "
                        "meaning the saved Z-axis direction would be arbitrary.\n\n"
                        "Please reposition the cuboid so the seed point is clearly "
                        "on the branch side of the cut.",
                    )
                    continue

                if action == "skip":
                    T_matrix = self._build_transformation_matrix(cub_R, cub_center, seed_sign)
                    self._commit_annotation(T_matrix, cub_center, cluster_idxs=None)
                    break

                # action == "confirm"
                # ------ Clustering after confirmation -----------------------
                self._lbl_status.setText(
                    f"[Round {round_num_display}]  Running {algo.name.split(' ')[0]} clustering…"
                )
                QApplication.processEvents()

                inside_mask = points_inside_cuboid(all_points, cub_center, cub_R, side=CUBOID_SIDE, height=final_height)

                points_vec = all_points - cub_center
                points_sign = np.sign(np.dot(points_vec, normal_vec))

                # Exclude points on the wrong side OR exactly on the cut plane.
                # Using <= 0 (instead of < 0) also removes on-plane points (sign == 0),
                # preventing them from bleeding across the cut into the cluster.
                wrong_half_mask = (points_sign * seed_sign <= 0)
                
                # Also exclude points that have already been annotated in previous rounds
                already_annotated_mask = np.zeros(len(all_points), dtype=bool)
                if self._annotated_point_indices:
                    idx_arr = np.fromiter(self._annotated_point_indices, dtype=np.int64)
                    already_annotated_mask[idx_arr] = True

                combined_mask = inside_mask | wrong_half_mask | already_annotated_mask

                print(f"  [Stage 2] Cuboid applied. Masked {np.sum(combined_mask):,} points "
                      f"({np.sum(inside_mask):,} inside cuboid, {np.sum(wrong_half_mask):,} on wrong side/plane, "
                      f"{np.sum(already_annotated_mask):,} already annotated).")

                cluster_idxs = algo.cluster(
                    all_points, seed_idx, exclude_mask=combined_mask, **algo_kwargs
                )

                if cluster_idxs is None:
                    QMessageBox.warning(
                        self, "Clustering Failed",
                        "The seed point (2nd pick) ended up as a noise point after the "
                        "cuboid cut, or is inside the cuboid.\n\n"
                        "Try repositioning the cuboid so it doesn't exclude the seed point, "
                        "or pick a different seed point closer to the branch centre.\n\n"
                        "The viewer will reopen."
                    )
                    continue

                # Save the initial cut-plane matrix (this is the actual pruning point)
                initial_T_matrix = self._build_transformation_matrix(cub_R, cub_center, seed_sign)
                initial_cub_center = cub_center
                
                # The points inside the cuboid act as a block but are part of the cluster
                inside_idxs = np.where(inside_mask)[0]
                cluster_idxs = np.union1d(cluster_idxs, inside_idxs)
                
                # History stack for undo functionality
                cluster_history = []

                # ------ Stage 3: Interactive Refinement Loop -----------------
                while True:
                    self._lbl_status.setText(
                        f"[Round {round_num_display}]  Stage 3: Refine cluster. Pick 2 points to refine, or 0 points (Q) to review & save."
                    )
                    QApplication.processEvents()

                    import copy
                    display_copy = copy.deepcopy(display_pcd)
                    colors = np.asarray(display_copy.colors)
                    if len(cluster_idxs) > 0:
                        colors[cluster_idxs] = COLOR_ACTIVE
                    display_copy.colors = o3d.utility.Vector3dVector(colors)

                    refine_picked = pick_points(display_copy, window_name="Stage 3: Refine Cluster  |  Shift+Click 2 pts to refine, or 0 pts (Q) to Save / Undo / Discard")
                    n_refine = len(refine_picked)

                    if n_refine == 0:
                        # Stage 5: Final Review
                        self._lbl_status.setText(
                            f"[Round {round_num_display}]  Stage 5: Final Review. C=Save, X=Discard, U=Undo."
                        )
                        QApplication.processEvents()
                        
                        final_action = review_final_cluster(display_pcd, cluster_idxs)
                        
                        if final_action == "accept":
                            self._commit_annotation(initial_T_matrix, initial_cub_center, cluster_idxs)
                            break
                        elif final_action == "discard":
                            self._lbl_status.setText(f"[Round {round_num_display}]  Annotation discarded.")
                            break
                        elif final_action == "undo":
                            if len(cluster_history) > 0:
                                cluster_idxs = cluster_history.pop()
                                self._lbl_status.setText(f"[Round {round_num_display}]  Undid last refinement.")
                            else:
                                QMessageBox.information(self, "Cannot Undo", "Nothing to undo. You are at the base cluster.")
                            continue
                        else:
                            # User pressed Esc or closed the window without an action
                            continue

                    elif n_refine == 2:
                        # Stage 4: Refinement Gripper
                        ref_pruning_idx = int(refine_picked[0])
                        ref_seed_idx = int(refine_picked[1])
                        ref_pruning_coord = all_points[ref_pruning_idx]
                        ref_seed_coord = all_points[ref_seed_idx]
                        ref_dir = np.array(ref_seed_coord) - np.array(ref_pruning_coord)

                        if np.linalg.norm(ref_dir) < 1e-6:
                            continue

                        ref_cuboid_mesh = create_cuboid_mesh(np.array(ref_pruning_coord), ref_dir, height=self.cuboid_height, side=CUBOID_SIDE)
                        ref_action, ref_center, ref_R, ref_final_height = review_cuboid_refinement(
                            display_copy, ref_cuboid_mesh, np.array(ref_pruning_coord), ref_dir, height=self.cuboid_height
                        )

                        if ref_action == "discard":
                            continue

                        # Calculate new cluster
                        ref_normal = ref_R[:, 2]
                        ref_seed_vec = np.array(ref_seed_coord) - ref_center
                        ref_seed_sign = np.sign(float(np.dot(ref_seed_vec, ref_normal)))
                        
                        if abs(float(np.dot(ref_seed_vec, ref_normal))) < 1e-6:
                            continue

                        ref_inside_mask = points_inside_cuboid(all_points, ref_center, ref_R, side=CUBOID_SIDE, height=ref_final_height)
                        ref_points_vec = all_points - ref_center
                        ref_points_sign = np.sign(np.dot(ref_points_vec, ref_normal))
                        ref_wrong_half = (ref_points_sign * ref_seed_sign <= 0)
                        
                        # SMART ISOLATION LOGIC
                        in_current_cluster_mask = np.zeros(len(all_points), dtype=bool)
                        if len(cluster_idxs) > 0:
                            in_current_cluster_mask[cluster_idxs] = True

                        if ref_action == "add":
                            # Exclude points that are ALREADY in the current cluster so it doesn't bleed through them
                            ref_combined_mask = ref_inside_mask | ref_wrong_half | already_annotated_mask | in_current_cluster_mask
                        elif ref_action == "remove":
                            # Strictly CONFINE clustering to ONLY points inside the current cluster
                            ref_combined_mask = ref_inside_mask | ref_wrong_half | already_annotated_mask | (~in_current_cluster_mask)

                        new_cluster_idxs = algo.cluster(
                            all_points, ref_seed_idx, exclude_mask=ref_combined_mask, **algo_kwargs
                        )

                        if new_cluster_idxs is None:
                            new_cluster_idxs = np.array([], dtype=np.int64)

                        cluster_history.append(cluster_idxs.copy())
                        
                        # The points inside the refinement cuboid act as a manual brush / bridge
                        ref_inside_idxs = np.where(ref_inside_mask)[0]
                        new_cluster_idxs = np.union1d(new_cluster_idxs, ref_inside_idxs)
                        
                        if ref_action == "add":
                            cluster_idxs = np.union1d(cluster_idxs, new_cluster_idxs)
                        elif ref_action == "remove":
                            cluster_idxs = np.setdiff1d(cluster_idxs, new_cluster_idxs)
                    else:
                        QMessageBox.warning(self, "Invalid Picks", "Please pick exactly 2 points, or 0 points.")
                    
                    continue

                break # Exit the Stage 2/3 Loop completely

        self._btn_annotate.setEnabled(True)
        self._refresh_file_list()
        self._on_file_selection_changed()

    # ------------------------------------------------------------------
    # Manage annotations dialog
    # ------------------------------------------------------------------

    def _manage_annotations(self):
        items = self._file_list.selectedItems()
        if not items:
            return
        ply_name  = items[0].data(Qt.UserRole)
        file_data = self._folder_annotations.get(ply_name, {})
        anns      = list(file_data.get("annotations", []))

        dlg = ManageAnnotationsDialog(ply_name, anns, parent=self)
        if dlg.exec_() == QDialog.Accepted:
            remaining = dlg.get_remaining_annotations()
            # Re-number
            for i, a in enumerate(remaining, start=1):
                a["annotation_id"] = i

            base_name, _ = os.path.splitext(ply_name)
            ann_path = os.path.join(self._folder_path, f"{base_name}.json")

            if remaining:
                self._folder_annotations[ply_name] = dict(file_data, annotations=remaining)
                # Save updated file
                with open(ann_path, "w") as fh:
                    json.dump(self._folder_annotations[ply_name], fh, indent=2)
            else:
                # No annotations left → remove the key entirely so status shows ○ Ready
                self._folder_annotations.pop(ply_name, None)
                # Delete the JSON file if it exists
                if os.path.exists(ann_path):
                    os.remove(ann_path)

            # If the managed file is currently the active annotation session, sync
            # the in-memory state to match the freshly saved JSON. Without this,
            # annotation IDs and annotated-point-index sets become stale after a
            # deletion + re-number, breaking traceability for the current session.
            if ply_name == self._active_ply_name:
                self._annotations = list(remaining)
                self._rebuild_annotated_indices()

            n_remaining = len(remaining)
            n_removed   = len(anns) - n_remaining
            self._lbl_status.setText(
                f"Managed annotations for {ply_name}: "
                f"{n_removed} removed, {n_remaining} remaining."
            )
            self._refresh_file_list()
            self._on_file_selection_changed()

    # ------------------------------------------------------------------
    # Window close
    # ------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent):
        global _vis_global
        try:
            if _vis_global is not None:
                _vis_global.destroy_window()
        except Exception:
            pass
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Annotator")

    win = BranchAnnotationWindow()

    # If a folder was passed as CLI argument, load it immediately
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        win._load_folder(sys.argv[1])

    win.showMaximized()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
