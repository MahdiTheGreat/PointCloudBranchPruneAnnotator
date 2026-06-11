"""
Annotator
=========
Folder-based annotation workflow:
  1. Select a folder containing PLY point cloud files.
  2. Select a file and click "Annotate" to open the 3-D picking viewer.
  3. Annotations are stored in a single 'annotations.json' for the whole folder.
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
    • Press C to confirm (runs clustering & saves).  X to discard and retry.

  Press Q with 0 picks (Stage 1) to finish annotating the current file.

Based on:
  "3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)
"""

import sys
import os
import json
import copy
import datetime
from typing import Optional, Set, Tuple, List

# --- Redirect stdout and stderr to a log file ---
try:
    log_file = open("annotator_app.log", "a", encoding="utf-8")
    log_file.write(f"\n\n--- App Started at {datetime.datetime.now()} ---\n")
    sys.stdout = log_file
    sys.stderr = log_file
except Exception:
    pass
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

from PyQt5.QtCore    import Qt, QSize
from PyQt5.QtGui     import QFont, QCloseEvent, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QGroupBox, QMessageBox, QProgressBar,
    QListWidget, QListWidgetItem, QDialog,
    QAbstractItemView, QFrame
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DBSCAN_EPS         = 0.02       # neighbourhood radius for on-the-fly clustering
DBSCAN_MIN_SAMPLES = 10         # minimum points per cluster

# Cuboid (cut-plane) dimensions
CUBOID_HEIGHT = 0.0025          # along the branch axis (< DBSCAN_EPS → splits cluster)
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
    position: np.ndarray, direction: np.ndarray, height: float = CUBOID_HEIGHT
) -> o3d.geometry.TriangleMesh:
    """
    Create a flat cuboid (cut-plane indicator) at *position* oriented along *direction*.
    The cuboid is CUBOID_SIDE x CUBOID_SIDE in cross-section and *height* along the branch.
    """
    x_axis, y_axis, z_axis = _branch_axes(direction)
    R = np.column_stack((x_axis, y_axis, z_axis))

    s, h = CUBOID_SIDE, height
    box  = o3d.geometry.TriangleMesh.create_box(width=s, height=s, depth=h)
    # Centre the box at origin before rotating
    box.translate([-s / 2, -s / 2, -h / 2])
    box.paint_uniform_color([0.90, 0.30, 0.10])   # vivid orange-red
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

def cluster_from_seed(
    points: np.ndarray,
    seed_idx: int,
    exclude_mask: np.ndarray,
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> Optional[np.ndarray]:
    """
    Run DBSCAN on *points* excluding *exclude_mask* positions, then return the
    array of **original** point indices that belong to the same cluster as *seed_idx*.
    Returns None if the seed point is classified as noise (-1) or excluded.

    Parameters
    ----------
    points       : (N, 3) array of all point coordinates
    seed_idx     : index into *points* that seeds the target cluster
    exclude_mask : boolean array of length N — True = skip this point
    """
    if exclude_mask[seed_idx]:
        return None

    # Indices of the kept (non-excluded) points
    kept_indices = np.where(~exclude_mask)[0]          # shape (M,)
    kept_points  = points[kept_indices]                # shape (M, 3)

    db     = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(kept_points)
    labels = db.labels_                                # shape (M,)

    # Which kept-index corresponds to our seed?
    seed_kept_pos = np.searchsorted(kept_indices, seed_idx)
    if seed_kept_pos >= len(kept_indices) or kept_indices[seed_kept_pos] != seed_idx:
        return None   # seed somehow not in kept set

    seed_label = labels[seed_kept_pos]
    if seed_label == -1:
        return None   # seed is noise

    # Original indices of all points in the same cluster
    cluster_orig_indices = kept_indices[labels == seed_label]
    return cluster_orig_indices


# ---------------------------------------------------------------------------
# Cuboid review (first-person flight-sim view)
# ---------------------------------------------------------------------------

def review_cuboid(
    pcd: o3d.geometry.PointCloud,
    cuboid_mesh: o3d.geometry.TriangleMesh,
    position: np.ndarray,
    direction: np.ndarray,
) -> Tuple[str, np.ndarray, np.ndarray]:
    """
    First-person flight-sim cuboid placement review.
    Returns (action, final_center_xyz, rotation_matrix_3x3).
    Action is one of: "confirm", "discard", "skip".

    The rotation matrix columns are [x_axis, y_axis, z_axis] where z_axis
    is the branch direction used for the cuboid orientation.
    """
    action = ["discard"]

    x_axis, y_axis, z_axis = _branch_axes(direction)

    state = {
        "pos":      position.copy(),
        "fwd":      z_axis.copy(),
        "up":       y_axis.copy(),
        "right":    x_axis.copy(),
        "zoom":     0.05,
    }



    def update_camera(vis, init=False, force=False):
        if not init and not force:
            return
        vc = vis.get_view_control()
        if vc is not None:
            # Look exactly at the centre of the cut-plane
            lookat = state["pos"]
            # Position camera directly above the gripper, looking down
            # so the thin cut-plane is viewed edge-on (as a line).
            front  = state["up"]
            vc.set_lookat(lookat)
            vc.set_front(front)
            # The top of the screen points forward along the branch
            vc.set_up(state["fwd"])
            if init:
                vc.set_zoom(state["zoom"])

    def on_discard(vis):
        action[0] = "discard"
        vis.close()
        return False

    def on_confirm(vis):
        action[0] = "confirm"
        vis.close()
        return False

    def on_skip(vis):
        action[0] = "skip"
        vis.close()
        return False

    def on_recenter_camera(vis):
        update_camera(vis, force=True)
        return False

    def get_rot_cb(axis, sign):
        def cb(vis):
            angle    = np.radians(3 * sign)
            rot_axis = [state["right"], state["up"], state["fwd"]][axis]
            R        = o3d.geometry.get_rotation_matrix_from_axis_angle(rot_axis * angle)
            cuboid_mesh.rotate(R, center=state["pos"])
            vis.update_geometry(cuboid_mesh)
            state["fwd"]   = R @ state["fwd"]
            state["up"]    = R @ state["up"]
            state["right"] = R @ state["right"]
            update_camera(vis)
            return False
        return cb

    def get_trans_cb(axis, sign):
        def cb(vis):
            step  = 0.003 * sign
            delta = [state["right"], state["up"], state["fwd"]][axis] * step
            state["pos"] += delta
            cuboid_mesh.translate(delta, relative=True)
            vis.update_geometry(cuboid_mesh)
            update_camera(vis)
            return False
        return cb

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        window_name=(
            "Stage 2: Pilot Gripper  |  C: Confirm  X: Discard  B: Skip Cluster  T: Recenter Camera  "
            "|  W/S Pitch  A/D Yaw  Q/E Roll  |  Arrows Strafe  R/F Thrust"
        ),
        width=1280, height=720,
    )
    vis.add_geometry(pcd)
    vis.add_geometry(cuboid_mesh)

    # Sphere marker at original pruning point
    max_ext = pcd.get_axis_aligned_bounding_box().get_max_extent()
    marker  = o3d.geometry.TriangleMesh.create_sphere(radius=max_ext * 0.006, resolution=30)
    verts   = np.asarray(marker.vertices)
    vcols   = np.zeros_like(verts)
    vcols[:, 0] = 1.0
    vcols[:, 1] = 0.6 + np.random.uniform(-0.1, 0.1, len(verts))
    vcols[:, 2] = np.random.uniform(0.0, 0.08, len(verts))
    marker.vertex_colors = o3d.utility.Vector3dVector(vcols)
    marker.compute_vertex_normals()
    marker.translate(position)
    vis.add_geometry(marker)

    # Dynamic zoom based on cuboid vs cloud size
    pcd_ext  = np.linalg.norm(pcd.get_axis_aligned_bounding_box().get_extent())
    cub_ext  = np.linalg.norm(cuboid_mesh.get_axis_aligned_bounding_box().get_extent())
    if pcd_ext > 1e-6:
        state["zoom"] = max(0.01, min((cub_ext / pcd_ext) * 3.5, 1.0))

    update_camera(vis, init=True)

    opt = vis.get_render_option()
    if opt:
        opt.point_size = 2.0
        opt.background_color = np.array([0.05, 0.05, 0.05])

    vis.register_key_callback(ord('C'), on_confirm)
    vis.register_key_callback(ord('X'), on_discard)
    vis.register_key_callback(ord('B'), on_skip)
    vis.register_key_callback(ord('T'), on_recenter_camera)
    vis.register_key_callback(ord('W'), get_rot_cb(0, -1))
    vis.register_key_callback(ord('S'), get_rot_cb(0,  1))
    vis.register_key_callback(ord('A'), get_rot_cb(1, -1))
    vis.register_key_callback(ord('D'), get_rot_cb(1,  1))
    vis.register_key_callback(ord('Q'), get_rot_cb(2,  1))
    vis.register_key_callback(ord('E'), get_rot_cb(2, -1))
    vis.register_key_callback(265, get_trans_cb(1,  1))   # Up arrow
    vis.register_key_callback(264, get_trans_cb(1, -1))   # Down arrow
    vis.register_key_callback(263, get_trans_cb(0,  1))   # Left arrow
    vis.register_key_callback(262, get_trans_cb(0, -1))   # Right arrow
    vis.register_key_callback(ord('R'), get_trans_cb(2,  1))
    vis.register_key_callback(ord('F'), get_trans_cb(2, -1))

    vis.run()
    vis.destroy_window()

    final_center = state["pos"].copy()
    final_R      = np.column_stack((state["right"], state["up"], state["fwd"]))
    return action[0], final_center, final_R


def review_cluster(pcd: o3d.geometry.PointCloud, cluster_idxs: np.ndarray, seed_coord: np.ndarray) -> str:
    """
    Stage 3: Review cluster point cloud.
    Returns "confirm", "reject" (if X pressed), or "abort" (if Q or window closed).
    """
    action = ["abort"]

    def on_confirm(vis):
        action[0] = "confirm"
        vis.close()
        return False

    def on_discard(vis):
        action[0] = "reject"
        vis.close()
        return False

    display = copy.deepcopy(pcd)
    colors = np.asarray(display.colors)
    colors[cluster_idxs] = COLOR_ACTIVE
    display.colors = o3d.utility.Vector3dVector(colors)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        window_name="Stage 3: Review Cluster  |  C: Confirm & Save  X: Reject & Reposition Cuboid",
        width=1280, height=720,
    )
    vis.add_geometry(display)
    
    vc = vis.get_view_control()
    if vc:
        vc.set_lookat(seed_coord)
        vc.set_zoom(0.3)
        vc.set_front([0.5, 0.5, 0.5])
        vc.set_up([0.0, 1.0, 0.0])
    
    opt = vis.get_render_option()
    if opt:
        opt.point_size = 2.0
        opt.background_color = np.array([0.05, 0.05, 0.05])

    vis.register_key_callback(ord('C'), on_confirm)
    vis.register_key_callback(ord('X'), on_discard)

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
        opt.point_size = 2.0
        opt.background_color = np.array([0.05, 0.05, 0.05])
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
            pt   = ann.get("pruning_point", {})
            xyz  = pt.get("coordinates_xyz", [0, 0, 0])
            npts = ann.get("branch_point_count", "?")
            aid  = ann.get("annotation_id", "?")
            text = (
                f"[{aid}]  Pruning @ ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"
                f"  |  {npts:,} branch pts" if isinstance(npts, int)
                else f"[{aid}]  Pruning @ ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"
                f"  |  {npts} branch pts"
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
        self.setGeometry(100, 100, 860, 620)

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
            "2. Select a PLY file from the list and click 'Annotate Selected File'.\n"
            "3. Use Shift + Left Click to pick exactly two points on the SAME branch:\n"
            "   • First point: The exact pruning location.\n"
            "   • Second point: A hint point on the same target branch (seeds the cluster).\n"
            "4. Press Q or Escape \u2014 a cut-plane cuboid spawns at the pruning point.\n\n"
            "Stage 2: Pilot Cuboid (First-Person View)\n"
            "Pilot the cuboid to the cut plane: W/S (Pitch) | A/D (Yaw) | Q/E (Roll) | Arrows (Strafe) | R/F (Thrust)\n"
            "• C = Confirm & cluster | X = Discard | B = Skip Cluster | T = Recenter Camera\n\n"
            "Stage 3: Review Cluster\n"
            "• C = Accept cluster & save | X = Reject cluster & reposition cuboid"
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("color: #aaa; font-size: 10pt;")
        root.addWidget(instructions)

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

        # Calculate average point distance to set dynamic sizing
        distances = pcd.compute_nearest_neighbor_distance()
        if len(distances) > 0:
            avg_dist = np.mean(distances)
            self.dbscan_eps = float(avg_dist * 2.5)
            self.cuboid_height = float(avg_dist * 1.5)
        else:
            self.dbscan_eps = DBSCAN_EPS
            self.cuboid_height = CUBOID_HEIGHT

        self._active_ply_name = ply_name
        self._active_raw_pcd  = pcd

        # Restore existing annotations for this file
        file_data = self._folder_annotations.get(ply_name, {})
        self._annotations = list(file_data.get("annotations", []))
        # Rebuild the set of already-annotated point indices from stored data
        self._annotated_point_indices = set()
        for ann in self._annotations:
            for idx in ann.get("branch_point_indices", []):
                self._annotated_point_indices.add(int(idx))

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
            "dbscan_eps":         self.dbscan_eps,
            "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
            "cuboid_height":      self.cuboid_height,
            "cuboid_side":        CUBOID_SIDE,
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
        round_num  = len(self._annotations)

        while True:
            round_num_display = round_num + 1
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

            if np.linalg.norm(direction) < 1e-9:
                QMessageBox.warning(
                    self, "Points Too Close",
                    "The two picked points are in the same position.\n\n"
                    "Please pick two distinct points.\n\nThe viewer will reopen."
                )
                continue

            # ------ Stage 2 & 3 Loop -------------------------------------
            while True:
                cuboid_mesh = create_cuboid_mesh(np.array(pruning_coord), direction, height=self.cuboid_height)

                self._lbl_status.setText(
                    f"[Round {round_num_display}]  Stage 2: Place cuboid. "
                    "C = Confirm, X = Discard, B = Skip Cluster."
                )
                QApplication.processEvents()

                action, cub_center, cub_R = review_cuboid(
                    display_pcd, cuboid_mesh, np.array(pruning_coord), direction
                )

                if action == "discard":
                    self._lbl_status.setText(
                        f"[Round {round_num_display}]  Cuboid discarded. Please pick points again."
                    )
                    QApplication.processEvents()
                    break

                if action == "skip":
                    round_num += 1
                    
                    T_matrix = np.eye(4)
                    T_matrix[:3, :3] = cub_R
                    T_matrix[:3, 3] = cub_center

                    ann_entry = {
                        "annotation_id":       round_num,
                        "pruning_point_index": pruning_idx,
                        "transformation_matrix": T_matrix.tolist(),
                        "branch_point_count":  0,
                        "branch_point_indices": [],
                    }
                    self._annotations.append(ann_entry)
                    out_path = self._save_active_file_annotations()

                    msg = (
                        f"✔  [{round_num}]  Pruning @ "
                        f"({pruning_coord[0]:.3f}, {pruning_coord[1]:.3f}, {pruning_coord[2]:.3f})  |  "
                        f"Cluster skipped  →  saved."
                    )
                    self._lbl_result.setText(msg)
                    QApplication.processEvents()
                    print(
                        f"[Annotation {round_num}] "
                        f"Pruning idx={pruning_idx}  Branch pts=0 (skipped)  "
                        f"→ {out_path}"
                    )
                    break

                # action == "confirm"
                # ------ Clustering after confirmation -----------------------
                self._lbl_status.setText(
                    f"[Round {round_num_display}]  Running DBSCAN clustering…"
                )
                QApplication.processEvents()

                inside_mask = points_inside_cuboid(all_points, cub_center, cub_R, height=self.cuboid_height)
                
                # Exclude the entire half-space opposite to the seed point
                normal_vec = cub_R[:, 2] # The Z-axis of the cuboid is the cut-plane normal
                seed_vec = np.array(seed_coord) - cub_center
                seed_sign = np.sign(np.dot(seed_vec, normal_vec))
                if seed_sign == 0:
                    seed_sign = 1.0
                
                points_vec = all_points - cub_center
                points_sign = np.sign(np.dot(points_vec, normal_vec))
                
                # Mask points that are strictly on the wrong side of the plane
                wrong_half_mask = (points_sign != seed_sign) & (points_sign != 0)
                combined_mask = inside_mask | wrong_half_mask

                cluster_idxs = cluster_from_seed(
                    all_points, seed_idx, exclude_mask=combined_mask, eps=self.dbscan_eps
                )

                if cluster_idxs is None:
                    QMessageBox.warning(
                        self, "Clustering Failed",
                        "The seed point (2nd pick) ended up as a DBSCAN noise point after the "
                        "cuboid cut, or is inside the cuboid.\n\n"
                        "Try repositioning the cuboid so it doesn't exclude the seed point, "
                        "or pick a different seed point closer to the branch centre.\n\n"
                        "The viewer will reopen."
                    )
                    continue

                # ------ Stage 3: Cluster Review ------------------------------
                self._lbl_status.setText(
                    f"[Round {round_num_display}]  Stage 3: Review cluster. C = Confirm, X = Reject."
                )
                QApplication.processEvents()

                cluster_action = review_cluster(display_pcd, cluster_idxs, np.array(seed_coord))
                
                if cluster_action == "reject":
                    self._lbl_status.setText(
                        f"[Round {round_num_display}]  Cluster rejected. Reposition cuboid."
                    )
                    QApplication.processEvents()
                    continue
                elif cluster_action == "abort":
                    self._lbl_status.setText(
                        f"[Round {round_num_display}]  Annotation aborted. Returning to picking."
                    )
                    QApplication.processEvents()
                    break

                round_num += 1
                
                T_matrix = np.eye(4)
                T_matrix[:3, :3] = cub_R
                T_matrix[:3, 3] = cub_center

                ann_entry = {
                    "annotation_id":       round_num,
                    "pruning_point_index": pruning_idx,
                    "transformation_matrix": T_matrix.tolist(),
                    "branch_point_count":  int(len(cluster_idxs)),
                    "branch_point_indices": cluster_idxs.tolist(),
                }
                self._annotations.append(ann_entry)

                for i in cluster_idxs:
                    self._annotated_point_indices.add(int(i))

                out_path = self._save_active_file_annotations()

                msg = (
                    f"✔  [{round_num}]  Pruning @ "
                    f"({pruning_coord[0]:.3f}, {pruning_coord[1]:.3f}, {pruning_coord[2]:.3f})  |  "
                    f"{len(cluster_idxs):,} branch pts detected  →  saved."
                )
                self._lbl_result.setText(msg)
                QApplication.processEvents()
                print(
                    f"[Annotation {round_num}] "
                    f"Pruning idx={pruning_idx}  Branch pts={len(cluster_idxs):,}  "
                    f"→ {out_path}"
                )
                break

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

    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
