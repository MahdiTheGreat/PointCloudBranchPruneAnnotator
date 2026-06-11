"""
PointCloudBranchPruneAnnotator
=====================================
Folder-based annotation workflow:
  1. Select a folder containing PLY point cloud files.
  2. The file list shows which files are ready, annotated, or missing clusters.
  3. Select a file and click "Annotate" to open the 3-D picking viewer.
  4. Annotations are stored in a single 'annotations.json' for the whole folder.
  5. Select an already-annotated file and click "Manage Annotations" to view,
     delete individual annotations, or clear all annotations for that file.

Prerequisites
-------------
Run  clusterPly.py  on the folder first to pre-compute DBSCAN clusters:
    uv run clusterPly.py /path/to/folder

Annotation workflow (per file)
-------------------------------
Each round in the 3-D viewer:
  1. Shift + Left Click on the PRUNING POINT   (1st pick)
  2. Shift + Left Click on ANY POINT ON THE SAME BRANCH  (2nd pick)
  3. Press Q — a 3D gripper is generated.
  4. A review window opens (first-person flight-sim view).
     Press C to confirm and save, or X to discard and retry.
  Press Q with 0 picks to finish annotating the current file.

Based on:
  "3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)
"""

import sys
import os
import json
import copy
from typing import Optional, Dict, Set, Tuple, List

# Force X11 (xcb) backend on GNOME Wayland
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["XDG_SESSION_TYPE"] = "x11"
os.environ["GDK_BACKEND"]      = "x11"
if "WAYLAND_DISPLAY" in os.environ:
    del os.environ["WAYLAND_DISPLAY"]

import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN

from PyQt5.QtCore    import Qt
from PyQt5.QtGui     import QFont, QCloseEvent, QColor, QPixmap, QPainter, QIcon
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QGroupBox, QMessageBox, QProgressBar,
    QListWidget, QListWidgetItem, QDialog,
    QDialogButtonBox, QAbstractItemView, QSplitter,
    QFrame
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DBSCAN_EPS         = 0.02
DBSCAN_MIN_SAMPLES = 10
ANNOTATIONS_FILE   = "annotations.json"

STATUS_READY       = "ready"        # clusters exist, no annotations yet
STATUS_ANNOTATED   = "annotated"    # has at least 1 annotation
STATUS_NO_CLUSTERS = "no_clusters"  # .npz file missing

STATUS_ICONS = {
    STATUS_READY:       "○",
    STATUS_ANNOTATED:   "✅",
    STATUS_NO_CLUSTERS: "⚠️",
}
STATUS_TIPS = {
    STATUS_READY:       "Ready to annotate",
    STATUS_ANNOTATED:   "Has annotations — click Manage to review/delete",
    STATUS_NO_CLUSTERS: "Missing cluster data — run clusterPly.py first",
}


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def generate_distinct_colors(n: int) -> np.ndarray:
    """Return (n, 3) array of visually distinct RGB colours in [0, 1]."""
    colors = []
    golden_ratio_conjugate = 0.618033988749895
    hue = 0.1  # Starting hue
    for i in range(n):
        hue = (hue + golden_ratio_conjugate) % 1.0
        h      = hue * 6.0
        sector = int(h)
        f      = h - sector
        p = 0.95 * (1.0 - 0.75)
        q = 0.95 * (1.0 - 0.75 * f)
        t = 0.95 * (1.0 - 0.75 * (1.0 - f))
        v = 0.95
        lut = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
        colors.append(lut[sector % 6])
    return np.array(colors, dtype=np.float64)


# ---------------------------------------------------------------------------
# Clustering helpers
# ---------------------------------------------------------------------------

def apply_labels_to_pcd(
    pcd: o3d.geometry.PointCloud,
    labels: np.ndarray,
    label_to_color: Dict[int, np.ndarray],
) -> o3d.geometry.PointCloud:
    """Return a coloured copy of *pcd* using *label_to_color*."""
    points = np.asarray(pcd.points)
    point_colors = np.zeros((len(points), 3), dtype=np.float64)
    for lbl, color in label_to_color.items():
        mask = labels == lbl
        point_colors[mask] = color
    coloured = copy.deepcopy(pcd)
    coloured.colors = o3d.utility.Vector3dVector(point_colors)
    return coloured


def load_clusters(ply_path: str) -> Optional[Tuple[np.ndarray, int, Dict[int, np.ndarray]]]:
    """
    Load pre-computed DBSCAN labels from the companion .npz file.
    Returns (labels, n_clusters, label_to_color) or None if .npz is missing.
    """
    npz_path = os.path.splitext(ply_path)[0] + "_clusters.npz"
    if not os.path.isfile(npz_path):
        return None
    data       = np.load(npz_path)
    labels     = data["labels"].astype(np.int64)
    n_clusters = int(data["n_clusters"])
    unique     = sorted(set(labels.tolist()))
    palette    = generate_distinct_colors(n_clusters)
    lbl_to_col: Dict[int, np.ndarray] = {}
    ci = 0
    for lbl in unique:
        if lbl == -1:
            lbl_to_col[lbl] = np.array([0.25, 0.25, 0.25])
        else:
            lbl_to_col[lbl] = palette[ci]; ci += 1
    return labels, n_clusters, lbl_to_col


# ---------------------------------------------------------------------------
# Gripper creation
# ---------------------------------------------------------------------------

def create_gripper_mesh(
    position: np.ndarray, direction: np.ndarray
) -> o3d.geometry.TriangleMesh:
    dir_norm = np.linalg.norm(direction)
    z_axis   = direction / dir_norm if dir_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    x_axis   = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis  -= np.dot(x_axis, z_axis) * z_axis
    x_axis  /= np.linalg.norm(x_axis)
    y_axis   = np.cross(z_axis, x_axis)
    R        = np.column_stack((x_axis, y_axis, z_axis))

    base    = o3d.geometry.TriangleMesh.create_box(width=0.08, height=0.02, depth=0.02)
    base.translate([-0.04, -0.01, -0.02]); base.paint_uniform_color([0.8, 0.2, 0.2])
    f1      = o3d.geometry.TriangleMesh.create_box(width=0.01, height=0.02, depth=0.06)
    f1.translate([-0.04, -0.01, 0.0]);   f1.paint_uniform_color([0.2, 0.2, 0.8])
    f2      = o3d.geometry.TriangleMesh.create_box(width=0.01, height=0.02, depth=0.06)
    f2.translate([0.03,  -0.01, 0.0]);   f2.paint_uniform_color([0.2, 0.2, 0.8])

    gripper = base + f1 + f2
    gripper.rotate(R, center=(0, 0, 0))
    gripper.translate(position)
    return gripper


# ---------------------------------------------------------------------------
# Gripper review (first-person flight-sim view)
# ---------------------------------------------------------------------------

def review_gripper(
    pcd: o3d.geometry.PointCloud,
    gripper_mesh: o3d.geometry.TriangleMesh,
    position: np.ndarray,
    direction: np.ndarray,
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    First-person flight-sim gripper review.
    Returns (confirmed, 4x4_transform_matrix).
    """
    confirmed = [True]

    dir_norm = np.linalg.norm(direction)
    z_axis   = direction / dir_norm if dir_norm >= 1e-6 else np.array([0.0, 0.0, 1.0])
    x_axis   = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis  -= np.dot(x_axis, z_axis) * z_axis
    x_axis  /= np.linalg.norm(x_axis)
    y_axis   = np.cross(z_axis, x_axis)

    state = {"pos": position.copy(), "fwd": z_axis, "up": y_axis, "right": x_axis, "zoom": 0.05, "tracking": True}
    
    # Move gripper backwards from the exact pruning point initially
    offset = -z_axis * 0.10
    state["pos"] += offset
    gripper_mesh.translate(offset, relative=True)

    def update_camera(vis, init=False):
        if not init and not state["tracking"]:
            return
        vc = vis.get_view_control()
        if vc is not None:
            lookat = state["pos"] + state["fwd"] * 0.1 + state["up"] * 0.08
            front  = -state["fwd"] + state["up"] * 0.35
            front /= np.linalg.norm(front)
            vc.set_lookat(lookat); vc.set_front(front); vc.set_up(state["up"])
            if init:
                vc.set_zoom(state["zoom"])

    def on_discard(vis): confirmed[0] = False; vis.close(); return False
    def on_confirm(vis): confirmed[0] = True;  vis.close(); return False
    def on_toggle_tracking(vis):
        state["tracking"] = not state["tracking"]
        if state["tracking"]:
            update_camera(vis, init=False)
        return False

    def get_rot_cb(axis, sign):
        def cb(vis):
            angle    = np.radians(5 * sign)
            rot_axis = [state["right"], state["up"], state["fwd"]][axis]
            R        = o3d.geometry.get_rotation_matrix_from_axis_angle(rot_axis * angle)
            gripper_mesh.rotate(R, center=state["pos"])
            vis.update_geometry(gripper_mesh)
            state["fwd"]   = R @ state["fwd"]
            state["up"]    = R @ state["up"]
            state["right"] = R @ state["right"]
            update_camera(vis); return False
        return cb

    def get_trans_cb(axis, sign):
        def cb(vis):
            step  = 0.005 * sign
            delta = [state["right"], state["up"], state["fwd"]][axis] * step
            state["pos"] += delta
            gripper_mesh.translate(delta, relative=True)
            vis.update_geometry(gripper_mesh)
            update_camera(vis); return False
        return cb

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        window_name=(
            "Review Gripper  |  'C': Confirm  'X': Discard  'T': Toggle Tracking  "
            "|  W/S Pitch  A/D Yaw  Q/E Roll  |  Arrows Strafe  R/F Thrust"
        ),
        width=1280, height=720,
    )
    vis.add_geometry(pcd)
    vis.add_geometry(gripper_mesh)

    # Orange "textured" sphere marks the original pruning point
    max_ext = pcd.get_axis_aligned_bounding_box().get_max_extent()
    marker  = o3d.geometry.TriangleMesh.create_sphere(radius=max_ext * 0.005, resolution=30)
    
    # Texture by assigning slightly varying orange colors to vertices
    vertices = np.asarray(marker.vertices)
    colors = np.zeros_like(vertices)
    colors[:, 0] = 1.0  # R
    colors[:, 1] = 0.6 + np.random.uniform(-0.15, 0.15, len(vertices))  # G
    colors[:, 2] = np.random.uniform(0.0, 0.1, len(vertices))  # B
    marker.vertex_colors = o3d.utility.Vector3dVector(colors)
    marker.compute_vertex_normals()
    
    marker.translate(position)
    vis.add_geometry(marker)

    # Dynamic zoom
    pcd_ext     = np.linalg.norm(pcd.get_axis_aligned_bounding_box().get_extent())
    grip_ext    = np.linalg.norm(gripper_mesh.get_axis_aligned_bounding_box().get_extent())
    if pcd_ext > 1e-6:
        state["zoom"] = max(0.01, min((grip_ext / pcd_ext) * 2.5, 1.0))

    update_camera(vis, init=True)

    opt = vis.get_render_option()
    if opt:
        opt.point_size = 2.0
        opt.background_color = np.array([0.05, 0.05, 0.05])

    vis.register_key_callback(ord('C'), on_confirm)
    vis.register_key_callback(ord('X'), on_discard)
    vis.register_key_callback(ord('T'), on_toggle_tracking)
    vis.register_key_callback(ord('W'), get_rot_cb(0, -1))
    vis.register_key_callback(ord('S'), get_rot_cb(0,  1))
    vis.register_key_callback(ord('A'), get_rot_cb(1, -1))
    vis.register_key_callback(ord('D'), get_rot_cb(1,  1))
    vis.register_key_callback(ord('Q'), get_rot_cb(2,  1))
    vis.register_key_callback(ord('E'), get_rot_cb(2, -1))
    vis.register_key_callback(265, get_trans_cb(1,  1))   # Up
    vis.register_key_callback(264, get_trans_cb(1, -1))   # Down
    vis.register_key_callback(263, get_trans_cb(0,  1))   # Left
    vis.register_key_callback(262, get_trans_cb(0, -1))   # Right
    vis.register_key_callback(ord('R'), get_trans_cb(2,  1))
    vis.register_key_callback(ord('F'), get_trans_cb(2, -1))

    vis.run(); vis.destroy_window()

    T = np.eye(4)
    T[:3, 0] = state["right"]; T[:3, 1] = state["up"]
    T[:3, 2] = state["fwd"];   T[:3, 3] = state["pos"]
    return confirmed[0], T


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

    def __init__(self, ply_name: str, annotations: list, lbl_to_col: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Manage Annotations — {ply_name}")
        self.setMinimumSize(700, 400)
        self._annotations = list(annotations)  # local working copy
        self._lbl_to_col = lbl_to_col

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
            cid  = ann.get("branch_cluster_id", "?")
            npts = ann.get("branch_point_count", "?")
            aid  = ann.get("annotation_id", "?")
            text = (
                f"[{aid}]  Pruning @ ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"
                f"  |  Cluster {cid}  |  {npts:,} branch pts"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, aid)
            
            if cid in self._lbl_to_col:
                col = self._lbl_to_col[cid]
                qcolor = QColor(int(col[0]*255), int(col[1]*255), int(col[2]*255))
                pixmap = QPixmap(16, 16)
                pixmap.fill(qcolor)
                painter = QPainter(pixmap)
                painter.setPen(QColor(0, 0, 0))
                painter.drawRect(0, 0, 15, 15)
                painter.end()
                item.setIcon(QIcon(pixmap))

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

    _ANNOTATED_GREY = np.array([0.38, 0.38, 0.38], dtype=np.float64)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PointCloudBranchPruneAnnotator")
        self.setGeometry(100, 100, 860, 620)

        self._folder_path: str = ""
        self._ply_files:   List[str] = []          # just basenames

        # Per-file active state (populated when user selects a file)
        self._active_ply_name:    str = ""
        self._active_raw_pcd:     Optional[o3d.geometry.PointCloud] = None
        self._active_coloured_pcd: Optional[o3d.geometry.PointCloud] = None
        self._active_labels:      Optional[np.ndarray] = None
        self._active_label_color: Dict[int, np.ndarray] = {}
        self._active_n_clusters:  int = 0

        # Folder-wide annotations (keyed by ply basename)
        self._folder_annotations: Dict[str, dict] = {}

        # Per-session annotation state for the active file
        self._annotations:            list = []
        self._annotated_cluster_ids:  Set[int] = set()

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
        title = QLabel("PointCloudBranchPruneAnnotator")
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title.setStyleSheet("color: #2ecc71;")
        root.addWidget(title)

        instructions = QLabel(
            "Welcome to PointCloudBranchPruneAnnotator!\n\n"
            "Stage 1: Point Cloud Setup & Picking\n"
            "1. Select a folder containing PLY files (pre-cluster with clusterPly.py first).\n"
            "2. Select a PLY file from the list and click 'Annotate Selected File'.\n"
            "3. Use Shift + Left Click to pick exactly two points on the SAME branch:\n"
            "   • First point: The exact pruning location.\n"
            "   • Second point: A hint point on the same target branch.\n"
            "4. Press Q or Escape to generate the virtual gripper.\n\n"
            "Stage 2: Gripper Piloting (First-Person View)\n"
            "The camera is attached directly to the gripper. Pilot it into position:\n"
            "• Orientation: W/S (Pitch Up/Down) | A/D (Yaw Left/Right) | Q/E (Roll CCW/CW)\n"
            "• Translation: Arrow Keys (Strafe Up/Down/Left/Right) | R/F (Thrust Forward/Backward)\n"
            "• Actions: Press C to confirm (save), X to discard, T to toggle camera tracking."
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

        legend = QLabel("  ○ Ready   ✅ Annotated   ⚠️ Missing clusters (run clusterPly.py first)")
        legend.setStyleSheet("color: #888; font-size: 9pt;")
        list_layout.addWidget(legend)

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

        # Load existing annotations file if present
        ann_path = os.path.join(folder, ANNOTATIONS_FILE)
        if os.path.isfile(ann_path):
            try:
                with open(ann_path) as fh:
                    data = json.load(fh)
                self._folder_annotations = data.get("files", {})
            except Exception:
                self._folder_annotations = {}
        else:
            self._folder_annotations = {}

        # Enumerate PLY files
        self._ply_files = sorted(
            f for f in os.listdir(folder) if f.lower().endswith(".ply")
        )

        self._refresh_file_list()
        self._lbl_status.setText(
            f"Loaded folder: {folder}  —  {len(self._ply_files)} PLY file(s) found."
        )
        self._btn_annotate.setEnabled(False)
        self._btn_manage.setEnabled(False)

    def _refresh_file_list(self):
        self._file_list.clear()
        for name in self._ply_files:
            npz  = os.path.join(self._folder_path, os.path.splitext(name)[0] + "_clusters.npz")
            anns = self._folder_annotations.get(name, {}).get("annotations", [])

            if not os.path.isfile(npz):
                status = STATUS_NO_CLUSTERS
            elif anns:
                status = STATUS_ANNOTATED
            else:
                status = STATUS_READY

            icon = STATUS_ICONS[status]
            tip  = STATUS_TIPS[status]
            n_anns = len(anns)
            label  = f"  {icon}  {name}"
            if status == STATUS_ANNOTATED:
                label += f"   [{n_anns} annotation(s)]"

            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, name)
            item.setToolTip(tip)
            if status == STATUS_NO_CLUSTERS:
                item.setForeground(QColor("#e67e22"))
            elif status == STATUS_ANNOTATED:
                item.setForeground(QColor("#2ecc71"))
            self._file_list.addItem(item)

    def _on_file_selection_changed(self):
        items = self._file_list.selectedItems()
        if not items:
            self._btn_annotate.setEnabled(False)
            self._btn_manage.setEnabled(False)
            return
        name = items[0].data(Qt.UserRole)
        npz  = os.path.join(self._folder_path, os.path.splitext(name)[0] + "_clusters.npz")
        anns = self._folder_annotations.get(name, {}).get("annotations", [])

        has_clusters = os.path.isfile(npz)
        self._btn_annotate.setEnabled(has_clusters)
        self._btn_manage.setEnabled(bool(anns))

    # ------------------------------------------------------------------
    # Load active file
    # ------------------------------------------------------------------

    def _load_active_file(self, ply_name: str) -> bool:
        """Load PLY + clusters for the selected file. Returns False on failure."""
        ply_path = os.path.join(self._folder_path, ply_name)
        self._lbl_status.setText(f"Loading {ply_name} …")
        QApplication.processEvents()

        try:
            pcd = o3d.io.read_point_cloud(ply_path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc)); return False

        if len(pcd.points) == 0:
            QMessageBox.warning(self, "Empty File", f"{ply_name} contains no points."); return False

        result = load_clusters(ply_path)
        if result is None:
            QMessageBox.warning(
                self, "No Cluster Data",
                f"Cluster file not found for {ply_name}.\n\n"
                "Please run clusterPly.py on this folder first:\n\n"
                f"    uv run clusterPly.py \"{self._folder_path}\""
            ); return False

        labels, n_clusters, lbl_color = result
        coloured = apply_labels_to_pcd(pcd, labels, lbl_color)

        self._active_ply_name     = ply_name
        self._active_raw_pcd      = pcd
        self._active_coloured_pcd = coloured
        self._active_labels       = labels
        self._active_label_color  = lbl_color
        self._active_n_clusters   = n_clusters

        # Restore existing annotations for this file
        file_data = self._folder_annotations.get(ply_name, {})
        self._annotations           = list(file_data.get("annotations", []))
        self._annotated_cluster_ids = {
            a.get("branch_cluster_id") for a in self._annotations
        }

        self._lbl_status.setText(
            f"Loaded {ply_name}  ({len(pcd.points):,} pts,  {n_clusters} clusters). "
            f"Existing annotations: {len(self._annotations)}."
        )
        return True

    # ------------------------------------------------------------------
    # Annotation save
    # ------------------------------------------------------------------

    def _save_folder_annotations(self):
        """Write folder-wide annotations.json."""
        ann_path = os.path.join(self._folder_path, ANNOTATIONS_FILE)

        # Merge current file's annotations back into the folder dict
        self._folder_annotations[self._active_ply_name] = {
            "n_clusters":         self._active_n_clusters,
            "dbscan_eps":         DBSCAN_EPS,
            "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
            "annotations":        self._annotations,
        }

        with open(ann_path, "w") as fh:
            json.dump(
                {
                    "folder": self._folder_path,
                    "dbscan_eps":         DBSCAN_EPS,
                    "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
                    "files": self._folder_annotations,
                },
                fh, indent=2,
            )
        return ann_path

    # ------------------------------------------------------------------
    # Annotation loop
    # ------------------------------------------------------------------

    def _build_display_pcd(self) -> o3d.geometry.PointCloud:
        display = copy.deepcopy(self._active_coloured_pcd)
        if self._annotated_cluster_ids:
            colors = np.asarray(display.colors).copy()
            for cid in self._annotated_cluster_ids:
                colors[self._active_labels == cid] = self._ANNOTATED_GREY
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

        all_points = np.asarray(self._active_coloured_pcd.points)
        round_num  = len(self._annotations)

        while True:
            round_num_display = round_num + 1
            n_done  = len(self._annotations)
            n_grey  = len(self._annotated_cluster_ids)

            win_title = (
                f"[{ply_name}]  Round {round_num_display}  |  "
                f"{n_done} annotation(s) saved  |  {n_grey} cluster(s) greyed out  |  "
                "Shift+Click: 1st=pruning pt, 2nd=branch pt  |  Q=generate gripper"
            )
            self._lbl_status.setText(
                f"[Round {round_num_display}]  Shift+Click the PRUNING POINT first, "
                "then any point on the SAME BRANCH. "
                "Press Q to review gripper. Pick 0 points + Q to finish."
            )
            QApplication.processEvents()

            display_pcd = self._build_display_pcd()
            picked      = pick_points(display_pcd, window_name=win_title)
            n_picked    = len(picked)

            if n_picked == 0:
                self._lbl_status.setText(
                    f"Annotation session ended. {len(self._annotations)} pair(s) saved in total."
                )
                print(f"\n[Annotation] Session ended. {len(self._annotations)} pair(s) saved.")
                break

            if n_picked == 1:
                QMessageBox.warning(
                    self, "Only 1 Point Picked",
                    "You picked only 1 point, but exactly 2 are required:\n\n"
                    "  1st  →  pruning point\n"
                    "  2nd  →  any point on the SAME branch\n\n"
                    "Tip: to end the session, press Q without picking anything.\n\n"
                    "The viewer will reopen — please try again."
                ); continue

            if n_picked > 2:
                QMessageBox.warning(
                    self, f"Too Many Points ({n_picked})",
                    f"You picked {n_picked} points, but exactly 2 are required.\n\n"
                    "Tip: use Shift + Right Click to undo a pick.\n\n"
                    "The viewer will reopen — please try again."
                ); continue

            pruning_idx = int(picked[0])
            hint_idx    = int(picked[1])
            pruning_coord = all_points[pruning_idx].tolist()
            hint_coord    = all_points[hint_idx].tolist()
            cluster_id    = int(self._active_labels[hint_idx])

            if cluster_id == -1:
                QMessageBox.warning(
                    self, "Hint Point is Noise",
                    "Your branch hint point (2nd pick) is in the noise region (dark grey).\n\n"
                    "Please pick a point on a coloured branch.\n\n"
                    "The viewer will reopen — please try again."
                ); continue

            pruning_cluster_id = int(self._active_labels[pruning_idx])
            if pruning_cluster_id != cluster_id:
                QMessageBox.warning(
                    self, "Cluster Mismatch",
                    "The pruning point (1st pick) and the branch hint (2nd pick) "
                    "do not belong to the same branch/cluster.\n\n"
                    "Please pick both points on the exact same coloured branch.\n\n"
                    "The viewer will reopen — please try again."
                ); continue

            direction    = np.array(hint_coord) - np.array(pruning_coord)
            gripper_mesh = create_gripper_mesh(np.array(pruning_coord), direction)

            self._lbl_status.setText(
                f"[Round {round_num_display}]  Review Gripper. "
                "W/S Pitch | A/D Yaw | Q/E Roll | Arrows Strafe | R/F Thrust. "
                "C = Confirm, X = Discard."
            )
            QApplication.processEvents()

            confirmed, transform = review_gripper(
                display_pcd, gripper_mesh, np.array(pruning_coord), direction
            )

            if not confirmed:
                self._lbl_status.setText(
                    f"[Round {round_num_display}]  Gripper discarded. Please pick points again."
                )
                QApplication.processEvents()
                continue

            # Gather branch cluster points
            cluster_mask    = self._active_labels == cluster_id
            cluster_indices = np.where(cluster_mask)[0]

            round_num += 1
            ann_entry = {
                "annotation_id":     round_num,
                "pruning_point":     {"point_index": pruning_idx, "coordinates_xyz": pruning_coord},
                "gripper_transform": transform.tolist(),
                "branch_cluster_id": cluster_id,
                "branch_point_count": int(len(cluster_indices)),
            }
            self._annotations.append(ann_entry)
            self._annotated_cluster_ids.add(cluster_id)

            out_path = self._save_folder_annotations()

            msg = (
                f"✔  [{round_num}]  Pruning @ "
                f"({pruning_coord[0]:.3f}, {pruning_coord[1]:.3f}, {pruning_coord[2]:.3f})  |  "
                f"Cluster {cluster_id}  ({len(cluster_indices):,} pts)  →  saved."
            )
            self._lbl_result.setText(msg)
            QApplication.processEvents()
            print(
                f"[Annotation {round_num}] "
                f"Pruning idx={pruning_idx}  Cluster={cluster_id}  "
                f"({len(cluster_indices):,} pts)  → {out_path}"
            )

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
        ply_name = items[0].data(Qt.UserRole)
        file_data = self._folder_annotations.get(ply_name, {})
        anns      = list(file_data.get("annotations", []))

        ply_path = os.path.join(self._folder_path, ply_name)
        result = load_clusters(ply_path)
        lbl_to_col = {}
        if result is not None:
            _, _, lbl_to_col = result

        dlg = ManageAnnotationsDialog(ply_name, anns, lbl_to_col, parent=self)
        if dlg.exec_() == QDialog.Accepted:
            remaining = dlg.get_remaining_annotations()
            # Re-number
            for i, a in enumerate(remaining, start=1):
                a["annotation_id"] = i

            if remaining:
                self._folder_annotations[ply_name] = dict(file_data, annotations=remaining)
            else:
                # No annotations left → remove the key entirely so status shows ○ Ready
                self._folder_annotations.pop(ply_name, None)

            # Save immediately
            ann_path = os.path.join(self._folder_path, ANNOTATIONS_FILE)
            with open(ann_path, "w") as fh:
                json.dump(
                    {
                        "folder": self._folder_path,
                        "dbscan_eps":         DBSCAN_EPS,
                        "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
                        "files": self._folder_annotations,
                    },
                    fh, indent=2,
                )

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
    app.setApplicationName("PointCloudBranchPruneAnnotator")

    win = BranchAnnotationWindow()

    # If a folder was passed as CLI argument, load it immediately
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        win._load_folder(sys.argv[1])

    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
