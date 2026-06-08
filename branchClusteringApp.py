"""
Branch Detection and Clustering Application
============================================
Reads a PLY point cloud file, uses DBSCAN clustering to detect and
color-code individual branches, and allows interactive point picking
for annotation via an iterative loop.

Annotation workflow
-------------------
Each round in the 3-D viewer:
  1. Shift + Left Click on the PRUNING POINT  (1st pick)
  2. Shift + Left Click on ANY POINT ON THE TARGET BRANCH  (2nd pick)
  3. Press Q – a 3D gripper is generated.
  4. A review window opens showing the gripper at the pruning point.
     Press 'C' to Confirm or 'X' to Discard and retry.

To finish, press Q without picking any points (0 picks = done).

Controls (in the 3-D viewer window):
  Shift + Left Click   – pick a point (max 2 per round)
  Shift + Right Click  – undo the last pick
  Q / Escape           – confirm picks and close this round
  Mouse drag           – rotate the view
  Scroll wheel         – zoom in / out
  Ctrl + drag          – pan

Based on the dataset annotation workflow from:
  "3BOT: A Dataset for Robotic Pruning of Trees" (Sensors, 2025)
"""

import sys
import os
import json
import copy
from typing import Optional, Dict, Set

# Force X11 (xcb) backend so Open3D's OpenGL context works correctly
# on GNOME Wayland sessions.  Must be set before Qt or Open3D are imported.
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["XDG_SESSION_TYPE"] = "x11"
os.environ["GDK_BACKEND"] = "x11"
if "WAYLAND_DISPLAY" in os.environ:
    del os.environ["WAYLAND_DISPLAY"]

import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN

from PyQt5.QtGui import QFont, QCloseEvent
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QDoubleSpinBox, QSpinBox, QGroupBox, QFormLayout,
    QMessageBox, QProgressBar
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def generate_distinct_colors(n: int) -> np.ndarray:
    """Return (n, 3) array of visually distinct RGB colors in [0, 1]."""
    colors = []
    for i in range(n):
        hue = i / max(n, 1)
        # Convert HSV → RGB (S=0.75, V=0.95 for vivid but not garish colours)
        h = hue * 6.0
        sector = int(h)
        f = h - sector
        p = 0.95 * (1.0 - 0.75)
        q = 0.95 * (1.0 - 0.75 * f)
        t = 0.95 * (1.0 - 0.75 * (1.0 - f))
        v = 0.95
        lut = [
            (v, t, p),
            (q, v, p),
            (p, v, t),
            (p, q, v),
            (t, p, v),
            (v, p, q),
        ]
        colors.append(lut[sector % 6])
    return np.array(colors, dtype=np.float64)


def cluster_point_cloud(pcd: o3d.geometry.PointCloud,
                        eps: float = 0.02,
                        min_samples: int = 10):
    """
    Run DBSCAN on *pcd* and return a NEW PointCloud where each cluster
    is assigned a distinct colour.  Noise points (label = -1) are coloured
    dark grey.

    Returns
    -------
    coloured_pcd : Copy of *pcd* with cluster colours applied.
    labels       : Integer cluster label per point (-1 = noise).
    n_clusters   : Number of detected clusters (excluding noise).
    label_to_color : Mapping from label int to RGB ndarray.
    """
    points = np.asarray(pcd.points)
    print(f"[Clustering] Running DBSCAN on {len(points):,} points "
          f"(eps={eps}, min_samples={min_samples}) …")

    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(points)
    labels = db.labels_

    unique_labels = set(labels)
    n_clusters = len(unique_labels - {-1})
    print(f"[Clustering] Found {n_clusters} clusters "
          f"({np.sum(labels == -1):,} noise points)")

    palette = generate_distinct_colors(n_clusters)

    point_colors = np.zeros((len(points), 3), dtype=np.float64)
    cluster_idx = 0
    label_to_color: Dict[int, np.ndarray] = {}
    for lbl in sorted(unique_labels):
        if lbl == -1:
            label_to_color[lbl] = np.array([0.25, 0.25, 0.25])  # grey noise
        else:
            label_to_color[lbl] = palette[cluster_idx]
            cluster_idx += 1

    for lbl, color in label_to_color.items():
        mask = labels == lbl
        point_colors[mask] = color

    coloured_pcd = copy.deepcopy(pcd)
    coloured_pcd.colors = o3d.utility.Vector3dVector(point_colors)
    return coloured_pcd, labels, n_clusters, label_to_color


def create_gripper_mesh(position: np.ndarray, direction: np.ndarray) -> o3d.geometry.TriangleMesh:
    """
    Create a 3D gripper composed of 3 cuboids (1 base, 2 fingers).
    Orient it so it points along `direction`, with the tool center point at `position`.
    """
    # Normalize direction
    dir_norm = np.linalg.norm(direction)
    if dir_norm < 1e-6:
        # Default direction if points are too close
        z_axis = np.array([0.0, 0.0, 1.0])
    else:
        z_axis = direction / dir_norm

    # Create a local coordinate frame
    # We need arbitrary X and Y orthogonal to Z
    if abs(z_axis[0]) < 0.9:
        x_axis = np.array([1.0, 0.0, 0.0])
    else:
        x_axis = np.array([0.0, 1.0, 0.0])
    
    x_axis = x_axis - np.dot(x_axis, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    rotation_matrix = np.column_stack((x_axis, y_axis, z_axis))

    # Dimensions (placeholder)
    # Gripper base: width(x) = 0.08, height(y)=0.02, depth(z)=0.02
    # Fingers: width(x) = 0.01, height(y)=0.02, depth(z)=0.06
    # Gap between fingers: 0.06
    
    base = o3d.geometry.TriangleMesh.create_box(width=0.08, height=0.02, depth=0.02)
    base.translate([-0.04, -0.01, -0.02])
    base.paint_uniform_color([0.8, 0.2, 0.2]) # Red base

    finger1 = o3d.geometry.TriangleMesh.create_box(width=0.01, height=0.02, depth=0.06)
    finger1.translate([-0.04, -0.01, 0.0])
    finger1.paint_uniform_color([0.2, 0.2, 0.8]) # Blue fingers

    finger2 = o3d.geometry.TriangleMesh.create_box(width=0.01, height=0.02, depth=0.06)
    finger2.translate([0.03, -0.01, 0.0])
    finger2.paint_uniform_color([0.2, 0.2, 0.8])

    gripper = base + finger1 + finger2
    
    # The TCP is currently around [0,0,0] (the space between the fingers).
    # Rotate and translate
    gripper.rotate(rotation_matrix, center=(0,0,0))
    gripper.translate(position)

    return gripper


def review_gripper(pcd: o3d.geometry.PointCloud, gripper_mesh: o3d.geometry.TriangleMesh, position: np.ndarray) -> bool:
    """
    Open a standard visualizer showing the point cloud and gripper.
    User can rotate the gripper using I/K, J/L, U/O.
    Press C to confirm, or X to discard.
    Returns True if confirmed, False if discarded.
    """
    confirmed = [True] # Default to true if they just close the window
    
    def on_discard(vis):
        confirmed[0] = False
        vis.close()
        return False
        
    def on_confirm(vis):
        confirmed[0] = True
        vis.close()
        return False

    def get_rot_cb(axis, sign):
        def cb(vis):
            angle = np.radians(5 * sign)
            rot_xyz = [0.0, 0.0, 0.0]
            rot_xyz[axis] = angle
            R = gripper_mesh.get_rotation_matrix_from_xyz(rot_xyz)
            gripper_mesh.rotate(R, center=position)
            vis.update_geometry(gripper_mesh)
            return False
        return cb

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="Review Gripper - 'C' Confirm, 'X' Discard | Rotate: W/S (Pitch), A/D (Yaw), Q/E (Roll)", width=1280, height=720)
    vis.add_geometry(pcd)
    vis.add_geometry(gripper_mesh)
    
    opt = vis.get_render_option()
    if opt is not None:
        opt.point_size = 2.0
        opt.background_color = np.array([0.05, 0.05, 0.05])

    vis.register_key_callback(ord('C'), on_confirm)
    vis.register_key_callback(ord('X'), on_discard)
    
    # Rotation keys
    vis.register_key_callback(ord('W'), get_rot_cb(0, 1))   # Pitch up (X-axis)
    vis.register_key_callback(ord('S'), get_rot_cb(0, -1))  # Pitch down
    vis.register_key_callback(ord('A'), get_rot_cb(1, 1))   # Yaw left (Y-axis)
    vis.register_key_callback(ord('D'), get_rot_cb(1, -1))  # Yaw right
    vis.register_key_callback(ord('Q'), get_rot_cb(2, 1))   # Roll CCW (Z-axis)
    vis.register_key_callback(ord('E'), get_rot_cb(2, -1))  # Roll CW
    
    vis.run()
    vis.destroy_window()
    return confirmed[0]


# ---------------------------------------------------------------------------
# Interactive viewer
# ---------------------------------------------------------------------------

_vis_global: Optional[o3d.visualization.VisualizerWithEditing] = None


def pick_points(pcd: o3d.geometry.PointCloud,
                window_name: str = "Shift+Click: 1st=pruning pt, 2nd=branch pt  |  Q=generate gripper") -> list:
    """
    Open an interactive Open3D window and return a list of picked point indices.

    The user should:
      1. Shift + Left Click  – pick a point (up to 2)
      2. Shift + Right Click – undo the last pick
      3. Press Q             – confirm and close
    """
    global _vis_global
    _vis_global = o3d.visualization.VisualizerWithEditing()
    _vis_global.create_window(window_name=window_name, width=1280, height=720)
    _vis_global.add_geometry(pcd)

    opt = _vis_global.get_render_option()
    if opt is not None:
        opt.point_size = 2.0
        opt.background_color = np.array([0.05, 0.05, 0.05])

    _vis_global.run()
    _vis_global.destroy_window()
    return list(_vis_global.get_picked_points())


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class BranchClusteringWindow(QMainWindow):
    """
    Main application window.

    Annotation loop (started by "Start Annotation"):
      Each round: open viewer → user picks exactly 2 points →
        1st pick = pruning point (saved as a coordinate)
        2nd pick = any point on the branch (used to identify the cluster)
      → gripper is generated and reviewed →
      → all cluster points + pruning point saved to JSON immediately →
      viewer reopens with that cluster greyed out.

      Pressing Q with 0 picks ends the session.
    """

    # Colour used to mark already-annotated clusters in the viewer
    _ANNOTATED_GREY = np.array([0.38, 0.38, 0.38], dtype=np.float64)

    def __init__(self, ply_path: str = ""):
        super().__init__()
        self.setWindowTitle("Branch Clustering & Annotation Tool")
        self.setGeometry(100, 100, 720, 520)

        self._ply_path: str = ply_path
        self._raw_pcd: Optional[o3d.geometry.PointCloud] = None
        self._coloured_pcd: Optional[o3d.geometry.PointCloud] = None
        self._labels: Optional[np.ndarray] = None
        self._label_to_color: Dict[int, np.ndarray] = {}
        self._n_clusters: int = 0

        # Persistent annotation state across the loop
        self._annotations: list = []
        self._annotated_cluster_ids: Set[int] = set()

        self._build_ui()

        if ply_path and os.path.isfile(ply_path):
            self._load_ply(ply_path)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(14)
        root_layout.setContentsMargins(20, 20, 20, 20)

        # Title
        title = QLabel("Branch Detection & Annotation")
        font_title = QFont("Segoe UI", 18, QFont.Bold)
        title.setFont(font_title)
        title.setStyleSheet("color: #2ecc71;")
        root_layout.addWidget(title)

        subtitle = QLabel(
            "Load a PLY point cloud → cluster branches with DBSCAN → "
            "pick a pruning point + branch hint per round in the 3-D viewer."
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #aaa; font-size: 11pt;")
        root_layout.addWidget(subtitle)

        # ---- File section ----
        file_group = QGroupBox("Point Cloud File")
        file_layout = QHBoxLayout(file_group)

        self._lbl_file = QLabel("No file loaded.")
        self._lbl_file.setStyleSheet("color: #ccc;")
        file_layout.addWidget(self._lbl_file, stretch=1)

        btn_open = QPushButton("Browse…")
        btn_open.setFixedWidth(100)
        btn_open.clicked.connect(self._browse_ply)
        file_layout.addWidget(btn_open)

        root_layout.addWidget(file_group)

        # ---- Clustering parameters ----
        param_group = QGroupBox("DBSCAN Clustering Parameters")
        param_layout = QFormLayout(param_group)

        self._spin_eps = QDoubleSpinBox()
        self._spin_eps.setRange(0.001, 5.0)
        self._spin_eps.setSingleStep(0.005)
        self._spin_eps.setDecimals(4)
        self._spin_eps.setValue(0.02)
        self._spin_eps.setToolTip(
            "Neighbourhood search radius (eps) in metres.  "
            "Increase if branches appear fragmented."
        )
        param_layout.addRow("Epsilon (radius):", self._spin_eps)

        self._spin_min = QSpinBox()
        self._spin_min.setRange(1, 5000)
        self._spin_min.setValue(10)
        self._spin_min.setToolTip(
            "Minimum number of points required to form a cluster core.  "
            "Increase to ignore small noisy regions."
        )
        param_layout.addRow("Min. samples:", self._spin_min)

        root_layout.addWidget(param_group)

        # ---- Status / progress ----
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)   # indeterminate
        self._progress.setVisible(False)
        root_layout.addWidget(self._progress)

        self._lbl_status = QLabel("Ready.")
        self._lbl_status.setWordWrap(True)
        self._lbl_status.setStyleSheet("color: #aaa; font-style: italic;")
        root_layout.addWidget(self._lbl_status)

        # ---- Action buttons ----
        btn_row = QHBoxLayout()

        self._btn_cluster = QPushButton("Cluster Branches")
        self._btn_cluster.setEnabled(False)
        self._btn_cluster.setFixedHeight(40)
        self._btn_cluster.setStyleSheet(
            "font-size: 13pt; background: #27ae60; color: white; "
            "border-radius: 6px;"
        )
        self._btn_cluster.clicked.connect(self._run_clustering)
        btn_row.addWidget(self._btn_cluster)

        self._btn_annotate = QPushButton("▶  Start Annotation")
        self._btn_annotate.setEnabled(False)
        self._btn_annotate.setFixedHeight(40)
        self._btn_annotate.setStyleSheet(
            "font-size: 13pt; background: #2980b9; color: white; "
            "border-radius: 6px;"
        )
        self._btn_annotate.clicked.connect(self._run_annotation_loop)
        btn_row.addWidget(self._btn_annotate)

        root_layout.addLayout(btn_row)

        # ---- Result label ----
        self._lbl_result = QLabel("")
        self._lbl_result.setWordWrap(True)
        self._lbl_result.setStyleSheet("color: #f1c40f; font-size: 11pt;")
        root_layout.addWidget(self._lbl_result)

        root_layout.addStretch()

        # Global dark stylesheet
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #1a1a2e;
                color: #e0e0e0;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-size: 11pt;
            }
            QGroupBox {
                border: 1px solid #444;
                border-radius: 6px;
                margin-top: 10px;
                padding: 8px;
                font-size: 11pt;
                color: #ccc;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: #2ecc71;
            }
            QPushButton {
                border-radius: 5px;
                padding: 6px 14px;
            }
            QPushButton:hover { opacity: 0.85; }
            QPushButton:disabled {
                background: #444;
                color: #777;
            }
            QDoubleSpinBox, QSpinBox {
                background: #16213e;
                border: 1px solid #555;
                border-radius: 4px;
                padding: 3px 6px;
                color: #e0e0e0;
            }
            QProgressBar {
                border: 1px solid #555;
                border-radius: 4px;
                background: #16213e;
                height: 14px;
            }
            QProgressBar::chunk { background: #2ecc71; }
        """)

    # ------------------------------------------------------------------
    # Slots – file / clustering
    # ------------------------------------------------------------------

    def _browse_ply(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open PLY File", self._ply_path or os.getcwd(),
            "PLY Files (*.ply);;All Files (*)"
        )
        if path:
            self._load_ply(path)

    def _load_ply(self, path: str):
        self._lbl_status.setText(f"Loading {os.path.basename(path)} …")
        QApplication.processEvents()

        try:
            pcd = o3d.io.read_point_cloud(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))
            return

        if len(pcd.points) == 0:
            QMessageBox.warning(self, "Empty File",
                                "The selected PLY file contains no points.")
            return

        self._ply_path = path
        self._raw_pcd = pcd
        self._coloured_pcd = None
        self._labels = None
        self._label_to_color = {}
        self._n_clusters = 0
        self._annotations = []
        self._annotated_cluster_ids = set()

        n_pts = len(pcd.points)
        self._lbl_file.setText(f"{os.path.basename(path)}  —  {n_pts:,} points")
        self._lbl_status.setText(
            f"File loaded ({n_pts:,} points). "
            "Adjust parameters and click 'Cluster Branches'."
        )
        self._btn_cluster.setEnabled(True)
        self._btn_annotate.setEnabled(False)
        self._lbl_result.setText("")

    def _run_clustering(self):
        if self._raw_pcd is None:
            return

        eps = self._spin_eps.value()
        min_s = self._spin_min.value()

        self._btn_cluster.setEnabled(False)
        self._btn_annotate.setEnabled(False)
        self._progress.setVisible(True)
        self._lbl_status.setText("Clustering … (this may take a moment)")
        QApplication.processEvents()

        try:
            coloured, labels, n_cl, lbl_color = cluster_point_cloud(
                self._raw_pcd, eps=eps, min_samples=min_s
            )
        except Exception as exc:
            QMessageBox.critical(self, "Clustering Error", str(exc))
            self._btn_cluster.setEnabled(True)
            self._progress.setVisible(False)
            return

        self._coloured_pcd = coloured
        self._labels = labels
        self._n_clusters = n_cl
        self._label_to_color = lbl_color

        # Reset annotation state whenever we re-cluster
        self._annotations = []
        self._annotated_cluster_ids = set()

        noise_pts = int(np.sum(labels == -1))
        self._lbl_status.setText(
            f"Clustering complete: {n_cl} branches detected, "
            f"{noise_pts:,} noise points."
        )
        self._lbl_result.setText(
            f"✔  {n_cl} branch cluster(s) found.  "
            "Click 'Start Annotation' to begin picking."
        )
        self._btn_cluster.setEnabled(True)
        self._btn_annotate.setEnabled(True)
        self._progress.setVisible(False)

    # ------------------------------------------------------------------
    # Annotation loop
    # ------------------------------------------------------------------

    def _build_display_pcd(self) -> o3d.geometry.PointCloud:
        """
        Return a copy of the coloured point cloud where every already-annotated
        cluster is rendered in a flat grey so the user can tell it apart.
        """
        display = copy.deepcopy(self._coloured_pcd)
        if self._annotated_cluster_ids:
            colors = np.asarray(display.colors).copy()
            for cid in self._annotated_cluster_ids:
                mask = self._labels == cid
                colors[mask] = self._ANNOTATED_GREY
            display.colors = o3d.utility.Vector3dVector(colors)
        return display

    def _save_annotations(self):
        """Write the current annotation list to the JSON file next to the PLY."""
        out_path = os.path.splitext(self._ply_path)[0] + "_annotations.json"
        with open(out_path, "w") as fh:
            json.dump(
                {
                    "ply_file": os.path.basename(self._ply_path),
                    "n_clusters": self._n_clusters,
                    "dbscan_eps": self._spin_eps.value(),
                    "dbscan_min_samples": self._spin_min.value(),
                    "annotations": self._annotations,
                },
                fh,
                indent=2,
            )
        return out_path

    def _run_annotation_loop(self):
        """
        Iterative annotation loop.

        Each round:
          • Opens the 3-D viewer (already-annotated clusters shown in grey).
          • User picks exactly 2 points with Shift + Left Click, then presses Q.
              – 0 picks  → end the session gracefully.
              – 1 pick   → show an error dialog, reopen the viewer (same round).
              – >2 picks → show an error dialog, reopen the viewer (same round).
              – 2 picks  → 1st = pruning point, 2nd = branch hint.
                           If the hint lands on noise → error, retry.
          • Generate 3D Gripper model at pruning point.
          • Open review visualizer. If confirmed ('C'), record and save. If discarded ('X'), retry.
        """
        if self._coloured_pcd is None:
            return

        self._btn_annotate.setEnabled(False)
        self._btn_cluster.setEnabled(False)
        all_points = np.asarray(self._coloured_pcd.points)
        round_num = len(self._annotations)  # resume count if re-entering

        while True:
            round_num_display = round_num + 1
            n_done = len(self._annotations)
            n_grey = len(self._annotated_cluster_ids)

            win_title = (
                f"Round {round_num_display}  |  "
                f"{n_done} annotation(s) saved  |  "
                f"{n_grey} cluster(s) greyed out  |  "
                "Shift+Click: 1st=pruning pt, 2nd=branch pt  |  Q=generate gripper"
            )
            self._lbl_status.setText(
                f"[Round {round_num_display}]  Shift+Click the PRUNING POINT first, "
                "then any point on the TARGET BRANCH.  "
                "Press Q to review gripper.  Pick 0 points + Q to finish."
            )
            QApplication.processEvents()

            display_pcd = self._build_display_pcd()
            picked = pick_points(display_pcd, window_name=win_title)
            n_picked = len(picked)

            # ---- 0 picks: user wants to end the session ----
            if n_picked == 0:
                self._lbl_status.setText(
                    f"Annotation session ended.  "
                    f"{len(self._annotations)} pair(s) saved in total."
                )
                print(f"\n[Annotation] Session ended. "
                      f"{len(self._annotations)} pair(s) saved.")
                break

            # ---- 1 pick: invalid, retry ----
            if n_picked == 1:
                QMessageBox.warning(
                    self,
                    "Only 1 Point Picked",
                    "You picked only 1 point, but exactly 2 are required:\n\n"
                    "  1st  →  pruning point\n"
                    "  2nd  →  any point on the target branch\n\n"
                    "Tip: to end the session, press Q without picking anything.\n\n"
                    "The viewer will reopen — please try again."
                )
                continue   # reopen same round

            # ---- >2 picks: invalid, retry ----
            if n_picked > 2:
                QMessageBox.warning(
                    self,
                    f"Too Many Points ({n_picked})",
                    f"You picked {n_picked} points, but exactly 2 are required:\n\n"
                    "  1st  →  pruning point\n"
                    "  2nd  →  any point on the target branch\n\n"
                    "Tip: use Shift + Right Click to undo a pick.\n\n"
                    "The viewer will reopen — please try again."
                )
                continue   # reopen same round

            # ---- Exactly 2 picks ----
            pruning_idx = int(picked[0])
            hint_idx    = int(picked[1])

            pruning_coord = all_points[pruning_idx].tolist()
            hint_coord    = all_points[hint_idx].tolist()
            cluster_id    = int(self._labels[hint_idx])

            # Branch hint must belong to a real cluster (not noise)
            if cluster_id == -1:
                QMessageBox.warning(
                    self,
                    "Hint Point is Noise",
                    "Your branch hint point (2nd pick) falls in the noise region "
                    "(shown in dark grey) — it does not belong to any cluster.\n\n"
                    "Please pick a point that lies on a coloured branch.\n\n"
                    "The viewer will reopen — please try again."
                )
                continue

            # ---- Generate and Review Gripper ----
            direction = np.array(hint_coord) - np.array(pruning_coord)
            gripper_mesh = create_gripper_mesh(np.array(pruning_coord), direction)
            
            # Review stage
            self._lbl_status.setText(
                f"[Round {round_num_display}]  Review Gripper. "
                "Use W/S (Pitch), A/D (Yaw), Q/E (Roll) to rotate. "
                "Press 'C' to Confirm, or 'X' to Discard and retry."
            )
            QApplication.processEvents()

            confirmed = review_gripper(display_pcd, gripper_mesh, np.array(pruning_coord))
            
            if not confirmed:
                # User discarded the gripper placement
                self._lbl_status.setText(
                    f"[Round {round_num_display}]  Gripper discarded. Please pick points again."
                )
                QApplication.processEvents()
                continue # Reopen the pick window for the same round

            # Gather all points in the hinted cluster
            cluster_mask    = self._labels == cluster_id
            cluster_indices = np.where(cluster_mask)[0]
            branch_points   = [
                {
                    "point_index": int(idx),
                    "coordinates_xyz": all_points[idx].tolist(),
                }
                for idx in cluster_indices
            ]

            round_num += 1
            annotation_entry = {
                "annotation_id": round_num,
                "pruning_point": {
                    "point_index": pruning_idx,
                    "coordinates_xyz": pruning_coord,
                },
                "branch_cluster_id": cluster_id,
                "branch_point_count": int(len(cluster_indices)),
                "branch_points": branch_points,
            }

            self._annotations.append(annotation_entry)
            self._annotated_cluster_ids.add(cluster_id)

            out_path = self._save_annotations()

            msg = (
                f"✔  [{round_num}]  Pruning pt @ "
                f"({pruning_coord[0]:.3f}, {pruning_coord[1]:.3f}, {pruning_coord[2]:.3f})  |  "
                f"Cluster {cluster_id}  ({len(cluster_indices):,} pts)  →  saved."
            )
            self._lbl_result.setText(msg)
            QApplication.processEvents()

            print(
                f"[Annotation {round_num}] "
                f"Pruning idx={pruning_idx}  "
                f"Cluster={cluster_id}  ({len(cluster_indices):,} pts)  "
                f"→ {out_path}"
            )

        # Re-enable buttons when done
        self._btn_annotate.setEnabled(True)
        self._btn_cluster.setEnabled(True)

    # ------------------------------------------------------------------
    # Window events
    # ------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:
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
    app.setApplicationName("Branch Clustering & Annotation Tool")

    ply_path = sys.argv[1] if len(sys.argv) > 1 else ""

    if not ply_path:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [f for f in os.listdir(script_dir) if f.endswith(".ply")]
        if candidates:
            ply_path = os.path.join(script_dir, candidates[0])
            print(f"[Auto-detect] Found PLY file: {ply_path}")

    win = BranchClusteringWindow(ply_path=ply_path)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
