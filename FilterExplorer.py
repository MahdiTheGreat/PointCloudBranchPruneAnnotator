"""
artifact_filter_explorer.py
===========================
A PyQt5 tool to browse artifact-labeled point clouds from scene_labels.json,
apply modular flying-pixel / outlier filters, and compare results side-by-side
in Open3D.

How to add a new filter
-----------------------
1. Create a subclass of ``FilterBase`` anywhere below the "FILTER REGISTRY" comment.
2. Give it a ``NAME`` class attribute (shown in the dropdown).
3. Implement ``params()`` -> list[ParamDef]  (the sliders/spinboxes to expose in UI).
4. Implement ``apply(pcd, param_values)`` -> open3d.geometry.PointCloud.
5. The filter will appear automatically in the dropdown at startup.
"""

import sys
import os
import json
import threading
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import open3d as o3d

# Force X11 on Linux/Wayland
if sys.platform.startswith("linux"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    os.environ["XDG_SESSION_TYPE"] = "x11"
    os.environ["GDK_BACKEND"] = "x11"
    if "WAYLAND_DISPLAY" in os.environ:
        del os.environ["WAYLAND_DISPLAY"]

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QGroupBox, QComboBox, QDoubleSpinBox, QSpinBox,
    QListWidget, QListWidgetItem, QAbstractItemView,
    QProgressBar, QSplitter, QFrame, QScrollArea,
    QMessageBox, QSizePolicy, QCheckBox
)


# ---------------------------------------------------------------------------
# Filter Framework
# ---------------------------------------------------------------------------

@dataclass
class ParamDef:
    """Describes one tuneable parameter exposed in the UI."""
    name: str           # Display label
    key: str            # Internal key used in param_values dict
    min_val: float
    max_val: float
    default: float
    step: float
    is_int: bool = False   # If True, renders as QSpinBox


class FilterBase(ABC):
    """Abstract base class for all point-cloud filters."""
    NAME: str = "Unnamed Filter"

    @abstractmethod
    def params(self) -> list[ParamDef]:
        """Return the list of tunable parameters for this filter."""

    @abstractmethod
    def apply(self, pcd: o3d.geometry.PointCloud, param_values: dict[str, Any]) -> o3d.geometry.PointCloud:
        """
        Apply the filter to *pcd* and return the cleaned point cloud.
        Must NOT modify pcd in-place; return a new object.
        """

    def description(self) -> str:
        """Optional plain-text description shown in the UI."""
        return ""


# ---------------------------------------------------------------------------
# FILTER REGISTRY  –  add your filter classes below this line
# ---------------------------------------------------------------------------

class ShadowPointsFilter(FilterBase):
    """
    Shadow Points Filter (Viewpoint/Normal based)
    ---------------------------------------------
    Removes "flying pixels" by analyzing the angle between the surface normal
    and the viewing ray (line of sight from camera to point).

    The core criterion (matching libpointmatcher exactly):
        |cos(theta)| >= sin(eps)
    where theta is the angle between the surface normal n_hat and the
    normalized viewing ray v_hat, and eps is the half-width of the
    perpendicular band that is considered artifact.

    Flying pixels lie on surfaces that stretch radially away from the camera,
    so their normals are nearly perpendicular to the viewing ray (theta ~ 90°,
    |cos(theta)| ~ 0).  Real surfaces face the camera, so their normals are
    nearly parallel/anti-parallel to the ray (theta ~ 0° or 180°,
    |cos(theta)| ~ 1).
    """
    NAME = "Shadow Points Filter (Angle-based)"

    def params(self) -> list[ParamDef]:
        return [
            ParamDef("KNN for Normals", "knn",
                     min_val=5, max_val=100, default=30, step=1, is_int=True),
            # eps: half-width (in degrees) of the perpendicular band that is
            # treated as artifact and removed.  A value of 10° removes all
            # points whose normal is within 10° of being exactly perpendicular
            # to the camera ray, i.e. the band 80° – 100° is cut.
            ParamDef("Removal Zone Half-Width ε (deg)", "threshold_deg",
                     min_val=0.1, max_val=45.0, default=10.0, step=0.1),
            ParamDef("Min Origin Distance (m) [0 = Auto]", "min_origin_dist",
                     min_val=0.0, max_val=2.0, default=0.0, step=0.05),
            ParamDef("Auto-Detect Peak Threshold (%)", "auto_peak_pct",
                     min_val=0.1, max_val=10.0, default=1.0, step=0.1),
            ParamDef("Auto-Detect Safety Buffer (m)", "auto_buffer_m",
                     min_val=0.0, max_val=1.0, default=0.15, step=0.05),
            ParamDef("Auto-Detect Bin Size (m)", "auto_bin_size",
                     min_val=0.01, max_val=0.5, default=0.05, step=0.01),
        ]

    def description(self) -> str:
        return (
            "Removes flying pixels by comparing each point\'s surface normal "
            "to the camera viewing ray from the origin (0,0,0). "
            "Points are kept when |cos(θ)| ≥ sin(ε), where θ is the "
            "normal-to-ray angle and ε is the Removal Zone Half-Width. "
            "A larger ε removes a wider band around the perpendicular (90°)."
        )

    def apply(self, pcd: o3d.geometry.PointCloud, p: dict) -> o3d.geometry.PointCloud:
        import numpy as np

        # --- 1. Estimate normals on a working copy ---
        # We need a copy so that estimated normals don\'t mutate the caller\'s
        # object.  We use select_by_index(all) which always produces an
        # independent PointCloud (deep copy of the geometry).
        all_idx = list(range(len(pcd.points)))
        work = pcd.select_by_index(all_idx)

        work.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamKNN(knn=int(p["knn"]))
        )

        # --- 2. Orient normals to face the camera at the origin ---
        # After estimate_normals the sign of each normal is arbitrary.
        # orient_normals_towards_camera_location flips each normal so that
        # dot(n, camera - point) > 0, i.e. normals consistently face the sensor.
        work.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))

        pts     = np.asarray(work.points)    # (N, 3)
        normals = np.asarray(work.normals)   # (N, 3), unit vectors

        # --- 3. Build normalised viewing rays v_hat = p / ||p|| ---
        # Each ray goes from the camera origin (0,0,0) toward the point.
        lengths = np.linalg.norm(pts, axis=1, keepdims=True)  # (N, 1)
        # Guard against the degenerate point exactly at the origin.
        lengths = np.where(lengths == 0.0, 1e-9, lengths)
        v_hat = pts / lengths                                  # (N, 3), unit

        # --- 4. Compute |cos(theta)| = |n_hat . v_hat| ---
        # Both vectors are unit-length, so the dot product IS the cosine.
        # The absolute value handles the ambiguity in normal orientation that
        # remains even after orient_normals_towards_camera_location (normals on
        # back-faces of thin objects may still be flipped).
        cos_theta = np.abs(np.einsum("ij,ij->i", normals, v_hat))  # (N,)

        # --- 5. Apply threshold: keep where |cos(theta)| >= sin(eps) ---
        # Equivalently: keep points whose normal is more than eps degrees away
        # from being perpendicular to the viewing ray.
        # sin(eps) maps the degree parameter into the cosine domain because:
        #   |cos(theta)| >= sin(eps)  <=>  |theta - 90°| >= eps
        eps_rad   = np.radians(p["threshold_deg"])
        threshold = np.sin(eps_rad)                             # scalar in [0, 1]

        # --- 6. Combine angle threshold with minimum origin distance ---
        # Any point too close to the sensor is internal reflection/noise.
        # If set to exactly 0.0, we automatically calculate the start of the branch.
        min_origin_dist = float(p.get("min_origin_dist", 0.0))
        
        if min_origin_dist == 0.0 and len(lengths) > 0:
            max_len = float(np.max(lengths))
            if max_len > 0:
                # Create a depth histogram
                bin_size = float(p.get("auto_bin_size", 0.05))
                num_bins = max(10, int(max_len / bin_size))
                hist, bin_edges = np.histogram(lengths, bins=num_bins)
                
                # The tree is the first huge cluster. Look for the first bin
                # containing the requested percentage of total points.
                peak_pct = p.get("auto_peak_pct", 1.0)
                threshold_count = len(lengths) * (peak_pct / 100.0)
                dense_bins = np.where(hist > threshold_count)[0]
                if len(dense_bins) > 0:
                    # Set the cutoff with the requested safety buffer
                    buffer_m = float(p.get("auto_buffer_m", 0.15))
                    min_origin_dist = max(0.0, float(bin_edges[dense_bins[0]]) - buffer_m)

        keep = np.where((cos_theta >= threshold) & (lengths.flatten() >= min_origin_dist))[0]
        return work.select_by_index(keep)




# ---------------------------------------------------------------------------
# Auto-discover all FilterBase subclasses
# ---------------------------------------------------------------------------

def _discover_filters() -> list[FilterBase]:
    """Return one instance of every FilterBase subclass defined above."""
    def _all_subclasses(cls):
        result = []
        for sub in cls.__subclasses__():
            result.append(sub)
            result.extend(_all_subclasses(sub))
        return result
    return [cls() for cls in _all_subclasses(FilterBase)]


FILTERS: list[FilterBase] = _discover_filters()


# ---------------------------------------------------------------------------
# Background worker thread for filter application
# ---------------------------------------------------------------------------

def apply_global_rotation(pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    import numpy as np

    def rotY(theta):
        return np.array([[np.cos(theta), 0, np.sin(theta), 0], [0, 1, 0, 0], [-np.sin(theta), 0, np.cos(theta), 0], [0, 0, 0, 1]])

    def rotZ(theta):
        return np.array([[np.cos(theta), -np.sin(theta), 0, 0], [np.sin(theta), np.cos(theta), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    # Apply 180 degrees (approx 3.14 radians) on both Y and Z axes
    T_y = rotY(3.14)
    T_z = rotZ(3.14)
    
    rotated = o3d.geometry.PointCloud(pcd)
    rotated.transform(T_y)
    rotated.transform(T_z)
    return rotated

class FilterWorker(QThread):
    finished = pyqtSignal(object, object, int, int)  # orig_pcd, filtered_pcd, orig_n, filt_n
    error = pyqtSignal(str)

    def __init__(self, pcd_path: str, filt: FilterBase, param_values: dict):
        super().__init__()
        self.pcd_path = pcd_path
        self.filt = filt
        self.param_values = param_values

    def run(self):
        try:
            pcd = o3d.io.read_point_cloud(self.pcd_path)
            if not pcd.has_points():
                self.error.emit("Point cloud is empty or could not be loaded.")
                return
            pcd = apply_global_rotation(pcd)
            orig_n = len(pcd.points)
            filtered = self.filt.apply(pcd, self.param_values)
            filt_n = len(filtered.points)
            self.finished.emit(pcd, filtered, orig_n, filt_n)
        except Exception as e:
            self.error.emit(str(e))


class BatchWorker(QThread):
    progress = pyqtSignal(int, int) # current, total
    status = pyqtSignal(str)
    finished = pyqtSignal(bool, str) # success, msg

    def __init__(self, src_dir: str, dst_dir: str, filt: FilterBase, param_values: dict, target_rel_paths: set, labels_dict: dict, target_label: str):
        super().__init__()
        self.src_dir = src_dir
        self.dst_dir = dst_dir
        self.filt = filt
        self.param_values = param_values
        self.target_rel_paths = target_rel_paths
        self.labels_dict = labels_dict
        self.target_label = target_label

    def run(self):
        try:
            # Gather files to process (only those in the labels file)
            all_files = []
            for rel in self.target_rel_paths:
                all_files.append(os.path.join(self.src_dir, rel.replace('/', os.sep)))
                    
            total = len(all_files)
            
            for i, src_path in enumerate(all_files):
                rel_path = os.path.relpath(src_path, self.src_dir)
                dst_path = os.path.join(self.dst_dir, rel_path)
                
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                
                if src_path.lower().endswith(".ply"):
                    file_labels = self.labels_dict.get(rel_path.replace(os.sep, '/'), [])
                    should_filter = (self.target_label == "All Files") or (self.target_label in file_labels)
                    
                    if should_filter:
                        self.status.emit(f"Filtering: {rel_path}")
                        try:
                            pcd = o3d.io.read_point_cloud(src_path)
                            if pcd.has_points():
                                pcd = apply_global_rotation(pcd)
                                filtered = self.filt.apply(pcd, self.param_values)
                                o3d.io.write_point_cloud(dst_path, filtered)
                            else:
                                shutil.copy2(src_path, dst_path)
                        except Exception as e:
                            print(f"Error filtering {rel_path}: {e}")
                            shutil.copy2(src_path, dst_path)
                    else:
                        self.status.emit(f"Rotating (non-target): {rel_path}")
                        try:
                            pcd = o3d.io.read_point_cloud(src_path)
                            if pcd.has_points():
                                pcd = apply_global_rotation(pcd)
                                o3d.io.write_point_cloud(dst_path, pcd)
                            else:
                                shutil.copy2(src_path, dst_path)
                        except Exception as e:
                            print(f"Error rotating {rel_path}: {e}")
                            shutil.copy2(src_path, dst_path)
                else:
                    self.status.emit(f"Copying: {rel_path}")
                    shutil.copy2(src_path, dst_path)
                    
                self.progress.emit(i + 1, total)
                
            self.finished.emit(True, f"Batch process completed. Saved {total} files to {self.dst_dir}")
        except Exception as e:
            self.finished.emit(False, str(e))


# ---------------------------------------------------------------------------
# Open3D viewer helpers
# ---------------------------------------------------------------------------

def _colorize(pcd: o3d.geometry.PointCloud, color: list) -> o3d.geometry.PointCloud:
    """Return a copy of pcd with a uniform color."""
    c = o3d.geometry.PointCloud(pcd)
    c.paint_uniform_color(color)
    return c


def show_comparison(orig_pcd: o3d.geometry.PointCloud,
                    filtered_pcd: o3d.geometry.PointCloud,
                    title_orig: str = "Original",
                    title_filtered: str = "Filtered"):
    """
    Open a single Open3D window displaying the original (red removed, green kept)
    and the clean filtered result shifted to the right.
    """
    orig_pts = set(map(tuple, np.asarray(orig_pcd.points).tolist()))
    filt_pts = set(map(tuple, np.asarray(filtered_pcd.points).tolist()))
    removed_indices = [
        i for i, pt in enumerate(np.asarray(orig_pcd.points))
        if tuple(pt.tolist()) not in filt_pts
    ]
    kept_indices = [
        i for i, pt in enumerate(np.asarray(orig_pcd.points))
        if tuple(pt.tolist()) in filt_pts
    ]

    # Build coloured overlay: kept=green, removed=red
    overlay = o3d.geometry.PointCloud()
    all_pts = np.asarray(orig_pcd.points)
    colors = np.zeros((len(all_pts), 3))
    colors[kept_indices] = [0.2, 0.9, 0.3]    # green
    colors[removed_indices] = [0.95, 0.2, 0.2] # red
    overlay.points = orig_pcd.points
    overlay.colors = o3d.utility.Vector3dVector(colors)

    filtered_colored = _colorize(filtered_pcd, [0.2, 0.7, 1.0])  # cyan

    # Shift the filtered point cloud to the right to display side-by-side
    bbox = orig_pcd.get_axis_aligned_bounding_box()
    extent = bbox.get_extent()
    shift_x = extent[0] * 1.5 if extent[0] > 0.0 else 1.0
    filtered_colored.translate([shift_x, 0, 0])

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"Comparison: Left = Overlay (green=kept, red=removed), Right = Result", width=1200, height=680)
    vis.add_geometry(overlay)
    vis.add_geometry(filtered_colored)
    
    vc = vis.get_view_control()
    if vc is not None:
        center = orig_pcd.get_center()
        center[0] += shift_x / 2
        vc.set_lookat(center)
        vc.set_front([0, 0, 1])
        vc.set_up([0, 1, 0])
        vc.set_zoom(0.8)

    opt = vis.get_render_option()
    opt.point_size = 2.0
    opt.background_color = [0.06, 0.06, 0.10]
    vis.run()
    vis.destroy_window()


def show_single(pcd: o3d.geometry.PointCloud, title: str = "Point Cloud"):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1100, height=720)
    vis.add_geometry(pcd)
    opt = vis.get_render_option()
    opt.point_size = 2.0
    opt.background_color = [0.06, 0.06, 0.10]
    vis.run()
    vis.destroy_window()


# ---------------------------------------------------------------------------
# Parameter widget builder
# ---------------------------------------------------------------------------

class ParamWidget(QWidget):
    """Renders a list of ParamDef objects as labelled spinboxes."""

    def __init__(self, param_defs: list[ParamDef], parent=None):
        super().__init__(parent)
        self._defs = param_defs
        self._widgets: dict[str, QDoubleSpinBox | QSpinBox] = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        if not param_defs:
            layout.addWidget(QLabel("No parameters."))
            return

        for p in param_defs:
            row = QHBoxLayout()
            lbl = QLabel(p.name + ":")
            lbl.setFixedWidth(200)
            lbl.setStyleSheet("color: #ccc;")
            row.addWidget(lbl)

            if p.is_int:
                sb = QSpinBox()
                sb.setRange(int(p.min_val), int(p.max_val))
                sb.setValue(int(p.default))
                sb.setSingleStep(int(p.step))
            else:
                sb = QDoubleSpinBox()
                sb.setRange(p.min_val, p.max_val)
                sb.setValue(p.default)
                sb.setSingleStep(p.step)
                sb.setDecimals(3)

            sb.setFixedWidth(100)
            sb.setStyleSheet(
                "QDoubleSpinBox, QSpinBox { background:#1e2a3a; color:#e0e0e0; "
                "border:1px solid #445; border-radius:3px; padding:2px 4px; }"
            )
            row.addWidget(sb)
            row.addStretch()
            layout.addLayout(row)
            self._widgets[p.key] = sb

        layout.addStretch()

    def get_values(self) -> dict[str, Any]:
        return {key: w.value() for key, w in self._widgets.items()}

    def reset_defaults(self):
        for p in self._defs:
            w = self._widgets.get(p.key)
            if w:
                if isinstance(w, QSpinBox):
                    w.setValue(int(p.default))
                else:
                    w.setValue(p.default)


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

DARK_STYLE = """
QMainWindow, QWidget { background-color: #12151e; color: #dde0e8; }
QGroupBox {
    color: #a0b0cc;
    font-weight: bold;
    border: 1px solid #2a3550;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 6px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #1e2d45;
    color: #c8d8f0;
    border: 1px solid #2e4060;
    border-radius: 5px;
    padding: 6px 12px;
    font-size: 10pt;
}
QPushButton:hover   { background-color: #253855; border-color: #4a7abf; }
QPushButton:pressed { background-color: #162235; }
QPushButton:disabled { color: #555; border-color: #2a3550; }
QListWidget {
    background: #0e1520;
    color: #c0ccdd;
    border: 1px solid #2a3550;
    border-radius: 4px;
    font-size: 10pt;
}
QListWidget::item:selected { background: #1a3a6a; color: #ffffff; }
QListWidget::item:hover    { background: #162035; }
QComboBox {
    background: #1e2d45;
    color: #c8d8f0;
    border: 1px solid #2e4060;
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 10pt;
}
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView {
    background: #1a2840;
    color: #c8d8f0;
    selection-background-color: #1a3a6a;
}
QProgressBar {
    border: 1px solid #2a3550;
    border-radius: 4px;
    text-align: center;
    color: white;
    background: #0e1520;
}
QProgressBar::chunk { background-color: #1a5abf; border-radius: 3px; }
QScrollArea { border: none; }
QLabel { color: #c0ccdd; }
QFrame[frameShape="4"],
QFrame[frameShape="5"] { color: #2a3550; }
"""


class FilterExplorer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Filter Explorer")
        self.setMinimumSize(1100, 720)
        self.resize(1280, 820)

        self._archive_root: str = ""
        self._artifact_files: list[str] = []   # absolute paths
        self._current_pcd_path: Optional[str] = None
        self._orig_pcd: Optional[o3d.geometry.PointCloud] = None
        self._filtered_pcd: Optional[o3d.geometry.PointCloud] = None
        self._worker: Optional[FilterWorker] = None
        self._batch_worker: Optional[BatchWorker] = None
        self._param_widget: Optional[ParamWidget] = None

        self._build_ui()
        self.setStyleSheet(DARK_STYLE)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(10)
        root.setContentsMargins(14, 14, 14, 14)

        # ── Title bar ─────────────────────────────────────────────────
        title_row = QHBoxLayout()
        lbl_title = QLabel("Filter Explorer")
        lbl_title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        lbl_title.setStyleSheet("color: #4a9eff; letter-spacing: 1px;")
        title_row.addWidget(lbl_title)
        title_row.addStretch()
        self._lbl_stats = QLabel("No archive loaded")
        self._lbl_stats.setStyleSheet("color: #667; font-size: 9pt;")
        title_row.addWidget(self._lbl_stats)
        root.addLayout(title_row)

        # ── Archive selection ──────────────────────────────────────────
        arc_grp = QGroupBox("Archive")
        arc_row = QHBoxLayout(arc_grp)
        self._lbl_archive = QLabel("No archive selected — click Browse to load scene_labels.json")
        self._lbl_archive.setStyleSheet("color: #778;")
        arc_row.addWidget(self._lbl_archive, stretch=1)
        btn_browse = QPushButton("Browse Archive…")
        btn_browse.setFixedWidth(140)
        btn_browse.clicked.connect(self._browse_archive)
        arc_row.addWidget(btn_browse)
        root.addWidget(arc_grp)

        # ── Main split ────────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter, stretch=1)

        # Left: file list
        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 0, 0)

        file_grp = QGroupBox("Target Files  (from scene_labels.json)")
        file_lay = QVBoxLayout(file_grp)

        row = QHBoxLayout()
        row.addWidget(QLabel("Target Label:"))
        self._label_combo = QComboBox()
        self._label_combo.currentIndexChanged.connect(self._populate_file_list)
        row.addWidget(self._label_combo)
        file_lay.addLayout(row)

        self._file_list = QListWidget()
        self._file_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self._file_list.currentItemChanged.connect(self._on_file_selected)
        file_lay.addWidget(self._file_list)
        left_lay.addWidget(file_grp)

        splitter.addWidget(left)

        # Right panel
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(10)

        # ── Filter selection ───────────────────────────────────────────
        filt_grp = QGroupBox("Filter Method")
        filt_lay = QVBoxLayout(filt_grp)

        combo_row = QHBoxLayout()
        lbl_combo = QLabel("Method:")
        lbl_combo.setFixedWidth(60)
        combo_row.addWidget(lbl_combo)
        self._combo = QComboBox()
        for f in FILTERS:
            self._combo.addItem(f.NAME)
        self._combo.currentIndexChanged.connect(self._on_filter_changed)
        combo_row.addWidget(self._combo, stretch=1)
        filt_lay.addLayout(combo_row)

        self._lbl_desc = QLabel("")
        self._lbl_desc.setWordWrap(True)
        self._lbl_desc.setStyleSheet(
            "color:#8aafdf; font-size:9pt; padding:4px 4px;"
        )
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._lbl_desc)
        scroll.setMaximumHeight(80)
        scroll.setStyleSheet("QScrollArea { border: 1px solid #2a3550; border-radius: 4px; background: #0e1520; }")
        filt_lay.addWidget(scroll)

        right_lay.addWidget(filt_grp)

        # ── Parameters ────────────────────────────────────────────────
        param_grp = QGroupBox("Parameters")
        self._param_outer = QVBoxLayout(param_grp)
        self._param_outer.setContentsMargins(8, 8, 8, 8)
        right_lay.addWidget(param_grp)

        btn_reset = QPushButton("Reset to Defaults")
        btn_reset.setFixedWidth(140)
        btn_reset.clicked.connect(self._reset_params)
        self._param_outer.addWidget(btn_reset, alignment=Qt.AlignRight)

        # ── File info ─────────────────────────────────────────────────
        info_grp = QGroupBox("Selected File")
        info_lay = QVBoxLayout(info_grp)
        self._lbl_file = QLabel("—")
        self._lbl_file.setWordWrap(True)
        self._lbl_file.setStyleSheet("color:#b0c4de;")
        info_lay.addWidget(self._lbl_file)
        self._lbl_point_counts = QLabel("")
        self._lbl_point_counts.setStyleSheet("color:#5a9; font-size:9pt;")
        info_lay.addWidget(self._lbl_point_counts)
        right_lay.addWidget(info_grp)

        # ── Action buttons ────────────────────────────────────────────
        btn_grp = QGroupBox("Actions")
        btn_lay = QVBoxLayout(btn_grp)

        self._btn_view_orig = QPushButton("👁  View Original Cloud")
        self._btn_view_orig.setMinimumHeight(36)
        self._btn_view_orig.clicked.connect(self._view_original)
        self._btn_view_orig.setEnabled(False)
        btn_lay.addWidget(self._btn_view_orig)

        self._btn_apply = QPushButton("▶  Apply Filter & Compare")
        self._btn_apply.setMinimumHeight(42)
        self._btn_apply.setStyleSheet(
            "QPushButton { background:#1a5abf; color:white; font-weight:bold; "
            "border:1px solid #2a7adf; border-radius:5px; }"
            "QPushButton:hover { background:#225fcc; }"
            "QPushButton:disabled { background:#1a2840; color:#445; border-color:#2a3550; }"
        )
        self._btn_apply.clicked.connect(self._apply_filter)
        self._btn_apply.setEnabled(False)
        btn_lay.addWidget(self._btn_apply)

        self._btn_view_result = QPushButton("✔  View Filtered Result Only")
        self._btn_view_result.setMinimumHeight(36)
        self._btn_view_result.clicked.connect(self._view_result)
        self._btn_view_result.setEnabled(False)
        btn_lay.addWidget(self._btn_view_result)

        self._btn_batch = QPushButton("⚙  Batch Process Archive...")
        self._btn_batch.setMinimumHeight(36)
        self._btn_batch.setStyleSheet(
            "QPushButton { background:#2e4060; color:white; font-weight:bold; border-radius:5px; }"
            "QPushButton:hover { background:#3a507a; }"
            "QPushButton:disabled { background:#1a2840; color:#445; border-color:#2a3550; }"
        )
        self._btn_batch.clicked.connect(self._batch_process)
        self._btn_batch.setEnabled(False)
        btn_lay.addWidget(self._btn_batch)

        right_lay.addWidget(btn_grp)

        # ── Progress / status ─────────────────────────────────────────
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)   # indeterminate
        self._progress.setVisible(False)
        self._progress.setFixedHeight(6)
        right_lay.addWidget(self._progress)

        self._lbl_status = QLabel("")
        self._lbl_status.setStyleSheet("color:#5a9; font-size:9pt;")
        right_lay.addWidget(self._lbl_status)

        right_lay.addStretch()
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        # Initialise filter UI
        self._on_filter_changed(0)

    # ------------------------------------------------------------------
    # Archive loading
    # ------------------------------------------------------------------

    def _browse_archive(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Archive Root Folder")
        if not folder:
            return
        json_path = os.path.join(folder, "scene_labels.json")
        if not os.path.exists(json_path):
            QMessageBox.warning(
                self, "No scene_labels.json",
                f"Could not find scene_labels.json in:\n{folder}"
            )
            return
        self._archive_root = folder
        self._lbl_archive.setText(folder)
        self._load_artifact_files(json_path)

    def _load_artifact_files(self, json_path: str):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to read JSON:\n{e}")
            return

        # Always use the folder the user selected to keep paths relative and portable,
        # ignoring any absolute root path that might have been saved in older JSON files.
        root = self._archive_root
        labels = data.get("labels", {})
        self._raw_labels_dict = labels
        self._all_labeled_files = set(labels.keys())

        unique_labels = set()
        for lbls in labels.values():
            for l in lbls:
                unique_labels.add(l)

        label_counts = {"All Files": len(labels)}
        for l in unique_labels:
            label_counts[l] = sum(1 for lbls in labels.values() if l in lbls)

        self._label_combo.blockSignals(True)
        self._label_combo.clear()
        
        self._label_combo.addItem(f"All Files ({label_counts['All Files']})", "All Files")
        for l in sorted(unique_labels):
            self._label_combo.addItem(f"{l} ({label_counts[l]})", l)

        idx = self._label_combo.findData("artifact")
        if idx >= 0:
            self._label_combo.setCurrentIndex(idx)
        else:
            self._label_combo.setCurrentIndex(0)
        self._label_combo.blockSignals(False)

        stats = data.get("stats", {})
        total = stats.get("total_labeled_files", len(labels))
        self._lbl_stats.setText(f"Total labeled files: {total}")
        self._btn_batch.setEnabled(True)
        self._populate_file_list()

        # --- Validation Check ---
        try:
            import ArchiveValidator
            missing, unlabeled, json_c, disk_c = ArchiveValidator.get_scene_label_differences(self._archive_root)
            if missing or unlabeled:
                msg = f"Validation Warning!\n\n"
                if missing:
                    msg += f"• {len(missing)} labeled files are missing from disk.\n"
                if unlabeled:
                    msg += f"• {len(unlabeled)} PLY files on disk have no labels.\n"
                msg += "\nCheck the terminal console for a detailed list."
                
                print("\n--- FilterExplorer Archive Validation Failed ---")
                if missing:
                    print(f"Missing from disk ({len(missing)}):")
                    for f in sorted(list(missing)): print(f"  - {f}")
                if unlabeled:
                    print(f"\nUnlabeled on disk ({len(unlabeled)}):")
                    for f in sorted(list(unlabeled)): print(f"  - {f}")
                    
                QMessageBox.warning(self, "Archive Validation", msg)
        except Exception as e:
            print(f"Validation check skipped or failed: {e}")
        # ------------------------

    def _populate_file_list(self):
        if not hasattr(self, "_raw_labels_dict"):
            return
        self._file_list.clear()
        
        # Read the internal data rather than the visible text, so we get "artifact" instead of "artifact (5303)"
        target_label = self._label_combo.currentData()

        count = 0
        missing = 0
        for rel_path, lbls in self._raw_labels_dict.items():
            if target_label == "All Files" or target_label in lbls:
                abs_path = os.path.join(self._archive_root, rel_path.replace("/", os.sep))
                if not os.path.exists(abs_path):
                    missing += 1
                    continue
                
                icon = "🔩" if "artifact" in lbls else "📄"
                if "grass" in lbls:
                    icon = "🌿" + icon
                item = QListWidgetItem(f"{icon}  {rel_path}")
                item.setData(Qt.UserRole, abs_path)
                item.setData(Qt.UserRole + 1, rel_path)
                self._file_list.addItem(item)
                count += 1
                
        total_in_json = len(self._raw_labels_dict)
        lbl_text = f"Total in JSON: {total_in_json}  |  Showing: {count}"
        if missing > 0:
            lbl_text += f"  |  Missing on disk: {missing}"
        self._lbl_stats.setText(lbl_text)

    # ------------------------------------------------------------------
    # File selection
    # ------------------------------------------------------------------

    def _on_file_selected(self, current: QListWidgetItem, _prev):
        if current is None:
            return
        abs_path = current.data(Qt.UserRole)
        rel_path = current.data(Qt.UserRole + 1)
        self._current_pcd_path = abs_path
        self._orig_pcd = None
        self._filtered_pcd = None
        self._lbl_file.setText(rel_path)
        self._lbl_point_counts.setText("")
        self._btn_view_orig.setEnabled(True)
        self._btn_apply.setEnabled(True)
        self._btn_view_result.setEnabled(False)
        self._lbl_status.setText("")

    # ------------------------------------------------------------------
    # Filter UI
    # ------------------------------------------------------------------

    def _on_filter_changed(self, idx: int):
        filt = FILTERS[idx]
        self._lbl_desc.setText(filt.description())

        # Remove old param widget
        if self._param_widget is not None:
            self._param_outer.removeWidget(self._param_widget)
            self._param_widget.deleteLater()

        self._param_widget = ParamWidget(filt.params())
        self._param_outer.insertWidget(0, self._param_widget)

        # Reset result since params changed
        self._filtered_pcd = None
        self._btn_view_result.setEnabled(False)
        self._lbl_point_counts.setText("")

    def _reset_params(self):
        if self._param_widget:
            self._param_widget.reset_defaults()

    def _current_filter(self) -> FilterBase:
        return FILTERS[self._combo.currentIndex()]

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _view_original(self):
        if not self._current_pcd_path:
            return
        self._set_busy(True, "Loading original cloud…")
        path = self._current_pcd_path

        def _run():
            pcd = o3d.io.read_point_cloud(path)
            show_single(pcd, f"Original | {os.path.basename(path)}")
            self._set_busy(False)

        t = threading.Thread(target=_run, daemon=True)
        t.start()

    def _apply_filter(self):
        if not self._current_pcd_path or self._worker is not None:
            return

        filt = self._current_filter()
        params = self._param_widget.get_values() if self._param_widget else {}

        self._set_busy(True, f"Applying '{filt.NAME}'…")

        self._worker = FilterWorker(self._current_pcd_path, filt, params)
        self._worker.finished.connect(self._on_filter_done)
        self._worker.error.connect(self._on_filter_error)
        self._worker.start()

    def _on_filter_done(self, orig_pcd, filtered_pcd, orig_n, filt_n):
        self._worker = None
        self._orig_pcd = orig_pcd
        self._filtered_pcd = filtered_pcd
        removed = orig_n - filt_n
        pct = (removed / orig_n * 100) if orig_n > 0 else 0
        self._lbl_point_counts.setText(
            f"Original: {orig_n:,} pts  →  Filtered: {filt_n:,} pts  "
            f"(removed {removed:,} = {pct:.1f}%)"
        )
        self._btn_view_result.setEnabled(True)
        self._set_busy(False, "Filter applied — showing comparison…")

        # Open comparison in a background thread (non-blocking)
        filt_name = self._current_filter().NAME
        base = os.path.basename(self._current_pcd_path)

        def _show():
            show_comparison(
                orig_pcd, filtered_pcd,
                title_orig=f"Original ({orig_n:,} pts) — {base}",
                title_filtered=f"{filt_name} ({filt_n:,} pts)"
            )
            self._lbl_status.setText("Comparison closed.")

        t = threading.Thread(target=_show, daemon=True)
        t.start()

    def _on_filter_error(self, msg: str):
        self._worker = None
        self._set_busy(False, f"Error: {msg}")
        QMessageBox.critical(self, "Filter Error", msg)

    def _view_result(self):
        if not self._filtered_pcd:
            return
        center = self._filtered_pcd.get_center()
        o3d.visualization.draw_geometries(
            [self._filtered_pcd], 
            window_name="Filtered Result",
            lookat=center,
            front=[0, 0, 1],
            up=[0, 1, 0]
        )

    def _batch_process(self):
        if not self._archive_root:
            QMessageBox.warning(self, "Error", "No archive loaded.")
            return

        filt = self._current_filter()
        params = self._param_widget.get_values()

        # Automatically determine the output directory by appending "_Filtered"
        # to the name of the currently loaded archive.
        # e.g., "Archive" -> "Archive_Filtered"
        dst_dir = os.path.abspath(self._archive_root) + "_Filtered"

        reply = QMessageBox.question(
            self,
            "Confirm Batch Processing",
            f"This will process EVERY .ply file in '{self._archive_root}' "
            f"using '{filt.NAME}' and copy the results to '{dst_dir}'.\n\n"
            f"Only files labeled as '{self._label_combo.currentText()}' will be filtered. Other files will be copied over intact.\n"
            f"(Note: All .ply files will be rotated to align with the camera).\n\n"
            f"Depending on the dataset size, this may take a long time. Proceed?",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        self._set_busy(True)
        self._lbl_status.setText("Starting batch process...")
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setVisible(True)

        target_label = self._label_combo.currentData()
        self._batch_worker = BatchWorker(self._archive_root, dst_dir, filt, params, getattr(self, "_all_labeled_files", set()), getattr(self, "_raw_labels_dict", {}), target_label)
        self._batch_worker.progress.connect(self._on_batch_progress)
        self._batch_worker.status.connect(self._lbl_status.setText)
        self._batch_worker.finished.connect(self._on_batch_finished)
        self._batch_worker.start()

    def _on_batch_progress(self, current, total):
        self._progress.setRange(0, total)
        self._progress.setValue(current)

    def _on_batch_finished(self, success, msg):
        self._set_busy(False, msg if success else f"Error: {msg}")
        self._progress.setVisible(False)
        self._batch_worker = None
        if success:
            QMessageBox.information(self, "Batch Complete", msg)
        else:
            QMessageBox.critical(self, "Batch Error", msg)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _set_busy(self, busy: bool, msg: str = ""):
        self._combo.setEnabled(not busy)
        self._btn_apply.setEnabled(not busy and bool(self._current_pcd_path))
        self._btn_view_orig.setEnabled(not busy and bool(self._current_pcd_path))
        self._btn_batch.setEnabled(not busy and bool(self._archive_root))
        if msg:
            self._lbl_status.setText(msg)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = FilterExplorer()

    # Auto-load archive if path passed as argument
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        archive_dir = sys.argv[1]
        json_path = os.path.join(archive_dir, "scene_labels.json")
        if os.path.exists(json_path):
            win._archive_root = archive_dir
            win._lbl_archive.setText(archive_dir)
            win._load_artifact_files(json_path)

    win.show()
    sys.exit(app.exec_())
