"""
ReconstructionLabeler.py
========================
A GUI tool for labeling the merged point-cloud reconstructions produced by
createOnePCDfromMultiplePLYs_Helios_Teaser.py.

Each tree has two independent reconstruction outputs:
  • *_merged_teaser.ply   – TEASER++ global registration result
  • *_merged_icp.ply      – ICP-refined result

For every such pair the user assigns two independent boolean labels:
  • icp    – whether the ICP (ICP) reconstruction is acceptable  (true / false)
  • teaser – whether the TEASER reconstruction is acceptable     (true / false)

Labels are persisted in  <root>/reconstruction_labels.json
and can be exported to   <root>/reconstruction_labels.csv
"""

import sys
import os
import json
import csv
import re
import time
import numpy as np
from typing import Dict, Optional, Tuple

import open3d as o3d
from PyQt5.QtCore import Qt, QTimer, QSettings
from PyQt5.QtGui import QFont, QColor, QKeySequence
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QGroupBox, QMessageBox, QProgressBar,
    QListWidget, QListWidgetItem, QAbstractItemView, QFrame,
    QSplitter, QShortcut, QComboBox
)

# Force X11 backend on GNOME Wayland (Linux only)
if sys.platform.startswith("linux"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    os.environ["XDG_SESSION_TYPE"] = "x11"
    os.environ["GDK_BACKEND"] = "x11"
    if "WAYLAND_DISPLAY" in os.environ:
        del os.environ["WAYLAND_DISPLAY"]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

# A label record for one tree:  {"icp": bool|str|None, "teaser": bool|str|None}
from typing import Union
LabelRecord = Dict[str, Union[bool, str, None]]


def _none_to_str(v: Union[bool, str, None]) -> str:
    if v is None:
        return "unlabeled"
    if v == "unknown":
        return "unknown"
    return "true" if v else "false"


def _str_to_none(s: str) -> Union[bool, str, None]:
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "unknown":
        return "unknown"
    return None


class ReconstructionLabelStore:
    """Reads / writes reconstruction labels from a JSON file."""

    VERSION = 1

    def __init__(self, root_dir: str):
        self.root_dir = os.path.abspath(root_dir)
        self.json_path = os.path.join(self.root_dir, "reconstruction_labels.json")
        # key = tree_name (str), value = {"icp": bool|None, "teaser": bool|None}
        self.labels: Dict[str, LabelRecord] = {}
        self.load()

    # ------------------------------------------------------------------
    def load(self):
        if os.path.exists(self.json_path):
            try:
                with open(self.json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                raw = data.get("labels", {})
                self.labels = {}
                for tree, rec in raw.items():
                    self.labels[tree] = {
                        "icp":    _str_to_none(rec.get("icp", "unlabeled")),
                        "teaser": _str_to_none(rec.get("teaser", "unlabeled")),
                    }
            except Exception as e:
                print(f"[ReconLabelStore] Error loading {self.json_path}: {e}")
                self.labels = {}
        else:
            self.labels = {}

    def _compute_stats(self) -> dict:
        total = len(self.labels)
        isp_true    = sum(1 for r in self.labels.values() if r["icp"] is True)
        isp_false   = sum(1 for r in self.labels.values() if r["icp"] is False)
        teaser_true  = sum(1 for r in self.labels.values() if r["teaser"] is True)
        teaser_false = sum(1 for r in self.labels.values() if r["teaser"] is False)
        
        # Additional metrics
        isp_unknown = sum(1 for r in self.labels.values() if r["icp"] == "unknown" or r["icp"] is None)
        teaser_unknown = sum(1 for r in self.labels.values() if r["teaser"] == "unknown" or r["teaser"] is None)
        
        tp = sum(1 for r in self.labels.values() if r["icp"] is True and r["teaser"] is True)
        fp = sum(1 for r in self.labels.values() if r["icp"] is False and r["teaser"] is True)
        tn = sum(1 for r in self.labels.values() if r["icp"] is False and r["teaser"] is False)
        fn = sum(1 for r in self.labels.values() if r["icp"] is True and r["teaser"] is False)

        return {
            "total_labeled_trees": total,
            "isp_true": isp_true,
            "isp_false": isp_false,
            "teaser_true": teaser_true,
            "teaser_false": teaser_false,
            "isp_unknown": isp_unknown,
            "teaser_unknown": teaser_unknown,
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn
        }

    def save(self):
        serializable = {
            tree: {
                "icp":    _none_to_str(rec["icp"]),
                "teaser": _none_to_str(rec["teaser"]),
            }
            for tree, rec in self.labels.items()
        }
        data = {
            "version": self.VERSION,
            "stats":   self._compute_stats(),
            "labels":  serializable,
        }
        tmp = self.json_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self.json_path)
        except Exception as e:
            print(f"[ReconLabelStore] Error saving {self.json_path}: {e}")

    # ------------------------------------------------------------------
    def get_record(self, tree: str) -> LabelRecord:
        return self.labels.get(tree, {"icp": None, "teaser": None})

    def set_record(self, tree: str, rec: LabelRecord):
        if rec.get("icp") is None and rec.get("teaser") is None:
            self.labels.pop(tree, None)
        else:
            self.labels[tree] = rec
        self.save()

    def is_fully_labeled(self, tree: str) -> bool:
        rec = self.labels.get(tree)
        if rec is None:
            return False
        return rec["icp"] is not None and rec["teaser"] is not None

    def is_any_labeled(self, tree: str) -> bool:
        rec = self.labels.get(tree)
        if rec is None:
            return False
        return rec["icp"] is not None or rec["teaser"] is not None


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

RECON_SUBFOLDERS = ["reconstruction", "reconstruction_Voxel002"]
# Pattern: <tree>_merged_teaser.ply or <tree>_merged_icp.ply
MERGED_PATTERN = re.compile(r"^(.+)_merged_(teaser|icp)\.ply$", re.IGNORECASE)


def scan_reconstruction_trees(root_dir: str) -> Dict[str, Dict[str, str]]:
    """
    Walk root_dir and find all merged PLY files produced by the TEASER/ICP script.

    Returns:
        dict  rel_key -> {"teaser": abs_path, "icp": abs_path}
    """
    trees: Dict[str, Dict[str, str]] = {}

    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Only look inside known reconstruction subfolders
        folder_name = os.path.basename(dirpath)
        if folder_name not in RECON_SUBFOLDERS:
            continue

        for fname in filenames:
            m = MERGED_PATTERN.match(fname)
            if not m:
                continue
                
            parent_dir = os.path.dirname(dirpath)
            rel_key = os.path.relpath(parent_dir, root_dir).replace('\\', '/')
            kind = m.group(2).lower()   # "teaser" or "icp"
            abs_path = os.path.join(dirpath, fname)

            if rel_key not in trees:
                trees[rel_key] = {}
            trees[rel_key][kind] = abs_path

    return dict(sorted(trees.items()))


# ---------------------------------------------------------------------------
# Open3D Viewer
# ---------------------------------------------------------------------------

def open3d_viewer(ply_paths, title: str, colors=None) -> str:
    """
    Opens an Open3D viewer for the given PLY file(s).
    Returns: "true", "false", "skip", or "quit".
    """

    if isinstance(ply_paths, str):
        ply_paths = [ply_paths]

    geometries = []
    for i, path in enumerate(ply_paths):
        try:
            pcd = o3d.io.read_point_cloud(path)
            if colors and i < len(colors):
                pcd.paint_uniform_color(colors[i])
            else:
                # Darken the default point cloud colors for solo views to make textures visible
                if pcd.has_colors():
                    pts_colors = np.asarray(pcd.colors)
                    # Reduce red channel specifically to relieve eye strain
                    pts_colors[:, 0] *= 0.3
                    pts_colors = np.clip(pts_colors * 0.5, 0.0, 1.0)
                    pcd.colors = o3d.utility.Vector3dVector(pts_colors)
            
            # Fast normal estimation for cheap shading/shadow effect
            # Re-estimate if normals are completely absent, or if they exist but are all zeros [0,0,0]
            has_valid_normals = pcd.has_normals() and np.abs(np.asarray(pcd.normals)[0]).sum() > 1e-6
            if not has_valid_normals:
                pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=10))
                pcd.orient_normals_towards_camera_location(pcd.get_center() + np.array([0, 0, 10]))
                
            geometries.append(pcd)
        except Exception as e:
            print(f"Error loading {path}: {e}")

    if not geometries:
        return "skip"

    action = ["skip"]

    def make_cb(act, vis):
        def cb(v):
            action[0] = act
            v.close()
            return False
        return cb

    vis = o3d.visualization.VisualizerWithKeyCallback()
    window_name = f"{title}  |  T=True F=False S=Skip Q=Quit  |  W=Fly Forward S=Fly Back"
    vis.create_window(window_name=window_name, width=1280, height=720)
    for pcd in geometries:
        vis.add_geometry(pcd)

    vc = vis.get_view_control()
    if vc is not None and geometries:
        center = geometries[0].get_center()
        vc.set_lookat(center)
        vc.set_front([0, 0, 1])
        vc.set_up([0, 1, 0])
        vc.set_zoom(0.4)

    opt = vis.get_render_option()
    if opt:
        opt.point_size = 2.0
        opt.background_color = np.array([0.05, 0.05, 0.05])
        opt.light_on = True  # Enable native shadows/shading

    start_time = time.time()
    timer_state = {"flashing": False, "flash_start": 0.0, "done": False}

    def animation_callback(v):
        if timer_state["done"]:
            return False
            
        current = time.time()
        elapsed = current - start_time
        
        # After 15 seconds, start the flash
        if not timer_state["flashing"] and elapsed >= 15.0:
            timer_state["flashing"] = True
            timer_state["flash_start"] = current
            render_opt = v.get_render_option()
            if render_opt:
                # Flash red
                render_opt.background_color = np.array([0.8, 0.2, 0.2])
            return True
            
        # Stop the flash after 1 second
        if timer_state["flashing"] and (current - timer_state["flash_start"]) >= 1.0:
            timer_state["flashing"] = False
            timer_state["done"] = True
            render_opt = v.get_render_option()
            if render_opt:
                # Revert to dark gray
                render_opt.background_color = np.array([0.05, 0.05, 0.05])
            return True
            
        return False

    vis.register_animation_callback(animation_callback)

    # Allow users to fly past the zoom wall using W and S keys
    def get_fly_cb(sign):
        def cb(v):
            vc_obj = v.get_view_control()
            if not vc_obj: return False
            cam = vc_obj.convert_to_pinhole_camera_parameters()
            ext = np.array(cam.extrinsic)
            # Translate camera along its local Z-axis
            ext[2, 3] -= 0.2 * sign
            cam.extrinsic = ext
            vc_obj.convert_from_pinhole_camera_parameters(cam, True)
            return False
        return cb

    vis.register_key_callback(ord('W'), get_fly_cb(1))
    vis.register_key_callback(ord('S'), get_fly_cb(-1))

    vis.register_key_callback(ord('T'), make_cb("true", vis))
    vis.register_key_callback(ord('F'), make_cb("false", vis))
    vis.register_key_callback(ord('U'), make_cb("unknown", vis))
    vis.register_key_callback(257, make_cb("true", vis))   # Enter -> True
    vis.register_key_callback(284, make_cb("true", vis))   # Numpad Enter -> True
    vis.register_key_callback(ord('S'), make_cb("skip", vis))
    vis.register_key_callback(ord('Q'), make_cb("quit", vis))

    vis.run()

    vis.destroy_window()
    return action[0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bool_icon(v: Union[bool, str, None]) -> str:
    if v is True:
        return "YES"
    if v is False:
        return "NO "
    if v == "unknown":
        return "UNK"
    return "--- "


def _record_icon(rec: LabelRecord) -> str:
    isp_icon    = _bool_icon(rec["icp"])
    teaser_icon = _bool_icon(rec["teaser"])
    return f"ICP:{isp_icon}  TEASER:{teaser_icon}"


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class ReconstructionLabelWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Reconstruction Labeler  (TEASER / ICP)")
        self.setGeometry(100, 100, 1200, 760)
        self.setMinimumSize(900, 600)

        self.root_dir: str = ""
        self.tree_names: list = []
        self.tree_paths: Dict[str, Dict[str, str]] = {}
        self.label_store: Optional[ReconstructionLabelStore] = None

        # Suppress callbacks while bulk-loading a selection
        self._updating_ui = False

        self._build_ui()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(10)
        root_layout.setContentsMargins(20, 16, 20, 16)

        # Title
        title = QLabel("Reconstruction Labeler")
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title.setStyleSheet("color: #3498db;")
        root_layout.addWidget(title)

        subtitle = QLabel("Label ICP (ICP) and TEASER reconstruction quality per tree  |  true = good,  false = bad")
        subtitle.setStyleSheet("color: #888; font-size: 10pt;")
        root_layout.addWidget(subtitle)

        # Folder row
        folder_grp = QGroupBox("Dataset Root")
        folder_row = QHBoxLayout(folder_grp)
        self.lbl_folder = QLabel("No folder selected.  Browse to select root directory.")
        self.lbl_folder.setStyleSheet("color: #ccc;")
        folder_row.addWidget(self.lbl_folder, stretch=1)

        btn_browse = QPushButton("Browse…")
        btn_browse.setFixedWidth(110)
        btn_browse.clicked.connect(self._browse_folder)
        folder_row.addWidget(btn_browse)

        btn_reload = QPushButton("Reload")
        btn_reload.setFixedWidth(80)
        btn_reload.clicked.connect(self._reload_folder)
        folder_row.addWidget(btn_reload)

        btn_export = QPushButton("Export CSV")
        btn_export.setFixedWidth(100)
        btn_export.clicked.connect(self._export_csv)
        folder_row.addWidget(btn_export)

        root_layout.addWidget(folder_grp)

        # Main split
        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter, stretch=1)

        # ── Left: tree list ──
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        list_grp = QGroupBox("Trees found in dataset")
        list_layout = QVBoxLayout(list_grp)

        legend = QLabel(
            "ICP = ICP reconstruction   |   TEASER = TEASER++ reconstruction\n"
            "Color: green = fully labeled    yellow = partially labeled    white = unlabeled"
        )
        legend.setStyleSheet("color: #888; font-size: 9pt;")
        list_layout.addWidget(legend)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter by Folder:"))
        self.folder_filter_combo = QComboBox()
        self.folder_filter_combo.setStyleSheet("color: #e0e0e0; background-color: #2c3e50; padding: 4px; border-radius: 4px;")
        self.folder_filter_combo.currentIndexChanged.connect(self._populate_list)
        filter_row.addWidget(self.folder_filter_combo)
        list_layout.addLayout(filter_row)

        self.tree_list = QListWidget()
        self.tree_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tree_list.setStyleSheet(
            "QListWidget { background: #0d1b2a; color: #e0e0e0; font-size: 10pt; font-family: monospace; }"
            "QListWidget::item:selected { background: #2471a3; color: white; }"
            "QListWidget::item:hover    { background: #1f3a5f; }"
        )
        self.tree_list.itemSelectionChanged.connect(self._on_tree_selected)
        list_layout.addWidget(self.tree_list)
        left_layout.addWidget(list_grp)
        splitter.addWidget(left_widget)

        # ── Right: controls ──
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)

        ctrl_grp = QGroupBox("Labeling Controls")
        ctrl_layout = QVBoxLayout(ctrl_grp)
        ctrl_layout.setSpacing(10)

        self.lbl_tree_name = QLabel("Select a tree from the list.")
        self.lbl_tree_name.setWordWrap(True)
        self.lbl_tree_name.setStyleSheet("color: #e0e0e0; font-weight: bold; font-size: 11pt;")
        ctrl_layout.addWidget(self.lbl_tree_name)

        sep0 = QFrame(); sep0.setFrameShape(QFrame.HLine); sep0.setStyleSheet("color: #444;")
        ctrl_layout.addWidget(sep0)

        hint = QLabel(
            "Keyboard shortcuts:\n"
            "  I = view ICP cloud         T = view TEASER cloud\n"
            "  Enter = Overlay both       R = Remove labels\n"
            "  S = next tree              N = next unlabeled\n"
            "  U = mark both unknown\n"
            "  (In viewer: T=True  F=False  U=Unknown  S=Skip  Q=Quit)"
        )
        hint.setStyleSheet("color: #666; font-size: 9pt;")
        ctrl_layout.addWidget(hint)

        ctrl_layout.addStretch()

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #444;
                border-radius: 5px;
                text-align: center;
                color: white;
            }
            QProgressBar::chunk { background-color: #2471a3; }
        """)
        ctrl_layout.addWidget(self.progress_bar)

        right_layout.addWidget(ctrl_grp)
        
        # Stats Group
        stats_grp = QGroupBox("Statistics (ICP = Ground Truth)")
        stats_layout = QVBoxLayout(stats_grp)
        self.lbl_stats = QLabel("No stats available.")
        self.lbl_stats.setStyleSheet("color: #e0e0e0; font-family: monospace; font-size: 10pt;")
        stats_layout.addWidget(self.lbl_stats)
        right_layout.addWidget(stats_grp)
        
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)

        # Global stylesheet
        self.setStyleSheet("""
            QMainWindow  { background-color: #1a1a2e; }
            QWidget      { background-color: #1a1a2e; }
            QGroupBox    { color: #e0e0e0; font-weight: bold; border: 1px solid #333;
                           border-radius: 5px; margin-top: 10px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; }
            QPushButton  { background-color: #2c3e50; color: white; border-radius: 4px; padding: 6px; }
            QPushButton:hover   { background-color: #34495e; }
            QPushButton:pressed { background-color: #1a252f; }
            QSplitter::handle { background-color: #333; width: 2px; }
            QLabel { background-color: transparent; }
        """)
        
        self._setup_shortcuts()
        
        self.settings = QSettings("MahdiTheGreat", "ReconstructionLabeler")

    # ------------------------------------------------------------------
    # Keyboard shortcuts
    # ------------------------------------------------------------------

    def _setup_shortcuts(self):
        QShortcut(QKeySequence("I"), self).activated.connect(self._view_isp)
        QShortcut(QKeySequence("T"), self).activated.connect(self._view_teaser)
        QShortcut(QKeySequence("Return"), self).activated.connect(self._view_overlay)
        QShortcut(QKeySequence("Enter"), self).activated.connect(self._view_overlay)
        QShortcut(QKeySequence("R"), self).activated.connect(lambda: (self._quick_set("icp", None), self._quick_set("teaser", None)))
        QShortcut(QKeySequence("S"), self).activated.connect(self._select_next)
        QShortcut(QKeySequence("N"), self).activated.connect(self._select_next_unlabeled)
        QShortcut(QKeySequence("U"), self).activated.connect(lambda: (self._quick_set("icp", "unknown"), self._quick_set("teaser", "unknown")))

    # ------------------------------------------------------------------
    # Folder management
    # ------------------------------------------------------------------

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Root Folder")
        if folder:
            self.root_dir = folder
            self._reload_folder()

    def _reload_folder(self):
        if not self.root_dir or not os.path.isdir(self.root_dir):
            return

        self.lbl_folder.setText(self.root_dir)
        self.label_store = ReconstructionLabelStore(self.root_dir)

        self.setEnabled(False)
        QApplication.processEvents()

        self.tree_paths = scan_reconstruction_trees(self.root_dir)
        self.tree_names = list(self.tree_paths.keys())

        self.folder_filter_combo.blockSignals(True)
        self.folder_filter_combo.clear()
        self.folder_filter_combo.addItem("All Folders", "")
        folders = sorted(list(set(os.path.basename(t) for t in self.tree_names)))
        for f in folders:
            self.folder_filter_combo.addItem(f, f)
        self.folder_filter_combo.blockSignals(False)

        self.setEnabled(True)

        self._populate_list()
        self._update_progress()

        if self.tree_names:
            self.tree_list.setCurrentRow(0)
            
        self._restore_ui_state()

    def _restore_ui_state(self):
        geom = self.settings.value("geometry")
        if geom:
            self.restoreGeometry(geom)
            
        if not self.root_dir: return
        
        filter_text = self.settings.value(f"filter_{self.root_dir}", "")
        if filter_text:
            idx = self.folder_filter_combo.findText(filter_text)
            if idx >= 0:
                self.folder_filter_combo.setCurrentIndex(idx)
                
        last_tree = self.settings.value(f"last_tree_{self.root_dir}", "")
        if last_tree:
            for i in range(self.tree_list.count()):
                if self.tree_list.item(i).data(Qt.UserRole) == last_tree:
                    self.tree_list.setCurrentRow(i)
                    return

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        if self.root_dir:
            self.settings.setValue(f"filter_{self.root_dir}", self.folder_filter_combo.currentText())
            current_tree = self._current_tree()
            if current_tree:
                self.settings.setValue(f"last_tree_{self.root_dir}", current_tree)
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # List
    # ------------------------------------------------------------------

    def _populate_list(self):
        self.tree_list.clear()
        filter_val = self.folder_filter_combo.currentData()
        for tree in self.tree_names:
            if filter_val and os.path.basename(tree) != filter_val:
                continue
            item = self._make_list_item(tree)
            self.tree_list.addItem(item)
        self._update_progress()

    def _make_list_item(self, tree: str) -> QListWidgetItem:
        rec = self.label_store.get_record(tree) if self.label_store else {"icp": None, "teaser": None}
        icon_str = _record_icon(rec)
        text = f"{icon_str}   {tree}"
        item = QListWidgetItem(text)
        item.setData(Qt.UserRole, tree)

        if self.label_store and self.label_store.is_fully_labeled(tree):
            item.setForeground(QColor("#abebc6"))   # green
        elif self.label_store and self.label_store.is_any_labeled(tree):
            item.setForeground(QColor("#f0e68c"))   # yellow
        else:
            item.setForeground(QColor("#e0e0e0"))
        return item

    def _update_list_item(self, row: int):
        if row < 0 or row >= self.tree_list.count():
            return
        old_item = self.tree_list.item(row)
        tree = old_item.data(Qt.UserRole)
        new_item = self._make_list_item(tree)
        old_item.setText(new_item.text())
        old_item.setForeground(new_item.foreground())

    def _update_progress(self):
        total = self.tree_list.count()
        if total == 0:
            self.progress_bar.setMaximum(1)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("0 / 0 fully labeled (0%)")
            return
            
        done = 0
        for i in range(total):
            item = self.tree_list.item(i)
            if item:
                tree = item.data(Qt.UserRole)
                if self.label_store and self.label_store.is_fully_labeled(tree):
                    done += 1
                    
        pct = (done / total) * 100
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(done)
        self.progress_bar.setFormat(f"{done} / {total} fully labeled ({pct:.1f}%)")

        if self.label_store and hasattr(self, 'lbl_stats'):
            stats = self.label_store._compute_stats()
            stats_text = (
                f"TEASER Unknowns: {stats.get('teaser_unknown', 0)}\n"
                f"ICP Unknowns:    {stats.get('isp_unknown', 0)}\n\n"
                f"True Positives:  {stats.get('true_positives', 0)}\n"
                f"False Positives: {stats.get('false_positives', 0)}\n"
                f"True Negatives:  {stats.get('true_negatives', 0)}\n"
                f"False Negatives: {stats.get('false_negatives', 0)}"
            )
            self.lbl_stats.setText(stats_text)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _on_tree_selected(self):
        if self._updating_ui:
            return
        items = self.tree_list.selectedItems()
        if not items or not self.label_store:
            self.lbl_tree_name.setText("Select a tree from the list.")
            return

        tree = items[0].data(Qt.UserRole)
        rec = self.label_store.get_record(tree)
        paths = self.tree_paths.get(tree, {})

        parts = [f"<b>{tree}</b>"]
        if "icp" in paths:
            parts.append(f"<span style='color:#aaa;font-size:9pt;'>ICP: {paths['icp']}</span>")
        else:
            parts.append("<span style='color:#c0392b;'>⚠ No ICP file found</span>")
        if "teaser" in paths:
            parts.append(f"<span style='color:#aaa;font-size:9pt;'>TEASER: {paths['teaser']}</span>")
        else:
            parts.append("<span style='color:#c0392b;'>⚠ No TEASER file found</span>")

        self.lbl_tree_name.setText("<br>".join(parts))
        self.lbl_tree_name.setTextFormat(Qt.RichText)

    def _current_tree(self) -> Optional[str]:
        item = self.tree_list.currentItem()
        if not item:
            return None
        return item.data(Qt.UserRole)

    # ------------------------------------------------------------------
    # Label application
    # ------------------------------------------------------------------

    def _quick_set(self, field: str, value: Optional[bool]):
        """Set icp or teaser quickly."""
        tree = self._current_tree()
        if tree is None or self.label_store is None:
            return
            
        was_fully_labeled = self.label_store.is_fully_labeled(tree)
        
        rec = self.label_store.get_record(tree).copy()
        rec[field] = value
        self.label_store.set_record(tree, rec)

        self._refresh_after_label()

        # Auto-advance once fully labeled (only if it wasn't already)
        if not was_fully_labeled and self.label_store.is_fully_labeled(tree):
            self._select_next_unlabeled()

    def _refresh_after_label(self):
        row = self.tree_list.currentRow()
        self._update_list_item(row)
        self._update_progress()

    # ------------------------------------------------------------------
    # Open3D viewers
    # ------------------------------------------------------------------

    def _view_isp(self):
        tree = self._current_tree()
        if tree is None:
            return
        paths = self.tree_paths.get(tree, {})
        path = paths.get("icp")
        if not path:
            QMessageBox.warning(self, "No File",
                                f"No ICP reconstruction file found for:\n{tree}")
            return
        idx = self.tree_list.currentRow() + 1
        action = open3d_viewer(path, f"[{idx}/{len(self.tree_names)}] ICP/ICP  — {tree}")
        if action in ("true", "false", "unknown"):
            val = True if action == "true" else False if action == "false" else "unknown"
            self._quick_set("icp", val)
        elif action == "skip":
            self._select_next()

    def _view_teaser(self):
        tree = self._current_tree()
        if tree is None:
            return
        paths = self.tree_paths.get(tree, {})
        path = paths.get("teaser")
        if not path:
            QMessageBox.warning(self, "No File",
                                f"No TEASER reconstruction file found for:\n{tree}")
            return
        idx = self.tree_list.currentRow() + 1
        action = open3d_viewer(path, f"[{idx}/{len(self.tree_names)}] TEASER  — {tree}")
        if action in ("true", "false", "unknown"):
            val = True if action == "true" else False if action == "false" else "unknown"
            self._quick_set("teaser", val)
        elif action == "skip":
            self._select_next()

    def _view_overlay(self):
        tree = self._current_tree()
        if tree is None:
            return
        paths = self.tree_paths.get(tree, {})
        to_load = []
        colors = []
        if "icp" in paths:
            to_load.append(paths["icp"])
            colors.append([0.0, 0.706, 0.847])  # Sky Blue: #00B4D8
        if "teaser" in paths:
            to_load.append(paths["teaser"])
            colors.append([1.0, 0.820, 0.400])  # Golden Yellow: #FFD166
        
        if not to_load:
            QMessageBox.warning(self, "No Files", f"No reconstructions found for:\n{tree}")
            return
            
        idx = self.tree_list.currentRow() + 1
        action = open3d_viewer(to_load, f"[{idx}/{len(self.tree_names)}] OVERLAY (ICP + TEASER)  — {tree}", colors=colors)
        if action in ("true", "false", "unknown"):
            val = True if action == "true" else False if action == "false" else "unknown"
            if self.label_store:
                was_fully_labeled = self.label_store.is_fully_labeled(tree)
                rec = self.label_store.get_record(tree).copy()
                rec["icp"] = val
                rec["teaser"] = val
                self.label_store.set_record(tree, rec)
                self._refresh_after_label()
                if not was_fully_labeled and self.label_store.is_fully_labeled(tree):
                    self._select_next_unlabeled()
        elif action == "skip":
            self._select_next()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _select_next(self):
        current = self.tree_list.currentRow()
        nxt = current + 1
        if nxt < self.tree_list.count():
            self.tree_list.setCurrentRow(nxt)
            self.tree_list.scrollToItem(self.tree_list.item(nxt))

    def _select_next_unlabeled(self):
        current = self.tree_list.currentRow()
        for i in list(range(current + 1, self.tree_list.count())) + list(range(0, current + 1)):
            item = self.tree_list.item(i)
            if not item:
                continue
            tree = item.data(Qt.UserRole)
            if self.label_store and not self.label_store.is_fully_labeled(tree):
                self.tree_list.setCurrentRow(i)
                self.tree_list.scrollToItem(item)
                return

    # ------------------------------------------------------------------
    # CSV export
    # ------------------------------------------------------------------

    def _export_csv(self):
        if not self.label_store:
            return
        default = os.path.join(self.root_dir, "reconstruction_labels.csv")
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", default, "CSV Files (*.csv)")
        if not save_path:
            return
        try:
            with open(save_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["tree", "icp", "teaser", "icp_path", "teaser_path"])
                for tree in self.tree_names:
                    rec = self.label_store.get_record(tree)
                    paths = self.tree_paths.get(tree, {})
                    writer.writerow([
                        tree,
                        _none_to_str(rec["icp"]),
                        _none_to_str(rec["teaser"]),
                        paths.get("icp", ""),
                        paths.get("teaser", ""),
                    ])
            QMessageBox.information(self, "Export Successful",
                                    f"Exported to:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error",
                                 f"Failed to export CSV:\n{e}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = ReconstructionLabelWindow()
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        win.root_dir = sys.argv[1]
        win._reload_folder()
    win.show()
    sys.exit(app.exec_())
