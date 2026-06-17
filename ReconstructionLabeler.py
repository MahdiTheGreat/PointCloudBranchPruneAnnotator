"""
ReconstructionLabeler.py
========================
A GUI tool for labeling the merged point-cloud reconstructions produced by
createOnePCDfromMultiplePLYs_Helios_Teaser.py.

Each tree has two independent reconstruction outputs:
  • *_merged_teaser.ply   – TEASER++ global registration result
  • *_merged_icp.ply      – ICP-refined result

For every such pair the user assigns two independent boolean labels:
  • isp    – whether the ISP (ICP) reconstruction is acceptable  (true / false)
  • teaser – whether the TEASER reconstruction is acceptable     (true / false)

Labels are persisted in  <root>/reconstruction_labels.json
and can be exported to   <root>/reconstruction_labels.csv
"""

import sys
import os
import json
import csv
import re
from typing import Dict, Optional, Tuple

import open3d as o3d
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QGroupBox, QMessageBox, QProgressBar,
    QListWidget, QListWidgetItem, QAbstractItemView, QFrame,
    QButtonGroup, QRadioButton, QSplitter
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

# A label record for one tree:  {"isp": bool|None, "teaser": bool|None}
LabelRecord = Dict[str, Optional[bool]]


def _none_to_str(v: Optional[bool]) -> str:
    if v is None:
        return "unlabeled"
    return "true" if v else "false"


def _str_to_none(s: str) -> Optional[bool]:
    if s == "true":
        return True
    if s == "false":
        return False
    return None


class ReconstructionLabelStore:
    """Reads / writes reconstruction labels from a JSON file."""

    VERSION = 1

    def __init__(self, root_dir: str):
        self.root_dir = os.path.abspath(root_dir)
        self.json_path = os.path.join(self.root_dir, "reconstruction_labels.json")
        # key = tree_name (str), value = {"isp": bool|None, "teaser": bool|None}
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
                        "isp":    _str_to_none(rec.get("isp", "unlabeled")),
                        "teaser": _str_to_none(rec.get("teaser", "unlabeled")),
                    }
            except Exception as e:
                print(f"[ReconLabelStore] Error loading {self.json_path}: {e}")
                self.labels = {}
        else:
            self.labels = {}

    def _compute_stats(self) -> dict:
        total = len(self.labels)
        isp_true    = sum(1 for r in self.labels.values() if r["isp"] is True)
        isp_false   = sum(1 for r in self.labels.values() if r["isp"] is False)
        teaser_true  = sum(1 for r in self.labels.values() if r["teaser"] is True)
        teaser_false = sum(1 for r in self.labels.values() if r["teaser"] is False)
        return {
            "total_labeled_trees": total,
            "isp_true": isp_true,
            "isp_false": isp_false,
            "teaser_true": teaser_true,
            "teaser_false": teaser_false,
        }

    def save(self):
        serializable = {
            tree: {
                "isp":    _none_to_str(rec["isp"]),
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
        return self.labels.get(tree, {"isp": None, "teaser": None})

    def set_record(self, tree: str, rec: LabelRecord):
        if rec.get("isp") is None and rec.get("teaser") is None:
            self.labels.pop(tree, None)
        else:
            self.labels[tree] = rec
        self.save()

    def is_fully_labeled(self, tree: str) -> bool:
        rec = self.labels.get(tree)
        if rec is None:
            return False
        return rec["isp"] is not None and rec["teaser"] is not None

    def is_any_labeled(self, tree: str) -> bool:
        rec = self.labels.get(tree)
        if rec is None:
            return False
        return rec["isp"] is not None or rec["teaser"] is not None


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
        dict  tree_name -> {"teaser": abs_path, "icp": abs_path}
        Either "teaser" or "icp" key may be absent if the file does not exist.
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
            tree_name = m.group(1)
            kind = m.group(2).lower()   # "teaser" or "icp"
            abs_path = os.path.join(dirpath, fname)

            if tree_name not in trees:
                trees[tree_name] = {}
            trees[tree_name][kind] = abs_path

    return dict(sorted(trees.items()))


# ---------------------------------------------------------------------------
# Open3D Viewer
# ---------------------------------------------------------------------------

_last_camera_params = None


def open3d_viewer(ply_path: str, title: str) -> str:
    """
    Opens an Open3D viewer for the given PLY file.
    Returns: "true", "false", "skip", or "quit".
    """
    global _last_camera_params

    try:
        pcd = o3d.io.read_point_cloud(ply_path)
    except Exception as e:
        print(f"Error loading {ply_path}: {e}")
        return "skip"

    action = ["skip"]

    def make_cb(act, vis):
        def cb(v):
            action[0] = act
            v.close()
            return False
        return cb

    vis = o3d.visualization.VisualizerWithKeyCallback()
    window_name = f"{title}  |  T=True (Good), F=False (Bad), S=Skip, Q=Quit"
    vis.create_window(window_name=window_name, width=1280, height=720)
    vis.add_geometry(pcd)

    vc = vis.get_view_control()
    if _last_camera_params is not None and vc is not None:
        vc.convert_from_pinhole_camera_parameters(_last_camera_params, True)

    opt = vis.get_render_option()
    if opt:
        opt.point_size = 2.0
        opt.background_color = [0.05, 0.05, 0.05]

    vis.register_key_callback(ord('T'), make_cb("true", vis))
    vis.register_key_callback(ord('F'), make_cb("false", vis))
    vis.register_key_callback(257, make_cb("true", vis))   # Enter -> True
    vis.register_key_callback(284, make_cb("true", vis))   # Numpad Enter -> True
    vis.register_key_callback(ord('S'), make_cb("skip", vis))
    vis.register_key_callback(ord('Q'), make_cb("quit", vis))

    vis.run()

    vc = vis.get_view_control()
    if vc is not None:
        _last_camera_params = vc.convert_to_pinhole_camera_parameters()

    vis.destroy_window()
    return action[0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bool_icon(v: Optional[bool]) -> str:
    if v is True:
        return "YES"
    if v is False:
        return "NO "
    return "--- "


def _record_icon(rec: LabelRecord) -> str:
    isp_icon    = _bool_icon(rec["isp"])
    teaser_icon = _bool_icon(rec["teaser"])
    return f"ISP:{isp_icon}  TEASER:{teaser_icon}"


# ---------------------------------------------------------------------------
# Bool toggle widget
# ---------------------------------------------------------------------------

class BoolLabelWidget(QWidget):
    """
    A compact tri-state toggle:  [—]  [True]  [False]
    Reports changes via a callback: on_change(value: Optional[bool])
    """

    def __init__(self, field_name: str, on_change, parent=None):
        super().__init__(parent)
        self._on_change = on_change
        self._value: Optional[bool] = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        lbl = QLabel(f"<b>{field_name}:</b>")
        lbl.setStyleSheet("color: #ccc; font-size: 11pt;")
        lbl.setFixedWidth(75)
        layout.addWidget(lbl)

        self._bg = QButtonGroup(self)

        self._btn_none  = QRadioButton("Unlabeled")
        self._btn_true  = QRadioButton("True  (good)")
        self._btn_false = QRadioButton("False  (bad)")

        for btn in (self._btn_none, self._btn_true, self._btn_false):
            btn.setStyleSheet("color: #e0e0e0; font-size: 11pt;")
            self._bg.addButton(btn)
            layout.addWidget(btn)

        self._btn_none.setChecked(True)

        self._btn_none.toggled.connect(self._emit)
        self._btn_true.toggled.connect(self._emit)
        self._btn_false.toggled.connect(self._emit)

    def _emit(self):
        if self._btn_true.isChecked():
            new_val = True
        elif self._btn_false.isChecked():
            new_val = False
        else:
            new_val = None
        if new_val != self._value:
            self._value = new_val
            if self._on_change:
                self._on_change(new_val)

    def set_value(self, v: Optional[bool]):
        self._value = v
        for btn in (self._btn_none, self._btn_true, self._btn_false):
            btn.blockSignals(True)
        if v is True:
            self._btn_true.setChecked(True)
        elif v is False:
            self._btn_false.setChecked(True)
        else:
            self._btn_none.setChecked(True)
        for btn in (self._btn_none, self._btn_true, self._btn_false):
            btn.blockSignals(False)

    def get_value(self) -> Optional[bool]:
        return self._value


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class ReconstructionLabelWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Reconstruction Labeler  (TEASER / ISP)")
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

        subtitle = QLabel("Label ISP (ICP) and TEASER reconstruction quality per tree  |  true = good,  false = bad")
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
            "ISP = ICP reconstruction   |   TEASER = TEASER++ reconstruction\n"
            "Color: green = fully labeled    yellow = partially labeled    white = unlabeled"
        )
        legend.setStyleSheet("color: #888; font-size: 9pt;")
        list_layout.addWidget(legend)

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

        # ISP group
        isp_grp = QGroupBox("ISP  —  ICP Reconstruction")
        isp_grp.setStyleSheet(
            "QGroupBox { color: #e67e22; font-weight: bold; border: 1px solid #5d3a1a; border-radius:4px; margin-top:8px; }"
            "QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 3px; }"
        )
        isp_inner = QVBoxLayout(isp_grp)
        self.isp_toggle = BoolLabelWidget("ISP", self._on_isp_changed)
        isp_inner.addWidget(self.isp_toggle)

        isp_btn_row = QHBoxLayout()
        btn_view_isp = QPushButton("View ISP Cloud  (I)")
        btn_view_isp.setMinimumHeight(34)
        btn_view_isp.setStyleSheet("background-color: #7d5a1e; color: white; font-weight: bold;")
        btn_view_isp.clicked.connect(self._view_isp)
        isp_btn_row.addWidget(btn_view_isp)

        btn_isp_true = QPushButton("True  (1)")
        btn_isp_true.setMinimumHeight(34)
        btn_isp_true.setStyleSheet("background-color: #1e8449; color: white; font-weight: bold;")
        btn_isp_true.clicked.connect(lambda: self._quick_set("isp", True))
        isp_btn_row.addWidget(btn_isp_true)

        btn_isp_false = QPushButton("False  (2)")
        btn_isp_false.setMinimumHeight(34)
        btn_isp_false.setStyleSheet("background-color: #922b21; color: white; font-weight: bold;")
        btn_isp_false.clicked.connect(lambda: self._quick_set("isp", False))
        isp_btn_row.addWidget(btn_isp_false)

        isp_inner.addLayout(isp_btn_row)
        ctrl_layout.addWidget(isp_grp)

        # TEASER group
        teaser_grp = QGroupBox("TEASER  —  TEASER++ Reconstruction")
        teaser_grp.setStyleSheet(
            "QGroupBox { color: #3498db; font-weight: bold; border: 1px solid #1a4a6e; border-radius:4px; margin-top:8px; }"
            "QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 3px; }"
        )
        teaser_inner = QVBoxLayout(teaser_grp)
        self.teaser_toggle = BoolLabelWidget("TEASER", self._on_teaser_changed)
        teaser_inner.addWidget(self.teaser_toggle)

        teaser_btn_row = QHBoxLayout()
        btn_view_teaser = QPushButton("View TEASER Cloud  (T)")
        btn_view_teaser.setMinimumHeight(34)
        btn_view_teaser.setStyleSheet("background-color: #1a4a6e; color: white; font-weight: bold;")
        btn_view_teaser.clicked.connect(self._view_teaser)
        teaser_btn_row.addWidget(btn_view_teaser)

        btn_teaser_true = QPushButton("True  (3)")
        btn_teaser_true.setMinimumHeight(34)
        btn_teaser_true.setStyleSheet("background-color: #1e8449; color: white; font-weight: bold;")
        btn_teaser_true.clicked.connect(lambda: self._quick_set("teaser", True))
        teaser_btn_row.addWidget(btn_teaser_true)

        btn_teaser_false = QPushButton("False  (4)")
        btn_teaser_false.setMinimumHeight(34)
        btn_teaser_false.setStyleSheet("background-color: #922b21; color: white; font-weight: bold;")
        btn_teaser_false.clicked.connect(lambda: self._quick_set("teaser", False))
        teaser_btn_row.addWidget(btn_teaser_false)

        teaser_inner.addLayout(teaser_btn_row)
        ctrl_layout.addWidget(teaser_grp)

        sep1 = QFrame(); sep1.setFrameShape(QFrame.HLine); sep1.setStyleSheet("color: #444;")
        ctrl_layout.addWidget(sep1)

        hint = QLabel(
            "Keyboard shortcuts:\n"
            "  I = view ISP cloud         T = view TEASER cloud\n"
            "  1 = ISP True  |  2 = ISP False\n"
            "  3 = TEASER True  |  4 = TEASER False\n"
            "  U = next unlabeled tree    S = next tree\n"
            "  (In viewer: T=True  F=False  S=Skip  Q=Quit)"
        )
        hint.setStyleSheet("color: #666; font-size: 9pt;")
        ctrl_layout.addWidget(hint)

        ctrl_layout.addStretch()

        btn_next = QPushButton("Next Unlabeled Tree  (U)")
        btn_next.setMinimumHeight(38)
        btn_next.clicked.connect(self._select_next_unlabeled)
        ctrl_layout.addWidget(btn_next)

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
            QRadioButton { background-color: transparent; }
            QSplitter::handle { background-color: #333; width: 2px; }
            QLabel { background-color: transparent; }
        """)

    # ------------------------------------------------------------------
    # Keyboard shortcuts
    # ------------------------------------------------------------------

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_I:
            self._view_isp()
        elif key == Qt.Key_T:
            self._view_teaser()
        elif key == Qt.Key_1:
            self._quick_set("isp", True)
        elif key == Qt.Key_2:
            self._quick_set("isp", False)
        elif key == Qt.Key_3:
            self._quick_set("teaser", True)
        elif key == Qt.Key_4:
            self._quick_set("teaser", False)
        elif key == Qt.Key_U:
            self._select_next_unlabeled()
        elif key == Qt.Key_S:
            self._select_next()
        else:
            super().keyPressEvent(event)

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

        self.setEnabled(True)

        self._populate_list()
        self._update_progress()

        if self.tree_names:
            self.tree_list.setCurrentRow(0)

    # ------------------------------------------------------------------
    # List
    # ------------------------------------------------------------------

    def _populate_list(self):
        self.tree_list.clear()
        for tree in self.tree_names:
            item = self._make_list_item(tree)
            self.tree_list.addItem(item)

    def _make_list_item(self, tree: str) -> QListWidgetItem:
        rec = self.label_store.get_record(tree) if self.label_store else {"isp": None, "teaser": None}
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
        tree = self.tree_names[row]
        new_item = self._make_list_item(tree)
        old_item = self.tree_list.item(row)
        old_item.setText(new_item.text())
        old_item.setForeground(new_item.foreground())

    def _update_progress(self):
        if not self.tree_names:
            self.progress_bar.setMaximum(1)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("0 / 0 fully labeled (0%)")
            return
        total = len(self.tree_names)
        done = sum(1 for t in self.tree_names if self.label_store and self.label_store.is_fully_labeled(t))
        pct = (done / total) * 100
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(done)
        self.progress_bar.setFormat(f"{done} / {total} fully labeled ({pct:.1f}%)")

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
            parts.append(f"<span style='color:#aaa;font-size:9pt;'>ISP: {paths['icp']}</span>")
        else:
            parts.append("<span style='color:#c0392b;'>⚠ No ICP file found</span>")
        if "teaser" in paths:
            parts.append(f"<span style='color:#aaa;font-size:9pt;'>TEASER: {paths['teaser']}</span>")
        else:
            parts.append("<span style='color:#c0392b;'>⚠ No TEASER file found</span>")

        self.lbl_tree_name.setText("<br>".join(parts))
        self.lbl_tree_name.setTextFormat(Qt.RichText)

        self._updating_ui = True
        self.isp_toggle.set_value(rec["isp"])
        self.teaser_toggle.set_value(rec["teaser"])
        self._updating_ui = False

    def _current_tree(self) -> Optional[str]:
        row = self.tree_list.currentRow()
        if row < 0 or row >= len(self.tree_names):
            return None
        return self.tree_names[row]

    # ------------------------------------------------------------------
    # Label application
    # ------------------------------------------------------------------

    def _on_isp_changed(self, value: Optional[bool]):
        if self._updating_ui:
            return
        tree = self._current_tree()
        if tree is None or self.label_store is None:
            return
        rec = self.label_store.get_record(tree).copy()
        rec["isp"] = value
        self.label_store.set_record(tree, rec)
        self._refresh_after_label()

    def _on_teaser_changed(self, value: Optional[bool]):
        if self._updating_ui:
            return
        tree = self._current_tree()
        if tree is None or self.label_store is None:
            return
        rec = self.label_store.get_record(tree).copy()
        rec["teaser"] = value
        self.label_store.set_record(tree, rec)
        self._refresh_after_label()

    def _quick_set(self, field: str, value: bool):
        """Set isp or teaser quickly without the radio widget emitting a change."""
        tree = self._current_tree()
        if tree is None or self.label_store is None:
            return
        rec = self.label_store.get_record(tree).copy()
        rec[field] = value
        self.label_store.set_record(tree, rec)

        self._updating_ui = True
        if field == "isp":
            self.isp_toggle.set_value(value)
        else:
            self.teaser_toggle.set_value(value)
        self._updating_ui = False

        self._refresh_after_label()

        # Auto-advance once fully labeled
        if self.label_store.is_fully_labeled(tree):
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
        action = open3d_viewer(path, f"[{idx}/{len(self.tree_names)}] ISP/ICP  — {tree}")
        if action in ("true", "false"):
            self._quick_set("isp", action == "true")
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
        if action in ("true", "false"):
            self._quick_set("teaser", action == "true")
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
            tree = self.tree_names[i]
            if self.label_store and not self.label_store.is_fully_labeled(tree):
                self.tree_list.setCurrentRow(i)
                self.tree_list.scrollToItem(self.tree_list.item(i))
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
                writer.writerow(["tree", "isp", "teaser", "icp_path", "teaser_path"])
                for tree in self.tree_names:
                    rec = self.label_store.get_record(tree)
                    paths = self.tree_paths.get(tree, {})
                    writer.writerow([
                        tree,
                        _none_to_str(rec["isp"]),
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
