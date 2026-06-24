import sys
import os
import json
import csv
from typing import List, Dict, Set, Optional

import open3d as o3d
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QWidget,
    QGroupBox, QMessageBox, QProgressBar,
    QListWidget, QListWidgetItem, QAbstractItemView, QFrame,
    QComboBox
)

# Force X11 backend on GNOME Wayland (Linux only) - matching Annotator.py behavior
if sys.platform.startswith("linux"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    os.environ["XDG_SESSION_TYPE"] = "x11"
    os.environ["GDK_BACKEND"]      = "x11"
    if "WAYLAND_DISPLAY" in os.environ:
        del os.environ["WAYLAND_DISPLAY"]


# ---------------------------------------------------------------------------
# Logic and Data Model
# ---------------------------------------------------------------------------

def scan_ply_files(root_dir: str, target_folder_name: str = "Filtered__noGrass") -> List[str]:
    """Finds all .ply files within folders matching `target_folder_name` under `root_dir`."""
    ply_files = []
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        path_parts = dirpath.split(os.sep)
        if target_folder_name in path_parts:
            for f in filenames:
                if f.lower().endswith(".ply"):
                    ply_files.append(os.path.join(dirpath, f))
    
    return sorted(list(set(ply_files)))

class LabelStore:
    """Manages the reading and writing of labels to a central JSON file."""
    def __init__(self, root_dir: str):
        self.root_dir = os.path.abspath(root_dir)
        self.json_path = os.path.join(self.root_dir, "scene_labels.json")
        self.labels: Dict[str, List[str]] = {}
        self.load()

    def _get_rel_path(self, abs_path: str) -> str:
        return os.path.relpath(abs_path, self.root_dir).replace('\\', '/')

    def load(self):
        if os.path.exists(self.json_path):
            try:
                with open(self.json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.labels = data.get("labels", {})
            except Exception as e:
                print(f"Error loading {self.json_path}: {e}")
                self.labels = {}
        else:
            self.labels = {}

    def _compute_stats(self) -> dict:
        return {
            "total_labeled_files": len(self.labels),
            "total_grass": sum(1 for v in self.labels.values() if "grass" in v),
            "total_artifact": sum(1 for v in self.labels.values() if "artifact" in v),
            "total_none": sum(1 for v in self.labels.values() if "none" in v)
        }

    def save(self):
        data = {
            "version": 1,
            # 'root' is intentionally omitted so the json file remains relative and portable
            "stats": self._compute_stats(),
            "labels": self.labels
        }
        temp_path = self.json_path + ".tmp"
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(temp_path, self.json_path)
        except Exception as e:
            print(f"Error saving {self.json_path}: {e}")

    def get_labels(self, abs_path: str) -> List[str]:
        rel_path = self._get_rel_path(abs_path)
        return self.labels.get(rel_path, [])

    def set_labels(self, abs_path: str, labels: List[str]):
        rel_path = self._get_rel_path(abs_path)
        if not labels:
            if rel_path in self.labels:
                del self.labels[rel_path]
        else:
            self.labels[rel_path] = labels
        self.save()

    def is_labeled(self, abs_path: str) -> bool:
        rel_path = self._get_rel_path(abs_path)
        return rel_path in self.labels


# ---------------------------------------------------------------------------
# Open3D Viewer
# ---------------------------------------------------------------------------

_last_camera_params = None

def open3d_viewer(ply_path: str, current_index: int, total_files: int) -> str:
    """
    Opens an Open3D viewer for the specified PLY file.
    Returns the action performed: "grass", "artifact", "both", "skip", or "quit".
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
    filename = os.path.basename(ply_path)
    window_name = f"[{current_index}/{total_files}] {filename} | G=Grass, Enter/A=Artifact, B=Both, N=None, S=Skip, Q=Quit"
    vis.create_window(window_name=window_name, width=1280, height=720)
    vis.add_geometry(pcd)
    
    vc = vis.get_view_control()
    if _last_camera_params is not None and vc is not None:
        vc.convert_from_pinhole_camera_parameters(_last_camera_params, True)
    elif vc is not None:
        center = pcd.get_center()
        vc.set_lookat(center)
        vc.set_front([0, 0, 1])
        vc.set_up([0, 1, 0])
        vc.set_zoom(0.8)
    
    opt = vis.get_render_option()
    if opt:
        opt.point_size = 2.0
        opt.background_color = [0.05, 0.05, 0.05]

    vis.register_key_callback(ord('G'), make_cb("grass", vis))
    vis.register_key_callback(ord('A'), make_cb("artifact", vis))
    vis.register_key_callback(257, make_cb("artifact", vis)) # Enter
    vis.register_key_callback(284, make_cb("artifact", vis)) # Keypad Enter
    vis.register_key_callback(ord('B'), make_cb("both", vis))
    vis.register_key_callback(ord('S'), make_cb("skip", vis))
    vis.register_key_callback(ord('N'), make_cb("none", vis))
    vis.register_key_callback(ord('Q'), make_cb("quit", vis))

    vis.run()
    
    vc = vis.get_view_control()
    if vc is not None:
        _last_camera_params = vc.convert_to_pinhole_camera_parameters()
        
    vis.destroy_window()

    return action[0]


# ---------------------------------------------------------------------------
# GUI Main Window
# ---------------------------------------------------------------------------

class SceneLabelWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Scene Labeler")
        self.setGeometry(100, 100, 1000, 700)
        self.setMinimumSize(800, 600)

        self.root_dir: str = ""
        self.ply_files: List[str] = []
        self.label_store: Optional[LabelStore] = None

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setSpacing(12)
        root_layout.setContentsMargins(20, 20, 20, 20)

        # Title
        title = QLabel("Scene Labeler")
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title.setStyleSheet("color: #2ecc71;")
        root_layout.addWidget(title)

        # Folder selection row
        folder_grp = QGroupBox("Dataset Root")
        folder_row = QHBoxLayout(folder_grp)
        self.lbl_folder = QLabel("No folder selected. Browse to select a root directory (e.g. Archive).")
        self.lbl_folder.setStyleSheet("color: #ccc;")
        folder_row.addWidget(self.lbl_folder, stretch=1)
        
        btn_browse = QPushButton("Browse Folder…")
        btn_browse.setFixedWidth(130)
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

        # Main horizontal split
        main_hlayout = QHBoxLayout()
        root_layout.addLayout(main_hlayout, stretch=1)

        # Left panel: File List
        list_grp = QGroupBox("PLY Files")
        list_layout = QVBoxLayout(list_grp)
        
        # Legend
        legend_label = QLabel("Legend:  ○ Unlabeled   |   🌿 Grass   |   🔩 Artifact   |   🌿🔩 Both   |   🚫 None")
        legend_label.setStyleSheet("color: #aaa; font-size: 10pt;")
        list_layout.addWidget(legend_label)
        
        # Filter ComboBox
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter by:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["All Files", "Unlabeled", "grass", "artifact", "none"])
        self.filter_combo.currentIndexChanged.connect(self._populate_list)
        filter_row.addWidget(self.filter_combo)
        list_layout.addLayout(filter_row)

        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.file_list.setStyleSheet(
            "QListWidget { background: #16213e; color: #e0e0e0; font-size: 11pt; }"
            "QListWidget::item:selected { background: #2980b9; color: white; }"
            "QListWidget::item:hover    { background: #1f3a5f; }"
        )
        self.file_list.itemSelectionChanged.connect(self._on_file_selected)
        self.file_list.itemDoubleClicked.connect(self._open_viewer_for_current)
        list_layout.addWidget(self.file_list)
        main_hlayout.addWidget(list_grp, stretch=2)

        # Right panel: Controls
        ctrl_grp = QGroupBox("Labeling Controls")
        ctrl_layout = QVBoxLayout(ctrl_grp)
        ctrl_layout.setSpacing(15)

        self.lbl_current_file = QLabel("Select a file from the list.")
        self.lbl_current_file.setWordWrap(True)
        self.lbl_current_file.setStyleSheet("color: #e0e0e0; font-weight: bold;")
        ctrl_layout.addWidget(self.lbl_current_file)

        self.lbl_current_status = QLabel("Status: Unknown")
        self.lbl_current_status.setStyleSheet("color: #aaa;")
        ctrl_layout.addWidget(self.lbl_current_status)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #444;")
        ctrl_layout.addWidget(sep)

        # Buttons
        btn_viewer = QPushButton("Open Viewer (Enter / Double Click)")
        btn_viewer.setMinimumHeight(40)
        btn_viewer.clicked.connect(self._open_viewer_for_current)
        ctrl_layout.addWidget(btn_viewer)

        btn_grass = QPushButton("Label: Grass (G)")
        btn_grass.setMinimumHeight(35)
        btn_grass.setStyleSheet("background-color: #27ae60; color: white; font-weight: bold;")
        btn_grass.clicked.connect(lambda: self._apply_label_from_gui(["grass"]))
        ctrl_layout.addWidget(btn_grass)

        btn_artifact = QPushButton("Label: Artifact (A)")
        btn_artifact.setMinimumHeight(35)
        btn_artifact.setStyleSheet("background-color: #c0392b; color: white; font-weight: bold;")
        btn_artifact.clicked.connect(lambda: self._apply_label_from_gui(["artifact"]))
        ctrl_layout.addWidget(btn_artifact)

        btn_both = QPushButton("Label: Both (B)")
        btn_both.setMinimumHeight(35)
        btn_both.setStyleSheet("background-color: #d35400; color: white; font-weight: bold;")
        btn_both.clicked.connect(lambda: self._apply_label_from_gui(["grass", "artifact"]))
        ctrl_layout.addWidget(btn_both)

        btn_none = QPushButton("Label: None (N)")
        btn_none.setMinimumHeight(35)
        btn_none.setStyleSheet("background-color: #8e44ad; color: white; font-weight: bold;")
        btn_none.clicked.connect(lambda: self._apply_label_from_gui(["none"]))
        ctrl_layout.addWidget(btn_none)

        btn_remove = QPushButton("Remove Label (R)")
        btn_remove.setMinimumHeight(35)
        btn_remove.setStyleSheet("background-color: #7f8c8d; color: white;")
        btn_remove.clicked.connect(lambda: self._apply_label_from_gui([]))
        ctrl_layout.addWidget(btn_remove)

        ctrl_layout.addStretch()

        btn_next = QPushButton("Next Unlabeled (U)")
        btn_next.setMinimumHeight(40)
        btn_next.clicked.connect(self._select_next_unlabeled)
        ctrl_layout.addWidget(btn_next)

        # Progress bar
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
            QProgressBar::chunk {
                background-color: #2980b9;
            }
        """)
        ctrl_layout.addWidget(self.progress_bar)

        main_hlayout.addWidget(ctrl_grp, stretch=1)

        # Global stylesheet
        self.setStyleSheet("""
            QMainWindow { background-color: #1a1a2e; }
            QGroupBox { color: #e0e0e0; font-weight: bold; border: 1px solid #333; border-radius: 5px; margin-top: 10px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }
            QPushButton { background-color: #2c3e50; color: white; border-radius: 4px; padding: 6px; }
            QPushButton:hover { background-color: #34495e; }
            QPushButton:pressed { background-color: #1a252f; }
        """)

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_G:
            self._apply_label_from_gui(["grass"])
        elif key == Qt.Key_A:
            self._apply_label_from_gui(["artifact"])
        elif key == Qt.Key_B:
            self._apply_label_from_gui(["grass", "artifact"])
        elif key == Qt.Key_N:
            self._apply_label_from_gui(["none"])
        elif key == Qt.Key_R:
            self._apply_label_from_gui([])
        elif key == Qt.Key_U:
            self._select_next_unlabeled()
        elif key == Qt.Key_S:
            self._select_next(skip_labeled=False)
        elif key == Qt.Key_Return or key == Qt.Key_Enter:
            self._open_viewer_for_current()
        else:
            super().keyPressEvent(event)

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Root Folder")
        if folder:
            self.root_dir = folder
            self._reload_folder()

    def _reload_folder(self):
        if not self.root_dir or not os.path.isdir(self.root_dir):
            return
        
        self.lbl_folder.setText(self.root_dir)
        self.label_store = LabelStore(self.root_dir)
        
        # Disable UI during scan
        self.setEnabled(False)
        QApplication.processEvents()
        
        self.ply_files = scan_ply_files(self.root_dir)
        
        # --- Validation Check ---
        try:
            import ArchiveValidator
            missing, unlabeled, json_c, disk_c = ArchiveValidator.get_scene_label_differences(self.root_dir)
            if missing or unlabeled:
                msg = f"Validation Warning!\n\n"
                if missing:
                    msg += f"• {len(missing)} labeled files are missing from disk.\n"
                if unlabeled:
                    msg += f"• {len(unlabeled)} PLY files on disk have no labels.\n"
                msg += "\nCheck the terminal console for a detailed list."
                
                print("\n--- Scene Label Validation Failed ---")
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
        
        self.setEnabled(True)
        
        self._populate_list()
        self._update_progress()
        
        if self.ply_files:
            self.file_list.setCurrentRow(0)

    def _populate_list(self):
        self.file_list.clear()
        
        filter_text = "All Files"
        if hasattr(self, 'filter_combo'):
            filter_text = self.filter_combo.currentText()

        for idx, abs_path in enumerate(self.ply_files):
            rel_path = self.label_store._get_rel_path(abs_path)
            labels = self.label_store.get_labels(abs_path)
            
            if filter_text == "Unlabeled":
                if labels: continue
            elif filter_text != "All Files":
                if filter_text not in labels: continue
            
            icon = "○"
            if "grass" in labels and "artifact" in labels:
                icon = "🌿🔩"
            elif "grass" in labels:
                icon = "🌿"
            elif "artifact" in labels:
                icon = "🔩"
            elif "none" in labels:
                icon = "🚫"

            text = f"{icon}  {rel_path}"
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, abs_path)
            self.file_list.addItem(item)

    def _update_list_item(self, row: int):
        if row < 0 or row >= self.file_list.count():
            return
        
        item = self.file_list.item(row)
        abs_path = item.data(Qt.UserRole)
        rel_path = self.label_store._get_rel_path(abs_path)
        labels = self.label_store.get_labels(abs_path)
        
        icon = "○"
        if "grass" in labels and "artifact" in labels:
            icon = "🌿🔩"
        elif "grass" in labels:
            icon = "🌿"
        elif "artifact" in labels:
            icon = "🔩"
        elif "none" in labels:
            icon = "🚫"

        item.setText(f"{icon}  {rel_path}")

    def _update_progress(self):
        if not self.ply_files:
            self.progress_bar.setMaximum(1)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("0 / 0 labeled (0%)")
            return
            
        labeled_count = sum(1 for p in self.ply_files if self.label_store.is_labeled(p))
        total = len(self.ply_files)
        pct = (labeled_count / total) * 100
        
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(labeled_count)
        self.progress_bar.setFormat(f"{labeled_count} / {total} labeled ({pct:.1f}%)")

    def _on_file_selected(self):
        items = self.file_list.selectedItems()
        if not items:
            self.lbl_current_file.setText("Select a file from the list.")
            self.lbl_current_status.setText("Status: Unknown")
            return

        abs_path = items[0].data(Qt.UserRole)
        rel_path = self.label_store._get_rel_path(abs_path)
        labels = self.label_store.get_labels(abs_path)

        self.lbl_current_file.setText(rel_path)
        
        if labels:
            self.lbl_current_status.setText(f"Status: Labeled ({', '.join(labels)})")
        else:
            self.lbl_current_status.setText("Status: Unlabeled")

    def _apply_label_from_gui(self, labels: List[str]):
        row = self.file_list.currentRow()
        if row < 0 or not self.label_store:
            return

        item = self.file_list.item(row)
        abs_path = item.data(Qt.UserRole)
        was_labeled = self.label_store.is_labeled(abs_path)
        
        self.label_store.set_labels(abs_path, labels)
        
        self._update_list_item(row)
        self._update_progress()
        self._on_file_selected() # update labels in right panel
        
        if was_labeled:
            self._select_next(skip_labeled=False)
        else:
            self._select_next_unlabeled()

    def _open_viewer_for_current(self):
        row = self.file_list.currentRow()
        if row < 0 or not self.label_store:
            return

        item = self.file_list.item(row)
        abs_path = item.data(Qt.UserRole)
        was_labeled = self.label_store.is_labeled(abs_path)
        
        action = open3d_viewer(abs_path, row + 1, len(self.ply_files))
        
        if action == "quit":
            return
        elif action in ("grass", "artifact", "both", "none"):
            labels = []
            if action == "grass": labels = ["grass"]
            elif action == "artifact": labels = ["artifact"]
            elif action == "both": labels = ["grass", "artifact"]
            elif action == "none": labels = ["none"]
            
            self.label_store.set_labels(abs_path, labels)
            self._update_list_item(row)
            self._update_progress()
            self._on_file_selected()
            
            if was_labeled:
                self._select_next(skip_labeled=False)
            else:
                self._select_next_unlabeled()
        elif action == "skip":
            self._select_next(skip_labeled=False)

    def _select_next(self, skip_labeled=False):
        current_row = self.file_list.currentRow()
        if current_row < 0:
            current_row = -1
            
        for i in range(current_row + 1, self.file_list.count()):
            if skip_labeled:
                item = self.file_list.item(i)
                abs_path = item.data(Qt.UserRole)
                if self.label_store.is_labeled(abs_path):
                    continue
            self.file_list.setCurrentRow(i)
            self.file_list.scrollToItem(self.file_list.item(i))
            return
            
        # If we reached the end, maybe wrap around
        if skip_labeled:
            for i in range(0, current_row + 1):
                item = self.file_list.item(i)
                abs_path = item.data(Qt.UserRole)
                if not self.label_store.is_labeled(abs_path):
                    self.file_list.setCurrentRow(i)
                    self.file_list.scrollToItem(self.file_list.item(i))
                    return

    def _select_next_unlabeled(self):
        self._select_next(skip_labeled=True)

    def _export_csv(self):
        if not self.label_store:
            return
            
        save_path, _ = QFileDialog.getSaveFileName(self, "Export CSV", os.path.join(self.root_dir, "scene_labels.csv"), "CSV Files (*.csv)")
        if save_path:
            try:
                with open(save_path, "w", newline='', encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["relative_path", "labels"])
                    for rel_path, labels in self.label_store.labels.items():
                        writer.writerow([rel_path, ";".join(labels)])
                QMessageBox.information(self, "Export Successful", f"Exported labels to:\n{save_path}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to export CSV:\n{e}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = SceneLabelWindow()
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        win.root_dir = sys.argv[1]
        win._reload_folder()
    win.show()
    sys.exit(app.exec_())
