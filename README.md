# 3BOT: Point Cloud Branch Prune Annotator Toolkit

Welcome to the **3BOT Toolkit**! Whether you are a student, researcher, or developer, this guide is written to help you easily understand and run the entire pipeline. This toolkit is designed to process, register, and annotate raw 3D Point Cloud scans of trees for robotic pruning. We take raw, unaligned depth scans captured by a robot in the field and merge them into a single, perfectly aligned 3D model of a tree.

---

## ⚡ 1. Running Locally with uv (Recommended)

This project uses [uv](https://docs.astral.sh/uv/), an extremely fast Python package and project manager written in Rust, to handle its virtual environment and dependencies.

### Installation & Setup

1. **Install uv**: If you don't already have `uv` installed, you can install it quickly:
   - **Linux/macOS**: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - **Windows**: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

2. **Run Scripts**: You do not need to manually create or activate a virtual environment! `uv` automatically handles all of that for you. Simply prefix any script with `uv run`, and it will automatically install any missing dependencies defined in the project and execute the script in an isolated environment.
   ```bash
   uv run Annotator.py
   ```

---

## 🐳 2. Running via Docker (Linux)

For a fully isolated environment that avoids complex system dependencies (especially Qt/X11 requirements), you can use the provided `Dockerfile` and `run_docker.sh` wrapper script. **Note: This script is designed specifically for Linux. If you want to run this Docker environment on Windows, you must use WSL (Windows Subsystem for Linux).**

The `run_docker.sh` script automatically:
1. Builds the Docker image.
2. Detects and enables NVIDIA GPU support if available.
3. Forwards your X11 display so the GUI renders directly on your host machine.
4. Mounts your dataset folder into the container.

### How to use:

```bash
# Usage: ./run_docker.sh <SCRIPT_TO_RUN> [path/to/dataset]

# Example 1: Run the main annotator with the default example_data
./run_docker.sh Annotator.py

# Example 2: Run a specific tool and mount your custom dataset folder
./run_docker.sh SceneLabeler.py ./Archive
```

Available GUI scripts supported by this container include `Annotator.py`, `SceneLabeler.py`, and `FilterExplorer.py`.

---

## 🪟 3. Creating the Windows Executable

Standalone Windows executables can be built using the provided `build_windows.bat` script. This bundles the Python runtime and all heavy dependencies into a single, highly efficient portable folder (`builtApplication\PointCloudTools`), requiring no installation by end users.

By modifying the `PointCloudBranchPruneAnnotator.spec` file, you can easily configure which scripts are built (e.g., `Annotator.py`, `FilterExplorer.py`). They will all compile into this same `PointCloudTools` folder and share the large dependencies. This build process has been optimized to generate individual executables for each script referenced in the `build_windows.bat` file, while maintaining cost-effectiveness and performance comparable to a single-script build method, giving you additional executables without multiplying disk space usage!

---

## 🎯 4. Annotator.py

This is the primary manual annotation workflow tool used for selecting pruning points and clustering branches.

### How to run:
```bash
uv run Annotator.py [path/to/dataset]
# Or via docker:
./run_docker.sh Annotator.py [path/to/dataset]
```
*(Note: You can pass the dataset folder directly as a command-line argument to skip the GUI folder-browse dialog.)*

### Usage Workflow:
1. **Browse Folder**: Select the dataset folder containing the PLY files.
2. **Pick Points (Stage 1)**: In the 3D Viewer, use **Shift + Left Click** to pick exactly **two points on the same branch**:
   - **1st Point**: The exact pruning location.
   - **2nd Point**: Any point on the same branch (used as a seed to identify the cluster).
   - Press **Q** to generate the virtual gripper.
3. **Pilot the Gripper (Stage 2)**: A first-person review window opens. Use `WASD`/`RF` to pilot the cuboid into position with full 6-DOF control. Press **C** to confirm the cut-plane.
4. **Review Cluster (Stage 3)**: The clustered branch is displayed in orange. Press **C** to accept the cluster and save the annotation to a JSON file.

### Controls

#### Stage 1: 3D Picking Viewer
| Action | Control |
|--------|---------|
| Pick a point | Shift + Left Click |
| Undo last pick | Shift + Right Click |
| Generate gripper / End session | Q or Escape |
| Rotate view | Mouse drag |
| Zoom | Scroll wheel |
| Pan | Ctrl + drag |

#### Stage 2: Gripper Review Viewer (First-Person Flight Sim)
| Action | Control |
|--------|---------|
| Pitch Up / Down | W / S |
| Yaw Left / Right | A / D |
| Roll CCW / CW | Q / E |
| Strafe Up / Down | Up / Down Arrow |
| Strafe Left / Right | Left / Right Arrow |
| Thrust Forward / Backward | R / F |
| Resize Gripper Thickness | + / - |
| Confirm & Proceed to Clustering | C |
| Discard & Retry | X |
| Skip Clustering & Save | B |
| Recenter Camera | T |

*Note: The original pruning point (orange sphere) and seed point (blue sphere) remain visible while piloting the gripper.*
*Note: Any points physically caught inside the cuboid volume act as a "solid wall" to block clustering bleed-through, and are automatically forced into the final cluster.*

#### Stage 3: Cluster Review Viewer
| Action | Control |
|--------|---------|
| Accept Cluster & Save | C |
| Reject Cluster & Enter Refinement | X |

#### Stage 4: Refinement Gripper Viewer
If a cluster is rejected, you can pick two new points on the screen to spawn a refinement cuboid to add or remove specific chunks of the point cloud.
| Action | Control |
|--------|---------|
| Resize Gripper Thickness | + / - |
| Add Cuboid Region to Cluster | C |
| Remove Cuboid Region from Cluster | X |
| Discard Refinement | Z |
| (Flight controls are identical to Stage 2) | W/A/S/D/Q/E/Arrows/R/F |

*Note: The cuboid in Stage 4 acts as a manual 3D brush. Even if the algorithm fails to find a logical cluster, any points physically inside the cuboid will be forcefully added or removed!*

### Output Format

Annotations are saved in a separate `.json` file for each `.ply` file in the dataset folder. For example, `tree_1.ply` will generate `tree_1.json`:

```json
{
  "annotations": [
    {
      "annotation_id": 1,
      "transformation_matrix": [
        [1.0, 0.0, 0.0, -0.019],
        [0.0, 1.0, 0.0, -0.27],
        [0.0, 0.0, 1.0, -0.8],
        [0.0, 0.0, 0.0, 1.0]
      ],
      "branch_point_count": 14200,
      "branch_point_indices": [
        71560, 71561, 71562
      ]
    }
  ]
}
```

#### Field Descriptions

| Field | Description |
|-------|-------------|
| `annotation_id` | Unique 1-based identifier for the annotation |
| `transformation_matrix` | 4×4 rigid-body matrix capturing the precise position and orientation of the cut-plane cuboid. The Z-axis is strictly enforced to point outward toward the pruned branch, and the rotation component is always right-handed (det = +1). |
| `branch_point_count` | Number of points in the annotated branch cluster (0 if clustering was skipped) |
| `branch_point_indices` | List of point indices in the branch cluster (empty list if clustering was skipped) |

### Validation & Testing

You can visually and mathematically validate your output JSON data using the included testing script:

```bash
uv run test_transformation.py --folder example_data
```

This script reads every `.ply` and `.json` pair in a folder, loads them into a single 3D window, and overlays all annotations simultaneously. It acts as a purely visual audit, allowing you to manually verify that the cut-planes align correctly with the branches and that the Z-axes point outward appropriately.

### Extending the App: Adding Custom Algorithms

The app uses a dynamic plugin architecture for clustering. There is no hardcoded list of algorithms; instead, the UI dynamically loads them at runtime using Python's subclass discovery (`BaseClustering.__subclasses__()`).

The base blueprint (`BaseClustering`) and the currently active built-in algorithms (`RadiusGraphClustering` and `DBSCANClustering`) are defined in `Annotator.py` starting around **line 197**.

To add a new algorithm, you do not need to touch the UI code. Simply subclass `BaseClustering` anywhere in `Annotator.py` (e.g., alongside the others):

```python
class MyNewClustering(BaseClustering):
    name = "My Custom Algorithm"

    def create_ui(self):
        # (Optional) Create and return a QWidget containing any tunable parameters.
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.addWidget(QLabel("My Parameter:"))
        self.spin = QDoubleSpinBox()
        layout.addWidget(self.spin)
        return page

    def get_kwargs(self, avg_dist: float):
        # (Optional) Read your UI parameters and return them as kwargs for cluster().
        return {
            "my_param": self.spin.value() * avg_dist
        }

    def cluster(self, points, seed_idx, exclude_mask, **kwargs):
        # Perform clustering and return a 1D array of indices belonging to the branch.
        my_param = kwargs.get("my_param", 0.05)
        # ... logic ...
        return kept_indices
```

The app will automatically discover your class on startup, add its `name` to the UI dropdown menu, display its parameter widget, and route data to its `.cluster()` method.

### Under the Hood: Smart Logic & Efficiencies

To make the annotation process robust and seamless across point clouds of varying densities, the application uses several smart calculations under the hood:

#### 1. Interactive Dynamic Parameter Scaling

Every time a file is loaded, the application measures the **median** nearest-neighbour (NN) distance across all points. The UI exposes a multiplier so you can tune the effective clustering radius — a multiplier of 2.5 means the clustering radius is exactly 2.5× the median NN distance.

**Why median instead of mean?** The median is robust to isolated noise and outlier points that would otherwise inflate the threshold significantly.

**Known limitation — non-uniform point clouds & gaps:** `compute_nearest_neighbor_distance()` returns the distance to each point's single nearest neighbour. On point clouds where density varies significantly (e.g., a very dense trunk scan combined with sparse outer branches), the *median* of these distances will be dominated by the densest region of the cloud. This causes the auto-computed radius to be **too small** for sparse branch sections, or sometimes unable to cross empty gaps caused by sensor noise. If the clusterer fails to connect distant-but-connected points:
- Increase the **Radius Mult** (or **Eps Mult**) spinner in the Clustering Settings panel to compensate (e.g., from `4.0` to `5.0` or `6.0`).
- **Best Practice Workflow**: Leave the default at `4.0` for most branches. A tight radius cleanly isolates branches at forks. Only increase it when you specifically encounter a gap that stops the clustering halfway. Once that difficult branch is saved, return the multiplier to `4.0`. Keeping the multiplier too high globally increases the risk of the algorithm leaping across empty space and accidentally merging two separate, neighboring branches together.
- Alternatively, re-annotate after downsampling the dense region of the point cloud to make density more uniform.

**Why does the cut-plane thickness scale, but not the gripper width?**
- **`cuboid_height` (Cut-Plane Thickness) Scales with Density**: The thickness of the virtual cut-plane scales dynamically with the point density to ensure it acts as a solid, impenetrable wall. If the cloud is sparse and the cut-plane is too thin, the clustering algorithm might slip through the gaps.
- **`CUBOID_SIDE` (Gripper Width) is Fixed Physical Scale**: The width of the cuboid represents the physical opening of your real-world robotic gripper (default: 8cm) and the physical thickness of the branch (3-5cm). This is a real-world physical dimension. If we scaled it by the camera's resolution, a high-resolution scan would shrink the virtual gripper to the size of a needle, making it impossible to fit a physical branch inside it. Keeping it at a fixed 8cm ensures it accurately represents the physical tool regardless of point cloud density.

#### 2. Graph-Based Branch Clustering
The primary clustering mechanism is a **Radius Graph** (connected-components), with DBSCAN available as a legacy alternative:
1. **Graph Construction**: The algorithm creates a graph connecting any two points closer than the radius threshold, preventing the cluster from leaping across gaps between adjacent branches.
2. **Connected Components**: The virtual cuboid severs the branch from the trunk via half-space exclusion. The algorithm then floods out from the seed point through the graph, stopping precisely at the cut-plane and cleanly isolating the target branch.

**Legacy DBSCAN Parameters (if selected):**
- **Epsilon (radius)**: The maximum distance between two samples for one to be considered as in the neighborhood of the other. Increase this if branches appear fragmented.
- **Min. samples**: The number of samples (or total weight) in a neighborhood for a point to be considered as a core point. Increase this to ignore small noisy regions.

#### 3. Half-Space Exclusion (Clean Cuts)
Before running the clusterer, the application masks out the entire half-space on the opposite side of the cut-plane from the seed point. Points that fall exactly *on* the cut-plane are also excluded (using `<= 0` rather than `< 0`), preventing any cross-cut bleed.

To strictly enforce a deterministic Z-axis direction in the output data, the seed point proximity to the cut-plane is checked with an **epsilon tolerance** (`1e-6`) rather than an exact zero comparison. This correctly catches numerically near-zero cases that floating-point arithmetic would miss. If the seed is detected to be too close to the plane, a warning dialog blocks the operation and forces you to reposition the cuboid.

#### 4. Right-Handed Transformation Matrix
The saved 4×4 transformation matrix always has a **right-handed** rotation component (determinant = +1). If the cuboid's raw Z-axis happens to point away from the branch (seed point on the wrong side), the app corrects this by flipping **both the X and Z columns** together. Flipping two columns preserves `det(R) = +1`, producing a valid rotation rather than a reflection.

#### 5. Overhead Edge-On Viewing
Pressing the **T** key in Stage 2 snaps the camera to look directly *down* at the center of the gripper from above. Because the virtual cut-plane is so thin, viewing it edge-on makes it appear as a sharp line cutting across the branch, allowing easy verification of the cut angle.

#### 6. Mutually Exclusive Labels & Hierarchical Annotation
During the clustering phase, the algorithm explicitly excludes any points that belong to previously saved annotations. This creates "invisible walls" that prevent the algorithm from bleeding into neighboring branches that have already been labeled, ensuring mutually exclusive instance labels.

**Hierarchical Annotation Strategy**: Because of this exclusion logic, you can annotate a tree hierarchically to solve difficult boundary problems. If a parent branch and a child branch merge smoothly, it can be difficult for the clustering algorithm to know where to stop. By annotating the smaller child branches *first*, those points become locked. Then, when you annotate the parent branch later, the clustering algorithm will naturally stop exactly at the boundary of the child branches since it is physically blocked from claiming those points.

---

## 🏷️ 5. SceneLabeler.py

A standalone rapid keyboard-driven tool for assigning high-level scene categories (e.g., "Grass", "Artifact") to entire `.ply` scenes.

### How to run:
```bash
uv run SceneLabeler.py [path/to/dataset]
# Or via docker:
./run_docker.sh SceneLabeler.py [path/to/dataset]
```
*(Note: You can pass the dataset folder directly as a command-line argument to skip the GUI folder-browse dialog.)*

### Usage Workflow:
This tool allows for very quick triaging of large datasets by mapping keys to categories, instantly classifying full scenes before deeper point-level filtering is performed.

---

## 🧹 6. FilterExplorer.py

A GUI tool to browse artifact-labeled point clouds and apply modular flying-pixel/outlier filters. Features a mathematically sound angle-based shadow point filter.

### How to run:
```bash
uv run FilterExplorer.py [path/to/dataset]
# Or via docker:
./run_docker.sh FilterExplorer.py [path/to/dataset]
```
*(Note: You can pass the dataset folder directly as a command-line argument to skip the GUI folder-browse dialog.)*

### Usage Workflow & Selective Filtering:
When you run the filter, the GUI allows you to select a specific label. The algorithm will strictly filter files matching that label, while seamlessly copying all remaining unlabeled files over, perfectly preserving your original directory structure.

**Output Folder Naming**: The output folder is generated automatically by taking the name of your input directory and appending `_Filtered`. For example, if you input a folder named `Archive`, the filtered output will be saved alongside it in a new folder called `Archive_Filtered`.

### Flying Pixel Artifacts & Shadow Points Filter

#### What are Shadow Points in a Point Cloud?

Shadow points (also widely known in the industry as "flying pixels," "mixed pixels," or "ghost points") are common visual artifacts found in 3D point clouds. They appear as a streak, web, or "shadow" of fake data points floating in mid-air, typically stretching between the sharp edge of a foreground object and the background behind it.

#### Why do they happen?

This is fundamentally a physical hardware limitation at depth discontinuities. 3D sensors, like Time-of-Flight (ToF) cameras and LiDAR, project light and measure the time or phase shift of the reflection.

* When the sensor points exactly at the sharp edge of a foreground object, a single pixel's field of view is split.
* Part of the light pulse hits the foreground object, while the rest travels past the edge and hits the background.
* The sensor receives reflected photons from two different distances for that single pixel.
* Because a single pixel can only output one depth value, the sensor mathematically averages the two returning signals. The resulting calculation places a false 3D point in the empty space between the foreground and the background.

#### Filtering Approach

We implemented an **Angle-based Shadow Points Filter** in the Artifact Filter Explorer to counteract this. The concept relies on viewing geometry:
1. **Flying Pixels** form an artificial surface that stretches outwards from the camera. The normal vector ($\vec{n}$) of this surface is nearly perpendicular to the viewing ray ($\vec{v}$) connecting the camera origin to the point.
2. **Real Surfaces** face the camera, so their normal vectors point back towards the camera, meaning they are nearly parallel (or anti-parallel) to the viewing ray.

#### Mathematical Formulation & Implementation Comparison
If we let $\hat{v}$ be the normalized viewing ray and $\hat{n}$ be the normalized surface normal, we compute the dot product:
$$|\hat{n} \cdot \hat{v}| = |\cos(\theta)|$$

- For **flying pixels**, the angle $\theta \approx 90^\circ$, so $|\hat{n} \cdot \hat{v}| \approx 0$.
- For **real surfaces**, the angle $\theta \approx 0^\circ$ or $180^\circ$, so $|\hat{n} \cdot \hat{v}| \approx 1$.

We filter out flying pixels by enforcing the threshold: **Keep points where $|\hat{n} \cdot \hat{v}| \ge \sin(\epsilon)$**, where $\epsilon$ is the **Removal Zone Half-Width** — the angular half-width of the band around 90° that is treated as artifact. The two expressions are equivalent:

$$|\hat{n} \cdot \hat{v}| \ge \sin(\epsilon) \iff |\theta - 90°| \ge \epsilon$$

So a value of $\epsilon = 10°$ removes all points whose normal is within 10° of being exactly perpendicular to the viewing ray (i.e., the band $80° \text{–} 100°$ is removed). The `sin` converts the degree parameter into the cosine domain in which the dot product lives.

When researching existing implementations of this filter, we found two main approaches:
* **Point Cloud Library (PCL - `shadowpoints.hpp`)**: Computes `abs(dot(normal, pt))`. **Crucially, it does not normalize the point vector.** This means its filtering value is actually $|\vec{v}| \cdot |\cos(\theta)|$. Consequently, the threshold becomes *distance-dependent*—a point 2 meters away requires twice the threshold of a point 1 meter away. This is a known mathematical quirk/flaw in PCL.
* **libpointmatcher (`Shadow.cpp`)**: Computes `abs(dot(normal, pt.normalized()))`. This correctly isolates the angular component ($\cos(\theta)$) and uses an angle-based threshold `eps = sin(maxAngle)`, ensuring distance-invariant filtering.

Our custom Open3D implementation in `FilterExplorer.py` follows the mathematically sound approach of `libpointmatcher`, successfully removing flying pixels purely by their geometric angle relative to the sensor origin.

#### How Are Normals Computed? (They Are Not Stored in the File)

The PLY files in this dataset contain only `x`, `y`, `z` per point — there are no `nx`, `ny`, `nz` fields. Normals are **computed on the fly** inside `estimate_normals()` every time the filter runs.

Open3D uses the standard **PCA (Principal Component Analysis) on the local neighbourhood** method. For every point $p_i$, it:

1. **Finds the k nearest neighbours** using a KD-Tree (`knn` parameter, default 30).
2. **Computes the 3×3 covariance matrix** $\mathbf{C}$ of those neighbours' positions after subtracting their centroid $\bar{p}$:

$$\mathbf{C} = \frac{1}{k} \sum_{j=1}^{k} (p_j - \bar{p})(p_j - \bar{p})^\top$$

3. **Finds the eigenvector of the smallest eigenvalue** of $\mathbf{C}$. This is the direction of least spread — perpendicular to the locally fitted plane — and is the surface normal.

4. **Orients the sign** via `orient_normals_towards_camera_location()`, which flips any normal pointing away from the sensor so all normals consistently face the camera.

##### Why PCA Recovers the True Surface Normal

PCA on a set of points finds the axes of maximum spread. For points lying on a locally flat surface patch, the neighbours spread widely *in the plane of the surface* (two large eigenvalues) but hardly at all *perpendicular to it* (one tiny eigenvalue). The eigenvector of the smallest eigenvalue — the direction the surface is "thin" in — is exactly the surface normal:

| Eigenvalue | Eigenvector | Meaning |
|---|---|---|
| $\lambda_1$ (largest) | $\hat{e}_1$ | Primary in-plane direction (e.g., branch axis) |
| $\lambda_2$ (middle) | $\hat{e}_2$ | Secondary in-plane direction |
| $\lambda_3$ (smallest) | $\hat{e}_3$ | **Surface normal** — direction of minimum spread |

This is identical to fitting a plane to the neighbourhood by least squares — both methods produce the same normal vector. PCA does not invent the normal; it recovers the geometric surface normal from the statistical structure of the point positions.

##### Why This Breaks Down for Flying Pixels (and Why That Helps Us)

Flying pixels do not lie on any real surface. They are scattered in a wedge/fan shape radiating outward from the camera. Their neighbourhood has spread in the radial (depth) direction and the lateral direction, so the direction of minimum variance ends up pointing roughly **sideways to the camera ray**. Consequently:

- The estimated normal of a **flying pixel cluster** ends up nearly **perpendicular to the viewing ray** → small $|\cos\theta|$ → **removed** by the filter.
- The estimated normal of a **real branch surface** points roughly **back toward the camera** → large $|\cos\theta|$ → **kept** by the filter.

The filter exploits this structural difference in normal orientation to separate artifact from geometry without needing any confidence or intensity channel.

If a flying pixel is completely isolated and surrounded by real points, its local covariance will be dominated by the real surface neighbourhood, giving it a "real-looking" normal. Such isolated stray points may survive the shadow filter — this is where a secondary radius outlier removal pass is useful.

### Automatic Near-Field Noise Filtering

ToF sensors frequently capture internal reflections or raw lens noise exactly at or near the camera origin `(0, 0, 0)`. The `FilterExplorer.py` includes an automatic minimum origin distance filter to remove these without touching the branches. 

If the **Min Origin Distance (m) [0 = Auto]** parameter is left at `0.0`, the script dynamically detects the front edge of the branch in every scan:
1. It bins the point cloud into a 1D depth histogram radiating away from the camera.
2. It scans outward looking for the first "dense peak" (the start of the tree).
3. It sets a cutoff distance just in front of that peak, safely wiping out the near-field camera noise.

You can tune the exact behavior of this auto-detection using three exposed UI parameters:
- **Auto-Detect Bin Size (m)**: (Default: `0.05m`). The thickness of each depth slice used for the histogram analysis. `5cm` is highly optimized because it matches the physical thickness of a typical branch. Slices thinner than this spread points too thin to reliably trigger the density threshold, while thicker slices reduce the precision of the final cutoff distance.
- **Auto-Detect Peak Threshold (%)**: (Default: `1.0%`). How dense a depth layer needs to be before it is recognized as the "start of the tree". Camera noise near the origin is extremely sparse, while the physical tree is massively dense. A `1.0%` threshold acts as a robust separator that completely ignores the sparse ghost points but immediately triggers when hitting the solid matter of the tree. You should only need to lower this if scanning objects that are extremely far away or take up almost none of the camera's field of view.
- **Auto-Detect Safety Buffer (m)**: (Default: `0.15m`). The safety distance subtracted from the detected peak. Setting this to `0.15m` ensures the threshold is placed 15cm *in front* of the tree, creating a generous safe zone so that forward-sticking leaves or twigs are not accidentally deleted.

---

## 🔍 7. ReconstructionLabeler.py

A tool for visually reviewing the quality of merged point-cloud reconstructions. We specifically engineered this viewer for long labeling sessions by focusing on ergonomics and eye strain reduction.

### How to run:
```bash
uv run ReconstructionLabeler.py [path/to/dataset]
```
*(Note: You can pass the dataset folder directly as a command-line argument to skip the GUI folder-browse dialog.)*

### Usage Workflow:
1. Select the root dataset folder.
2. For each tree, view the ICP reconstruction (`I`), the TEASER reconstruction (`T`), or overlay both (`Enter`).
   - **Ergonomic Viewing**: The 3D viewer uses a darker, non-red color palette designed specifically to prevent eye strain.
   - **Enhanced Depth Perception**: The viewer renders point clouds with a lightweight, non-intensive shadow effect to make organic branch textures easier to read.
3. Assign Labels: Press `T` (Good), `F` (Bad), or `U` (Unsure).
4. Press `N` to jump to the next unlabeled tree. The dynamic progress bar will instantly update to reflect your labeling status.

### Statistics & Evaluation Metrics (Terminology)

The labeler GUI tracks real-time statistics comparing the TEASER++ results against the ICP results. In these metrics, the baseline **ICP is arbitrarily treated as the "Ground Truth"**. 

*Note: The ICP reconstruction is not a literal, perfect ground truth. However, since it is the standard established baseline for point cloud registration, we evaluate the newer TEASER++ algorithm against it using these universally understood classification terms:*

- **True Positives (TP)**: Both ICP and TEASER produced a Good (True) reconstruction. (TEASER successfully matched the baseline's success).
- **True Negatives (TN)**: Both ICP and TEASER produced a Bad (False) reconstruction. (The tree is likely inherently too difficult or noisy for either algorithm).
- **False Positives (FP)**: ICP was Bad (False), but TEASER was Good (True). *(In a traditional ML context this is a "false alarm," but here it actually highlights cases where TEASER mathematically out-performed the baseline!)*
- **False Negatives (FN)**: ICP was Good (True), but TEASER was Bad (False). (TEASER failed on a tree that the baseline ICP successfully registered).

---

## 📍 8. MarkerExtractor.py

The overarching challenge in robotic tree pruning is **Registration**—the math required to align multiple messy, noisy 3D scans together. Because organic trees don't have perfectly flat walls or sharp corners, traditional alignment algorithms struggle. To solve this, we rely on **Physical Spherical Markers**.

Before scanning a tree, physical spherical markers are hung on the branches. These act as our undeniable "ground truth." 

`MarkerExtractor.py` scans the raw Point Clouds to find these physical spherical markers. It uses an advanced Iterative Closest Point (ICP) algorithm to snap a perfect 3D CAD model (`helios2DepthMarker.stl`) onto the scan, revealing the exact sub-millimeter `(x, y, z)` center of the sphere in the real world. If an algorithm correctly aligns the branches, the centers of the markers in Scan A will perfectly overlap the markers in Scan B. 

---

## ⚙️ 9. TeaserPipeline.py

We use an advanced algorithm called **TEASER++** to align the trees. But TEASER++ requires 6 complex mathematical parameters (like `noise_bound` and `cbar2`) to work correctly. Instead of guessing these numbers, we use **Optuna** (a machine learning hyperparameter tuner) to automatically find the perfect parameters.

`TeaserPipeline.py` fully orchestrates this process and internally includes two crucial components:

- **`TeaserOptimizer.py`**: Handles the optimization phase where Optuna tries hundreds of different parameters, minimizing the Euclidean distance (error) between the physical markers.
- **`TeaserEvaluator.py`**: Validates the best parameters on a held-out set to ensure they didn't overfit, and then tests the final parameters on a completely blind test set. It also pits our optimized TEASER++ directly against the standard "RANSAC + ICP" baseline to prove our method is mathematically superior.

### How to Run the Pipeline
Ensure your virtual environment is active (we use `uv`). 

```bash
uv run TeaserPipeline.py \
  --base-dir Archive_Filtered/helios/B \
  --target Filtered__noGrass/marker_captures \
  --n-trials 200 \
  --n-jobs 4
```

**Parameters:**
- `--base-dir`: The root folder containing your tree captures.
- `--target`: The specific subfolder inside each tree where the captures are stored.
- `--n-trials`: How many parameter combinations to try (200 is standard for a full overnight run).
- `--n-jobs`: How many trees to evaluate at the exact same time (4 is a safe default to prevent RAM crashes).
- `--archive`: *(Optional)* Add this flag if you want to copy the training data into your final results folder.

### How to Run Training Overnight (Crucial!)
If you run the script normally and log out of your laptop, Linux (`systemd`) will forcefully kill the process. To prevent this, you must run your overnight jobs inside an immortal terminal called **`tmux`**.

1. Create a persistent terminal session: `tmux new -s overnight_opt`
2. Run your pipeline command.
3. **Detach safely**: Press `Ctrl+B`, let go, and then press `D`. You can now safely close your laptop!
4. **Return tomorrow**: When you log back in, type: `tmux attach -t overnight_opt`

While running, you can monitor progress online:
```bash
uv run optuna-dashboard sqlite:///results/teaser_opt.db --host 0.0.0.0 --port 8080
```

### Visual Debugging
If you want to actually *see* the math working, you can use the custom visualization script we built: `visualize_marker_error.py`. This script loads two raw point clouds, uses TEASER++ to align them, and draws the exact Euclidean Error distance so you can see how far off the algorithm was.
- 🔵 **Blue Tree**: The Target tree (this never moves).
- 🟡 **Yellow Tree**: The Source tree *after* TEASER++ rotated and shifted it.
- 🟢 **Green Ball**: The true ground-truth location of the physical marker.
- 🔴 **Red Ball**: Where TEASER++ guessed the marker should be.

### Auxiliary Tool: archive_training_data.py

This script is a data backup utility. During the TEASER++ hyperparameter optimization process, a JSON file is generated (`teaser_best_params_split.json`) that permanently assigns specific trees to train, validation, or test sets. 

This script reads that JSON, extracts the paths for all the trees used specifically in the **training set**, and copies their raw files into a dedicated `train_data_archive` folder. This is extremely useful if you want to bundle, preserve, or share the exact point clouds that the optimization algorithm was trained on without copying the entire massive dataset.

### Auxiliary Tool: compare_baseline.py

This script mathematically compares your newly optimized TEASER++ results against your original, unoptimized baseline. 

It takes an old baseline CSV file (e.g., `AboutTEASER_and_ICP__perTree_Voxel002_After.csv`), parses the historical metrics (like fitness and RMSE), and compares them side-by-side with a newly generated evaluation CSV (`final_evaluation.csv`). This allows you to explicitly quantify how much the Optuna hyperparameter tuning improved the registration performance over the stock parameters.

---

## 🔗 10. createOnePCDfromMultiplePLYs_Helios_Teaser.py

This script is responsible for merging multiple overlapping Helios Time-of-Flight (ToF) camera `.ply` captures into a single, complete tree point cloud. 

Unlike older pipelines, this script reads `.ply` files directly without needing depth-image conversion. It automatically discovers all captures for a given tree, extracts FPFH features, and runs a robust two-step registration process:
1. **TEASER++ Registration**: Uses the optimized parameters (from `teaser_best_params.json`) to perform a fast, robust global alignment.
2. **ICP Refinement (Iterative Closest Point)**: Fine-tunes the local alignment for sub-millimeter precision.

It progressively accumulates all scans into a single, highly detailed 3D model and saves both the TEASER++ and ICP merged point clouds into the `reconstruction_Voxel002` or `reconstruction` folder. Additionally, this script generates detailed metric CSV files (e.g., `AboutTEASER_and_ICP__perTree_Voxel002_After.csv` and `AboutTEASER_and_ICP__perTree_Voxel002_Before.csv`) that log the frame-by-frame registration performance metrics (such as fitness, RMSE, and transformation matrices) for both algorithms.

---

## 🛡️ 11. ArchiveValidator.py

A comprehensive Command Line Interface (CLI) tool designed to validate the integrity of your dataset, annotations, and processing pipelines. As the dataset scales, this tool ensures nothing gets lost or mislabeled.

### Features:
- **Directory Comparison (`--dir1`, `--dir2`)**: Compares two directories to ensure files were correctly copied or filtered, highlighting any missing or extra files.
- **Validate Scene Labels (`--check-scene`)**: Cross-references the `scene_labels.json` against the actual `.ply` files on disk to find missing or unlabeled files.
- **Validate Reconstruction Labels (`--check-recon`)**: Cross-references `reconstruction_labels.json` with the generated merged `.ply` outputs to ensure everything matches.
- **Progress Tracking (`--check-progress`)**: Scans the entire dataset to identify any trees that have raw input captures but are missing their final TEASER/ICP reconstruction outputs.

---

## ✅ 12. What's Been Done

Significant progress has been made on the data preprocessing and preparation side of the pipeline:

1. **Scene Labeling Completed**: The scene labeling of all the data has been fully completed. Every scan has been properly categorized and reviewed using the scene labeler tool, with the results persistently stored in `scene_labels.json` at the dataset root.
2. **Artifact Removal & Filtering Verified**: The preprocessing we did to remove artifacts (such as flying pixels and shadow points) in `FilterExplorer.py` has been successfully implemented. It works exactly as intended and has been thoroughly tested on the labeled datasets to produce high-fidelity filtered point clouds.
3. **Reconstruction Labeling (Partially Completed)**: Reconstruction labeling has been started and the labels are stored in `reconstruction_labels.json` at the dataset root. However, this process was paused mid-way. We discovered that while TEASER significantly outperformed ICP on the "after-prune" captures, it actually performed worse on the initial "before-prune" captures. Labeling was therefore suspended so we could focus on improving TEASER's robustness across all capture types.
4. **Metrics Generation (CSV Files)**: During the point cloud merging process, `createOnePCDfromMultiplePLYs_Helios_Teaser.py` was used to generate detailed performance metrics for every individual frame registration. These frame-by-frame results are saved as CSV files (e.g., `AboutTEASER_and_ICP__perTree_Voxel002_After.csv` and `AboutTEASER_and_ICP__perTree_Voxel002_Before.csv`) in the dataset archive.
---

## 🛠️ 13. TODO: Marker Extractor Issues & Next Steps

We are currently facing significant challenges with the **MarkerExtractor** (`MarkerExtractor.py`), which is responsible for detecting the 6D pose of physical fiducial markers (3D QR boards) to serve as ground-truth for registration optimization and defining an error function.

### Algorithms Attempted So Far:
1. **Multi-Start ICP (Template Matching)**: Attempts to geometrically align an STL template of the marker using structural features (square and L-shaped bumps).
2. **FPFH + RANSAC**: Uses Fast Point Feature Histograms for global feature matching.
3. **FGR (Fast Global Registration)**: A deterministic alternative to RANSAC for global feature matching.
4. **PCA (Oriented Bounding Box)**: Uses Principal Component Analysis to find the dominant planar orientation.

### Current Problems & Challenges:
- **Structural Ambiguity & Symmetries**: The square shape of the board introduces a 4-way rotational ambiguity. We attempted to use the physical bumps and gravity-alignment to resolve this, but the algorithms still struggle to consistently lock the correct orientation.
- **Physical Noise & Bark Interference**: The marker is attached to a tree trunk. It is extremely difficult to isolate the pure flat board face without accidentally including the tree bark or the battery pack mounted on the back.
- **ICP Sliding & Flipping**: When running ICP, the template often slides along the flat board face or erroneously rotates 90-degrees to align with the battery pack instead of the front bumps.
- **Consistency**: None of the current algorithms can robustly and consistently extract the exact 6D pose across all environmental scans. If the ground-truth poses are incorrect or flipped, it ruins the Bayesian hyperparameter optimization.

### Solutions Attempted (To No Avail):
- **Gravity-Aligned Deterministic Initialization**: We tried building a canonical orientation from scratch by mathematically aligning the STL's Y-axis against gravity, and then applying a hard-coded 90-degree structural roll to force the physical bumps (Square in Upper-Left, L-bump in Lower-Right) into the correct quadrant to resolve the 4-way ambiguity.
- **RANSAC Plane Segmentation**: We attempted to strip the bark by running a strict RANSAC plane fit to grab *only* the flat board face.
- **Normal Projection Cropping**: We projected the cluster points onto the plane normal to crop out exactly a 6cm thick slice (the board) to completely discard the tree trunk and battery pack in the rear.
- **Front-Sliced ICP**: We physically sliced the battery pack off the back of the STL template before running ICP so the algorithm wouldn't be tempted to rotate the board 90-degrees to align with the massive battery bulge.
- **Point-to-Point Locking**: We enforced strict Point-to-Point ICP (instead of Point-to-Plane) on the entire cluster to try and lock the physical bumps geometrically into place to prevent sliding.

### Goal:
**We must find or develop a new algorithm or heuristic that can consistently, robustly, and accurately extract the 6D pose of these physical markers from raw point clouds, completely resolving the ambiguities.**

---

## 14. Related Work

Based on the dataset annotation workflow from:
> *"3BOT: A Dataset for Robotic Pruning of Trees"* — Sensors, 2025
