"""
clusterPly.py — Standalone Batch DBSCAN Clustering for PLY Files
=================================================================
Scans a folder for all .ply files, runs DBSCAN clustering on each,
and saves the resulting labels alongside each file as a .npz companion.

Usage
-----
    uv run clusterPly.py /path/to/ply_folder

Output
------
For each  <folder>/<stem>.ply  a companion file is created:
    <folder>/<stem>_clusters.npz

The .npz contains:
    labels     : int32 array, shape (N,)   — DBSCAN label per point (-1 = noise)
    n_clusters : int scalar                — number of real clusters (noise excluded)
    eps        : float scalar              — DBSCAN eps used
    min_samples: int scalar                — DBSCAN min_samples used

Defaults
--------
    eps         = 0.02  (metres)
    min_samples = 10
"""

import sys
import os
import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN

# ---------------------------------------------------------------------------
# Defaults (no CLI parameters — edit here if needed)
# ---------------------------------------------------------------------------
DBSCAN_EPS         = 0.02
DBSCAN_MIN_SAMPLES = 10


def cluster_ply_file(ply_path: str, eps: float, min_samples: int) -> str:
    """
    Load a PLY, run DBSCAN, save labels to a companion .npz file.
    Returns the path of the written .npz file.
    """
    print(f"  Loading  {os.path.basename(ply_path)} …", end=" ", flush=True)
    pcd = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(pcd.points)
    n_pts = len(points)
    print(f"{n_pts:,} points")

    print(f"  Clustering (eps={eps}, min_samples={min_samples}) …", end=" ", flush=True)
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(points)
    labels = db.labels_.astype(np.int32)
    n_clusters = int(len(set(labels) - {-1}))
    n_noise    = int(np.sum(labels == -1))
    print(f"Done — {n_clusters} clusters, {n_noise:,} noise points")

    stem     = os.path.splitext(ply_path)[0]
    npz_path = stem + "_clusters.npz"
    np.savez_compressed(
        npz_path,
        labels      = labels,
        n_clusters  = np.int32(n_clusters),
        eps         = np.float64(eps),
        min_samples = np.int32(min_samples),
    )
    print(f"  Saved  → {os.path.basename(npz_path)}\n")
    return npz_path


def main():
    if len(sys.argv) < 2:
        print("Usage:  uv run clusterPly.py  <folder>")
        print("        uv run clusterPly.py  <single_file.ply>")
        sys.exit(1)

    target = sys.argv[1]

    if os.path.isfile(target) and target.lower().endswith(".ply"):
        ply_files = [target]
    elif os.path.isdir(target):
        ply_files = sorted(
            os.path.join(target, f)
            for f in os.listdir(target)
            if f.lower().endswith(".ply")
        )
        if not ply_files:
            print(f"[Error] No .ply files found in: {target}")
            sys.exit(1)
    else:
        print(f"[Error] Not a .ply file or directory: {target}")
        sys.exit(1)

    print(f"[clusterPly] Found {len(ply_files)} PLY file(s) to process.\n")

    for i, path in enumerate(ply_files, start=1):
        print(f"[{i}/{len(ply_files)}] {os.path.basename(path)}")
        try:
            cluster_ply_file(path, DBSCAN_EPS, DBSCAN_MIN_SAMPLES)
        except Exception as exc:
            print(f"  [ERROR] {exc}\n")

    print("[clusterPly] All done.")


if __name__ == "__main__":
    main()
