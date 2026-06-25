"""
final_evaluation.py
--------------------
Compare three registration methods on REGULAR (marker-free) captures:

  1. Optimized TEASER++  — parameters from scratch/teaser_best_params.json
  2. Stock TEASER++       — paper defaults (noise_bound=0.02, others default)
  3. ICP                  — RANSAC global init + ICP refinement (5-run best)

Since marker-free captures have no geometric ground truth, comparison is relative:
  - Fitness (inlier ratio)
  - Inlier RMSE
  - Correspondence set size
  - Registration time
  - Success rate (fitness > threshold)

A visual summary CSV and per-tree results are saved.

Usage:
    cd /path/to/PointCloudBranchPruneAnnotator

    # Evaluate on After (A) split
    .venv/bin/python scratch/final_evaluation.py \\
        --base-dir Archive_Filtered/helios/A \\
        --params-json scratch/teaser_best_params.json \\
        --n-trees 50 \\
        --out-csv scratch/final_evaluation_A.csv

    # Evaluate on Before (B) split
    .venv/bin/python scratch/final_evaluation.py \\
        --base-dir Archive_Filtered/helios/B \\
        --params-json scratch/teaser_best_params.json \\
        --out-csv scratch/final_evaluation_B.csv
"""

import argparse
import copy
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from timeit import default_timer as timer
from typing import Optional

import numpy as np
import open3d as o3d
import teaserpp_python

# Add root to path so we can import TeaserOptimizer
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from TeaserOptimizer import preprocess_point_cloud, find_correspondences, run_teaser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)


# ─── Paper / stock TEASER++ defaults ─────────────────────────────────────────
PAPER_DEFAULTS = {
    "noise_bound":             0.02,
    "cbar2":                   1.0,
    "rotation_gnc_factor":     1.4,
    "rotation_max_iterations": 100,
    "rotation_cost_threshold": 1e-12,
    "voxel_size":              0.02,
}

SUCCESS_FITNESS_THRESHOLD = 0.30   # fitness > this → "successful" registration


# ─── ICP (RANSAC + refinement) ───────────────────────────────────────────────

def run_icp(
    src_pcd: o3d.geometry.PointCloud,
    tgt_pcd: o3d.geometry.PointCloud,
    src_fpfh,
    tgt_fpfh,
    voxel_size: float,
    n_ransac_runs: int = 5,
) -> tuple[np.ndarray, float]:
    """Run RANSAC global + ICP refinement, returning (best_T, elapsed_sec)."""
    dist_thresh = voxel_size * 10
    best_T      = np.eye(4)
    best_corr   = -1
    best_rmse   = np.inf
    total_time  = 0.0

    src_pcd.estimate_normals()
    tgt_pcd.estimate_normals()

    for _ in range(n_ransac_runs):
        t0 = timer()
        r_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_pcd, tgt_pcd, src_fpfh, tgt_fpfh, True, dist_thresh,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            3,
            [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_thresh),
            ],
            o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
        )
        r_icp = o3d.pipelines.registration.registration_icp(
            src_pcd, tgt_pcd, dist_thresh, r_ransac.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=5000),
        )
        elapsed = timer() - t0
        total_time += elapsed

        n_corr = len(r_icp.correspondence_set)
        if n_corr > best_corr:
            best_corr  = n_corr
            best_T     = r_icp.transformation
            best_rmse  = r_icp.inlier_rmse

    return best_T, total_time


# ─── Single-pair evaluation ───────────────────────────────────────────────────

def eval_pair(
    src_ply: str,
    tgt_ply: str,
    params_opt: dict,
    params_stock: dict,
) -> dict:
    """Evaluate all three methods on one source→target pair."""
    v_opt   = params_opt["voxel_size"]
    v_stock = params_stock["voxel_size"]
    thresh  = max(v_opt, v_stock)  # evaluation threshold

    src_pcd = o3d.io.read_point_cloud(src_ply)
    tgt_pcd = o3d.io.read_point_cloud(tgt_ply)

    if not src_pcd.has_points() or not tgt_pcd.has_points():
        return {}

    # Preprocess for optimized params
    sd_opt, sf_opt = preprocess_point_cloud(src_pcd, v_opt)
    td_opt, tf_opt = preprocess_point_cloud(tgt_pcd, v_opt)

    # Correspondences for optimized
    sc_opt, tc_opt = find_correspondences(sf_opt, tf_opt)
    if len(sc_opt) < 4:
        return {}
    sp_opt = np.asarray(sd_opt.points)[sc_opt].T
    tp_opt = np.asarray(td_opt.points)[tc_opt].T

    # Preprocess for stock params (may differ in voxel_size)
    if abs(v_stock - v_opt) < 1e-4:
        sd_stock, sf_stock = sd_opt, sf_opt
        td_stock, tf_stock = td_opt, tf_opt
        sc_stock, tc_stock = sc_opt, tc_opt
        sp_stock, tp_stock = sp_opt, tp_opt
    else:
        sd_stock, sf_stock = preprocess_point_cloud(src_pcd, v_stock)
        td_stock, tf_stock = preprocess_point_cloud(tgt_pcd, v_stock)
        sc_stock, tc_stock = find_correspondences(sf_stock, tf_stock)
        if len(sc_stock) < 4:
            return {}
        sp_stock = np.asarray(sd_stock.points)[sc_stock].T
        tp_stock = np.asarray(td_stock.points)[tc_stock].T

    row = {}

    # ── Optimized TEASER++ ──
    t0 = timer()
    T_opt = run_teaser(sp_opt, tp_opt, params_opt)
    row["opt_time"] = timer() - t0
    ev = o3d.pipelines.registration.evaluate_registration(sd_opt, td_opt, thresh, T_opt)
    row["opt_fitness"]    = float(ev.fitness)
    row["opt_rmse"]       = float(ev.inlier_rmse)
    row["opt_corr"]       = len(ev.correspondence_set)
    row["opt_success"]    = int(ev.fitness > SUCCESS_FITNESS_THRESHOLD)

    # ── Stock TEASER++ (paper defaults) ──
    t0 = timer()
    T_stock = run_teaser(sp_stock, tp_stock, params_stock)
    row["stock_time"] = timer() - t0
    ev = o3d.pipelines.registration.evaluate_registration(sd_stock, td_stock, thresh, T_stock)
    row["stock_fitness"] = float(ev.fitness)
    row["stock_rmse"]    = float(ev.inlier_rmse)
    row["stock_corr"]    = len(ev.correspondence_set)
    row["stock_success"] = int(ev.fitness > SUCCESS_FITNESS_THRESHOLD)

    # ── ICP ──
    T_icp, icp_time = run_icp(sd_opt, td_opt, sf_opt, tf_opt, v_opt)
    row["icp_time"] = icp_time
    ev = o3d.pipelines.registration.evaluate_registration(sd_opt, td_opt, thresh, T_icp)
    row["icp_fitness"] = float(ev.fitness)
    row["icp_rmse"]    = float(ev.inlier_rmse)
    row["icp_corr"]    = len(ev.correspondence_set)
    row["icp_success"] = int(ev.fitness > SUCCESS_FITNESS_THRESHOLD)

    return row


def discover_regular_trees(base_dir: str, split_json: Optional[str] = None, split_type: str = "test") -> list[str]:
    """
    Find all 'captures' directories (marker-free) under base_dir.
    If split_json is provided, only use the trees from the specified split
    (e.g., 'val' or 'test').
    """
    if split_json and os.path.exists(split_json):
        with open(split_json) as f:
            split = json.load(f)
        # Convert marker_captures paths → captures paths
        tree_roots = set(
            Path(p).parents[1]  # two levels up from marker_captures
            for p in split.get(split_type, [])
        )
        found = []
        for tree_root in tree_roots:
            cap_dir = tree_root / "captures"
            if cap_dir.is_dir():
                plys = [f for f in os.listdir(cap_dir) if f.lower().endswith(".ply")
                        and os.path.isfile(cap_dir / f)]
                if len(plys) >= 2:
                    found.append(str(cap_dir))
        found.sort()
        return found

    # Fallback: discover all captures directories
    found = []
    for root, dirs, _ in os.walk(base_dir):
        if os.path.basename(root) == "captures":
            plys = [f for f in os.listdir(root)
                    if f.lower().endswith(".ply") and os.path.isfile(os.path.join(root, f))]
            if len(plys) >= 2:
                found.append(root)
    found.sort()
    return found


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Final evaluation: optimized TEASER++ vs stock TEASER++ vs ICP on regular captures."
    )
    parser.add_argument(
        "--base-dir", type=str, required=True,
        help="Base directory (e.g. Archive_Filtered/helios/A)"
    )
    parser.add_argument(
        "--params-json", type=str, default="scratch/teaser_best_params.json",
        help="JSON with best optimized parameters (from teaser_optimizer.py)"
    )
    parser.add_argument(
        "--split-json", type=str, default=None,
        help="Dataset split JSON (from optimizer) to restrict evaluation"
    )
    parser.add_argument(
        "--split-type", type=str, default="test", choices=["train", "val", "test"],
        help="Which split to evaluate on from the JSON (default: test)"
    )
    parser.add_argument(
        "--n-trees", type=int, default=-1,
        help="Max trees to evaluate (default: -1 = all)"
    )
    parser.add_argument(
        "--out-csv", type=str, default="scratch/final_evaluation.csv",
        help="Output CSV file"
    )
    parser.add_argument(
        "--out-summary", type=str, default="scratch/final_evaluation_summary.json",
        help="Output summary JSON"
    )
    args = parser.parse_args()

    # ── Load optimized params
    if not os.path.exists(args.params_json):
        log.error(f"Params JSON not found: {args.params_json}. Run teaser_optimizer.py first.")
        sys.exit(1)

    with open(args.params_json) as f:
        params_data = json.load(f)
    params_opt = params_data.get("best_params", params_data)
    log.info(f"Loaded optimized params: {params_opt}")

    # ── Discover trees
    split_json = args.split_json or (
        os.path.splitext(args.params_json)[0] + "_split.json"
    )
    trees = discover_regular_trees(
        args.base_dir, 
        split_json if os.path.exists(split_json) else None,
        args.split_type
    )

    if args.n_trees > 0:
        trees = trees[:args.n_trees]
    log.info(f"Found {len(trees)} regular-capture trees to evaluate")

    if not trees:
        log.error("No regular-capture trees found. Check --base-dir.")
        sys.exit(1)

    # ── Run evaluation
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    csv_fields = [
        "tree", "capture_pair",
        "opt_fitness",   "opt_rmse",   "opt_corr",   "opt_time",   "opt_success",
        "stock_fitness", "stock_rmse", "stock_corr", "stock_time", "stock_success",
        "icp_fitness",   "icp_rmse",   "icp_corr",   "icp_time",   "icp_success",
    ]

    # Accumulators for summary statistics
    agg = {k: [] for k in [
        "opt_fitness", "opt_rmse", "opt_time", "opt_success",
        "stock_fitness", "stock_rmse", "stock_time", "stock_success",
        "icp_fitness", "icp_rmse", "icp_time", "icp_success",
    ]}

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        log.info(f"Evaluating {len(trees)} trees for {args.split_type} split ...")

        for idx, tree_dir in enumerate(trees):
            tree_name = Path(tree_dir).parents[1].name
            log.info(f"  [{idx+1}/{len(trees)}] Evaluating {tree_name} ...")
            ply_files = sorted(
                fn for fn in os.listdir(tree_dir)
                if fn.lower().endswith(".ply") and os.path.isfile(os.path.join(tree_dir, fn))
            )

            if len(ply_files) < 2:
                continue

            tree_rows = []
            for k in range(len(ply_files) - 1):
                src_ply = os.path.join(tree_dir, ply_files[k + 1])
                tgt_ply = os.path.join(tree_dir, ply_files[k])

                row = eval_pair(src_ply, tgt_ply, params_opt, PAPER_DEFAULTS)
                if not row:
                    continue

                row["tree"]         = tree_name
                row["capture_pair"] = f"{ply_files[k]}→{ply_files[k+1]}"
                writer.writerow({k: row.get(k, "") for k in csv_fields})

                for key in agg:
                    if key in row:
                        agg[key].append(row[key])

                tree_rows.append(row)
                log.info(
                    f"  {tree_name} pair {k}: "
                    f"opt={row['opt_fitness']:.3f}/{row['opt_rmse']*100:.2f}cm  "
                    f"stock={row['stock_fitness']:.3f}/{row['stock_rmse']*100:.2f}cm  "
                    f"icp={row['icp_fitness']:.3f}/{row['icp_rmse']*100:.2f}cm"
                )

    # ── Summary statistics
    def mean_safe(lst):
        return float(np.mean(lst)) if lst else None

    summary = {
        "n_trees":         len(trees),
        "n_pairs":         len(agg["opt_fitness"]),
        "optimized_teaser": {
            "mean_fitness":  mean_safe(agg["opt_fitness"]),
            "mean_rmse_cm":  mean_safe([r * 100 for r in agg["opt_rmse"]]),
            "mean_time_s":   mean_safe(agg["opt_time"]),
            "success_rate":  mean_safe(agg["opt_success"]),
        },
        "stock_teaser": {
            "mean_fitness":  mean_safe(agg["stock_fitness"]),
            "mean_rmse_cm":  mean_safe([r * 100 for r in agg["stock_rmse"]]),
            "mean_time_s":   mean_safe(agg["stock_time"]),
            "success_rate":  mean_safe(agg["stock_success"]),
        },
        "icp": {
            "mean_fitness":  mean_safe(agg["icp_fitness"]),
            "mean_rmse_cm":  mean_safe([r * 100 for r in agg["icp_rmse"]]),
            "mean_time_s":   mean_safe(agg["icp_time"]),
            "success_rate":  mean_safe(agg["icp_success"]),
        },
        "optimized_params": params_opt,
        "stock_params":     PAPER_DEFAULTS,
    }

    with open(args.out_summary, "w") as f:
        json.dump(summary, f, indent=2)

    # ── Print summary table
    log.info("\n" + "=" * 70)
    log.info("FINAL EVALUATION SUMMARY")
    log.info("=" * 70)
    log.info(f"{'Method':<20} {'Fitness':>10} {'RMSE(cm)':>10} {'Success%':>10} {'Time(s)':>10}")
    log.info("-" * 70)
    for method_key, label in [("optimized_teaser", "Optimized TEASER++"),
                               ("stock_teaser",     "Stock TEASER++"),
                               ("icp",              "ICP")]:
        m = summary[method_key]
        log.info(
            f"{label:<20} "
            f"{m['mean_fitness'] or 0:>10.3f} "
            f"{m['mean_rmse_cm'] or 0:>10.2f} "
            f"{(m['success_rate'] or 0)*100:>9.1f}% "
            f"{m['mean_time_s'] or 0:>10.3f}"
        )
    log.info("=" * 70)
    log.info(f"Results saved → {args.out_csv}")
    log.info(f"Summary  saved → {args.out_summary}")


if __name__ == "__main__":
    main()
