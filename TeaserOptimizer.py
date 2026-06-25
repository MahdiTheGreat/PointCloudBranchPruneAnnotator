"""
teaser_optimizer.py
--------------------
Optimize TEASER++ hyperparameters using physical fiducial markers as ground truth.

The optimization uses Optuna (Bayesian TPE search) to find the parameter set that
minimises the marker registration error on a held-out validation set of trees.

Dataset split (by tree):
    70% → TRAIN  (objective function calls during Optuna trials)
    10% → VAL    (reported per trial for early-stopping / best selection)
    20% → TEST   (single evaluation after search, never touched during training)

Marker-based error (ground truth):
    After TEASER++ registers capture[k+1] onto capture[k], we apply the same
    transformation to the marker centroids detected in capture[k+1] and measure
    the mean Euclidean distance to markers detected in capture[k] (target frame).
    A perfectly aligned registration → error ≈ 0.

Usage:
    cd /path/to/PointCloudBranchPruneAnnotator
    .venv/bin/python scratch/teaser_optimizer.py \\
        --base-dir Archive_Filtered/helios/A \\
        --n-trials 200 \\
        --n-jobs 1 \\
        --out-json scratch/teaser_best_params.json

    # Quick dry-run (5 trials)
    .venv/bin/python scratch/teaser_optimizer.py \\
        --base-dir Archive_Filtered/helios/A \\
        --n-trials 5 \\
        --out-json scratch/teaser_best_params_dryrun.json
"""

import argparse
import copy
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import open3d as o3d
import optuna
import teaserpp_python
from timeit import default_timer as timer

# Suppress verbose optuna / open3d logs
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

# Add root to path so we can import MarkerExtractor (though it's in the same dir now)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from MarkerExtractor import extract_marker_centroids, marker_registration_error

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─── FPFH / TEASER helpers ───────────────────────────────────────────────────

def preprocess_point_cloud(pcd: o3d.geometry.PointCloud, voxel_size: float):
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    )
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100),
    )
    return pcd_down, pcd_fpfh


def find_correspondences(src_fpfh, tgt_fpfh):
    src_feats = np.asarray(src_fpfh.data).T
    tgt_feats = np.asarray(tgt_fpfh.data).T
    tree = o3d.geometry.KDTreeFlann()
    tree.set_matrix_data(tgt_feats.T)
    src_corr, tgt_corr = [], []
    for i, feat in enumerate(src_feats):
        [_, idx, _] = tree.search_knn_vector_xd(feat, 1)
        if idx:
            src_corr.append(i)
            tgt_corr.append(idx[0])
    return np.array(src_corr), np.array(tgt_corr)


def run_teaser(src_pts: np.ndarray, tgt_pts: np.ndarray, params: dict) -> np.ndarray:
    """Run TEASER++ and return the 4x4 transformation matrix."""
    p = teaserpp_python.RobustRegistrationSolver.Params()
    p.noise_bound             = params["noise_bound"]
    p.cbar2                   = params["cbar2"]
    p.estimate_scaling        = False
    p.rotation_estimation_algorithm = (
        teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    )
    p.rotation_gnc_factor     = params["rotation_gnc_factor"]
    p.rotation_max_iterations = params["rotation_max_iterations"]
    p.rotation_cost_threshold = params["rotation_cost_threshold"]

    solver = teaserpp_python.RobustRegistrationSolver(p)
    solver.solve(src_pts, tgt_pts)
    sol = solver.getSolution()
    T = np.eye(4)
    T[:3, :3] = sol.rotation
    T[:3, 3]  = sol.translation
    return T


def evaluate_registration_pair(
    src_ply: str,
    tgt_ply: str,
    params: dict,
    marker_params: Optional[dict] = None,
) -> dict:
    """
    Register src onto tgt using TEASER++ with given params.

    Returns a dict with:
        'marker_error'   : float  (metres; np.inf if no markers matched)
        'teaser_fitness' : float  (open3d inlier ratio)
        'teaser_rmse'    : float  (open3d inlier RMSE)
        'teaser_time'    : float  (seconds for TEASER++ solve)
        'n_markers_src'  : int
        'n_markers_tgt'  : int
        'n_matched_markers': int
    """
    voxel_size = params["voxel_size"]

    src_pcd = o3d.io.read_point_cloud(src_ply)
    tgt_pcd = o3d.io.read_point_cloud(tgt_ply)

    if not src_pcd.has_points() or not tgt_pcd.has_points():
        return {"marker_error": np.inf, "teaser_fitness": 0.0, "teaser_rmse": np.inf}

    # Extract markers BEFORE downsampling (full resolution)
    src_centroids = extract_marker_centroids(src_ply, params=marker_params)
    tgt_centroids = extract_marker_centroids(tgt_ply, params=marker_params)

    # FPFH preprocessing
    src_down, src_fpfh = preprocess_point_cloud(src_pcd, voxel_size)
    tgt_down, tgt_fpfh = preprocess_point_cloud(tgt_pcd, voxel_size)

    # Correspondences
    sc, tc = find_correspondences(src_fpfh, tgt_fpfh)
    if len(sc) < 4:
        return {"marker_error": np.inf, "teaser_fitness": 0.0, "teaser_rmse": np.inf}

    src_pts = np.asarray(src_down.points)[sc].T   # (3, N)
    tgt_pts = np.asarray(tgt_down.points)[tc].T

    # TEASER++ registration
    t0 = timer()
    T = run_teaser(src_pts, tgt_pts, params)
    teaser_time = timer() - t0

    # Open3D registration quality
    eval_res = o3d.pipelines.registration.evaluate_registration(
        src_down, tgt_down, voxel_size, T
    )

    # Marker-based error (our ground truth)
    m_error = marker_registration_error(T, src_centroids, tgt_centroids)

    return {
        "marker_error":      m_error,
        "teaser_fitness":    float(eval_res.fitness),
        "teaser_rmse":       float(eval_res.inlier_rmse),
        "teaser_time":       teaser_time,
        "n_markers_src":     len(src_centroids),
        "n_markers_tgt":     len(tgt_centroids),
        "n_matched_markers": 0 if np.isinf(m_error) else 1,
    }


def evaluate_tree(
    tree_capture_dir: str,
    params: dict,
    marker_params: Optional[dict] = None,
) -> float:
    """
    Evaluate TEASER++ on all sequential registration pairs in one tree.
    Returns mean marker error across pairs (np.inf if no valid pairs).
    """
    ply_files = sorted(
        f for f in os.listdir(tree_capture_dir)
        if f.lower().endswith(".ply") and not os.path.isdir(
            os.path.join(tree_capture_dir, f)
        )
    )
    if len(ply_files) < 2:
        return np.inf

    pair_errors = []
    for k in range(len(ply_files) - 1):
        src_ply = os.path.join(tree_capture_dir, ply_files[k + 1])
        tgt_ply = os.path.join(tree_capture_dir, ply_files[k])
        result = evaluate_registration_pair(src_ply, tgt_ply, params, marker_params)
        if not np.isinf(result["marker_error"]) and result["marker_error"] > 0:
            pair_errors.append(result["marker_error"])

    if not pair_errors:
        return np.inf
    return float(np.mean(pair_errors))


# ─── Dataset builder ─────────────────────────────────────────────────────────

def discover_marker_trees(base_dir: str, target: str) -> list[str]:
    """
    Find all target directories under base_dir.
    Returns list of paths.
    """
    found = []
    # Normalize target to ensure proper path matching
    normalized_target = os.path.normpath(target)
    for root, dirs, _ in os.walk(base_dir):
        if root.endswith(normalized_target):
            # Check it has at least 2 PLY files
            plys = [f for f in os.listdir(root) if f.lower().endswith(".ply")
                    and os.path.isfile(os.path.join(root, f))]
            if len(plys) >= 2:
                found.append(root)
    found.sort()
    return found


def split_dataset(
    trees: list[str],
    train_ratio: float = 0.70,
    val_ratio: float   = 0.10,
    seed: int = 42,
) -> tuple[list, list, list]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(trees))
    n_train = int(len(trees) * train_ratio)
    n_val   = int(len(trees) * val_ratio)
    return (
        [trees[i] for i in idx[:n_train]],
        [trees[i] for i in idx[n_train:n_train + n_val]],
        [trees[i] for i in idx[n_train + n_val:]],
    )


# ─── Optuna objective ────────────────────────────────────────────────────────

class TeaserObjective:
    def __init__(
        self,
        train_trees: list[str],
        val_trees:   list[str],
        marker_params: Optional[dict] = None,
        max_trees_per_trial: int = 30,
        seed: int = 42,
    ):
        self.train_trees         = train_trees
        self.val_trees           = val_trees
        self.marker_params       = marker_params
        self.max_trees_per_trial = max_trees_per_trial
        self.rng                 = np.random.default_rng(seed)

    def __call__(self, trial: optuna.Trial) -> float:
        params = {
            "noise_bound":              trial.suggest_float("noise_bound",              0.005, 0.10,   log=True),
            "cbar2":                    trial.suggest_float("cbar2",                    0.5,   4.0),
            "rotation_gnc_factor":      trial.suggest_float("rotation_gnc_factor",      1.1,   2.0),
            "rotation_max_iterations":  trial.suggest_int(  "rotation_max_iterations",  50,    300),
            "rotation_cost_threshold":  trial.suggest_float("rotation_cost_threshold",  1e-14, 1e-10, log=True),
            "voxel_size":               trial.suggest_float("voxel_size",               0.010, 0.050),
        }

        # Sub-sample train trees to keep each trial fast
        n = min(self.max_trees_per_trial, len(self.train_trees))
        sampled = self.rng.choice(len(self.train_trees), size=n, replace=False)
        train_sample = [self.train_trees[i] for i in sampled]

        errors = []
        for idx, tree_dir in enumerate(train_sample):
            # Print a clean progress update for each tree to avoid tqdm breaking from C++ logs
            log.info(f"    [Trial {trial.number:4d}] Evaluating tree {idx+1}/{n}...")
            err = evaluate_tree(tree_dir, params, self.marker_params)
            if not np.isinf(err):
                errors.append(err)

        train_error = float(np.mean(errors)) if errors else np.inf

        # Report intermediate value for pruner
        trial.report(train_error, step=0)
        if trial.should_prune():
            raise optuna.TrialPruned()

        log.info(
            f"Trial {trial.number:4d} | "
            f"noise_bound={params['noise_bound']:.4f} cbar2={params['cbar2']:.2f} "
            f"gnc_factor={params['rotation_gnc_factor']:.2f} "
            f"voxel={params['voxel_size']:.3f} | "
            f"train_err={train_error*100:.1f} cm"
        )
        return train_error


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Optimize TEASER++ hyperparameters using marker-based ground truth."
    )
    parser.add_argument(
        "--base-dir", type=str, required=True,
        help="Base directory containing tree_* subfolders (e.g. Archive_Filtered/helios/A)"
    )
    parser.add_argument(
        "--n-trials", type=int, default=200,
        help="Number of Optuna trials (default: 200)"
    )
    parser.add_argument(
        "--n-jobs", type=int, default=1,
        help="Parallel Optuna workers (default: 1; TEASER++ is already multi-threaded)"
    )
    parser.add_argument(
        "--max-trees-per-trial", type=int, default=30,
        help="Number of training trees to sample per trial (default: 30)"
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.70,
        help="Fraction of trees for training (default: 0.70)"
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.10,
        help="Fraction of trees for validation (default: 0.10)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--out-json", type=str, default=None,
        help="Output JSON for best parameters (auto-generated if not provided)"
    )
    parser.add_argument(
        "--study-name", type=str, default="teaser_opt",
        help="Optuna study name"
    )
    parser.add_argument(
        "--storage", type=str, default=None,
        help="Optuna storage URL (auto-generated if not provided)"
    )
    parser.add_argument(
        "--stl-path", type=str, default="helios2DepthMarker.stl",
        help="Path to STL blueprint of the marker (e.g. helios2DepthMarker.stl)"
    )
    parser.add_argument(
        "--target", type=str, default="marker_captures",
        help="Target folder name or relative path containing the captures to optimize on (e.g. marker_captures or Filtered__noGrass/marker_captures)"
    )
    args = parser.parse_args()

    # ── Create unique output directory
    base_out_dir = f"results_trials{args.n_trials}_trees{args.max_trees_per_trial}"
    out_dir = base_out_dir
    counter = 1
    while os.path.exists(out_dir):
        out_dir = f"{base_out_dir}_{counter}"
        counter += 1
    os.makedirs(out_dir)
    log.info(f"Created output directory: {out_dir}")

    # Set default paths if not provided
    if not args.out_json:
        args.out_json = os.path.join(out_dir, "teaser_best_params.json")
    if not args.storage:
        db_path = os.path.join(out_dir, "teaser_opt.db")
        args.storage = f"sqlite:///{db_path}"

    # ── Discover Dataset
    log.info(f"Discovering captures under: {args.base_dir} matching '{args.target}'")
    all_trees = discover_marker_trees(args.base_dir, args.target)
    log.info(f"Found {len(all_trees)} marker-capture trees")

    if len(all_trees) < 10:
        log.error("Too few trees for a meaningful split. Check --base-dir.")
        sys.exit(1)

    train_trees, val_trees, test_trees = split_dataset(
        all_trees, args.train_ratio, args.val_ratio, args.seed
    )
    log.info(
        f"Split: {len(train_trees)} train | {len(val_trees)} val | {len(test_trees)} test"
    )

    # ── Save split for reproducibility
    split_path = os.path.splitext(args.out_json)[0] + "_split.json"
    os.makedirs(os.path.dirname(split_path) or ".", exist_ok=True)
    with open(split_path, "w") as f:
        json.dump({
            "train": train_trees, "val": val_trees, "test": test_trees,
            "seed": args.seed
        }, f, indent=2)
    log.info(f"Saved dataset split → {split_path}")

    # ── Create Optuna study
    storage = args.storage or f"sqlite:///{os.path.splitext(args.out_json)[0]}.db"
    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
        storage=storage,
        load_if_exists=True,
    )

    paper_defaults = {
        "noise_bound":             0.02,
        "cbar2":                   1.0,
        "rotation_gnc_factor":     1.4,
        "rotation_max_iterations": 100,
        "rotation_cost_threshold": 1e-12,
        "voxel_size":              0.02,
    }
    study.enqueue_trial(paper_defaults)

    marker_params = {}
    if args.stl_path:
        marker_params["stl_path"] = args.stl_path

    objective = TeaserObjective(
        train_trees=train_trees,
        val_trees=val_trees,
        max_trees_per_trial=args.max_trees_per_trial,
        marker_params=marker_params,
        seed=args.seed,
    )

    log.info(f"Starting Optuna search: {args.n_trials} trials, {args.n_jobs} job(s)")
    log.info(f"Study stored at: {storage}")
    start = time.time()
    study.optimize(
        objective,
        n_trials=args.n_trials,
        n_jobs=args.n_jobs,
        show_progress_bar=True,
    )
    elapsed = time.time() - start
    log.info(f"Search finished in {elapsed/60:.1f} min")

    # ── Evaluate best params on validation set
    best_params = study.best_params
    log.info(f"\nBest trial #{study.best_trial.number}")
    log.info(f"  Train error : {study.best_value*100:.2f} cm")
    log.info(f"  Parameters  : {best_params}")

    log.info("\nEvaluating best params on validation set …")
    val_errors = []
    for tree_dir in val_trees:
        err = evaluate_tree(tree_dir, best_params)
        if not np.isinf(err):
            val_errors.append(err)
    val_error = float(np.mean(val_errors)) if val_errors else np.inf
    log.info(f"  Val error   : {val_error*100:.2f} cm  ({len(val_errors)}/{len(val_trees)} trees had valid marker pairs)")

    # ── Evaluate on test set (held-out, never used during search)
    log.info("\nEvaluating best params on TEST set (held-out) …")
    test_errors = []
    for tree_dir in test_trees:
        err = evaluate_tree(tree_dir, best_params)
        if not np.isinf(err):
            test_errors.append(err)
    test_error = float(np.mean(test_errors)) if test_errors else np.inf
    log.info(f"  Test error  : {test_error*100:.2f} cm  ({len(test_errors)}/{len(test_trees)} trees)")

    # ── Compare against paper defaults
    log.info("\nEvaluating PAPER DEFAULTS on test set …")
    default_test_errors = []
    for tree_dir in test_trees:
        err = evaluate_tree(tree_dir, paper_defaults)
        if not np.isinf(err):
            default_test_errors.append(err)
    default_test_error = float(np.mean(default_test_errors)) if default_test_errors else np.inf
    log.info(f"  Paper default test error: {default_test_error*100:.2f} cm")
    improvement = (default_test_error - test_error) / (default_test_error + 1e-9) * 100
    log.info(f"  Improvement: {improvement:+.1f}%")

    # ── Save results
    output = {
        "best_params":            best_params,
        "paper_defaults":         paper_defaults,
        "optuna_best_train_error_m": study.best_value,
        "val_error_m":            val_error,
        "test_error_m":           test_error,
        "paper_default_test_error_m": default_test_error,
        "improvement_pct":        improvement,
        "n_trials":               args.n_trials,
        "n_train_trees":          len(train_trees),
        "n_val_trees":            len(val_trees),
        "n_test_trees":           len(test_trees),
        "best_trial_number":      study.best_trial.number,
        "search_time_min":        elapsed / 60,
        "seed":                   args.seed,
        "base_dir":               args.base_dir,
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"\nResults saved → {args.out_json}")
    log.info("Done ✓")


if __name__ == "__main__":
    main()
