# Helios Time-of-Flight camera version of createOnePCDfromMultipleDepthImages_Teaser.py
# Reads PLY files directly (no depth image → PCD conversion needed for ToF cameras).
# Supports any number of PLY captures per tree (not hardcoded).
# All N captures are registered with TEASER++ and ICP into merged point clouds.

import open3d as o3d
import numpy as np
import copy
import os
import csv
import time
import shutil
import argparse
import teaserpp_python
import sys
import json
from timeit import default_timer as timer

# ─────────────────────────────────────────────
#  Helper functions (shared with original script)
# ─────────────────────────────────────────────

def display_inlier_outlier(cloud, ind, window_name):
    inlier_cloud = cloud.select_by_index(ind)
    outlier_cloud = cloud.select_by_index(ind, invert=True)
    outlier_cloud.paint_uniform_color([1, 0, 0])
    inlier_cloud.paint_uniform_color([0.8, 0.8, 0.8])
    o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud], window_name=window_name)

def preprocess_point_cloud(pcd, voxel_size):
    """Downsample and compute FPFH features for a point cloud."""
    pcd_down = pcd.voxel_down_sample(voxel_size)

    radius_normal = voxel_size * 2
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    radius_feature = voxel_size * 5
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
    return pcd_down, pcd_fpfh

def execute_global_registration(source_down, target_down, source_fpfh,
                                target_fpfh, voxel_size):
    distance_threshold = voxel_size * 10
    start = time.time()
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh, True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 
        3, [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
        ], o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
    stop = time.time()
    return result, stop - start

def refine_registration(source, target, source_fpfh, target_fpfh, voxel_size, result_ransac):
    distance_threshold = voxel_size * 10
    source.estimate_normals()
    target.estimate_normals()
    start = timer()
    result = o3d.pipelines.registration.registration_icp(
        source, target, distance_threshold, result_ransac.transformation, 
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=10000))
    end = timer()
    return result, end - start

def find_correspondences(source_fpfh, target_fpfh):
    """Find nearest-neighbour correspondences in FPFH feature space."""
    source_features = np.asarray(source_fpfh.data).T
    target_features = np.asarray(target_fpfh.data).T

    print("Finding correspondences...")
    tree = o3d.geometry.KDTreeFlann()
    tree.set_matrix_data(target_features.T)

    source_corrs, target_corrs = [], []
    for i, feature in enumerate(source_features):
        [_, idx, _] = tree.search_knn_vector_xd(feature, 1)
        if idx:
            source_corrs.append(i)
            target_corrs.append(idx[0])

    return np.array(source_corrs), np.array(target_corrs)

def run_teaser(source_points, target_points, params=None):
    """Perform global point cloud registration using TEASER++."""
    solver_params = teaserpp_python.RobustRegistrationSolver.Params()
    solver_params.estimate_scaling = False
    solver_params.rotation_estimation_algorithm = (
        teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    )
    
    if params is None:
        solver_params.cbar2 = 1
        solver_params.noise_bound = NOISE_BOUND
        solver_params.rotation_gnc_factor = 1.4
        solver_params.rotation_max_iterations = 100
        solver_params.rotation_cost_threshold = 1e-12
    else:
        solver_params.cbar2 = params.get("cbar2", 1)
        solver_params.noise_bound = params.get("noise_bound", NOISE_BOUND)
        solver_params.rotation_gnc_factor = params.get("rotation_gnc_factor", 1.4)
        solver_params.rotation_max_iterations = params.get("rotation_max_iterations", 100)
        solver_params.rotation_cost_threshold = params.get("rotation_cost_threshold", 1e-12)

    teaser_solver = teaserpp_python.RobustRegistrationSolver(solver_params)

    start = timer()
    teaser_solver.solve(source_points, target_points)
    end = timer()

    solution = teaser_solver.getSolution()
    transformation = np.eye(4)
    transformation[:3, :3] = solution.rotation
    transformation[:3, 3] = solution.translation

    print(f"  TEASER++ finished in {end - start:.4f} s")
    return transformation, end - start

def draw_registration_result(source, target, transformation, window_name):
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0, 0])
    target_temp.paint_uniform_color([0, 0, 1])
    source_temp.transform(transformation)
    o3d.visualization.draw_geometries([source_temp, target_temp], window_name=window_name)

def save_reconstructed_PCD(merged_pcd, teaser_or_icp, tree_name, full_path, voxel002):
    """Save the merged point cloud to disk."""
    subfolder = "reconstruction_Voxel002" if voxel002 else "reconstruction"
    destination_path = os.path.join(full_path, subfolder)
    os.makedirs(destination_path, exist_ok=True)
    name = f"{tree_name}_merged_{teaser_or_icp}.ply"
    out_file = os.path.join(destination_path, name)
    o3d.io.write_point_cloud(out_file, merged_pcd)
    print(f"  Saved merged {teaser_or_icp} point cloud → {out_file}")

def save_voxelized_pcd(path_to_tree_folder, pcd_voxeled, k, voxel002):
    """Save a single voxelised point cloud for inspection."""
    subfolder = "reconstruction_Voxel002/voxelized_pc" if voxel002 else "reconstruction/voxelized_pc"
    destination_path = os.path.join(path_to_tree_folder, subfolder)
    os.makedirs(destination_path, exist_ok=True)
    out_file = os.path.join(destination_path, f"{k}.ply")
    o3d.io.write_point_cloud(out_file, pcd_voxeled)

def save_Teaser_ICP_values(voxel_size, B_A, tree, n_captures, 
                           teaser_fitness, teaser_inlier_rmse, teaser_corr_set_size, teaser_transformation, teaser_time, 
                           icp_fitness, icp_inlier_rmse, icp_corr_set_size, icp_transformation, icp_time, 
                           voxel002, base_path):
    if voxel002:
        suffix = f"_Voxel002_{'Before' if B_A == 'B' else 'After'}.csv"
    else:
        suffix = f"_{'Before' if B_A == 'B' else 'After'}.csv"
    csv_file_path = os.path.join(base_path, f"AboutTEASER_and_ICP__perTree{suffix}")

    fields = ['voxel_size', 'tree', 'n_captures', 
              'teaser_fitness', 'teaser_inlier_rmse', 'teaser_corrSetSize', 'teaser_transformation','teaser_time', 
              'icp_fitness', 'icp_inlier_rmse', 'icp_corrSetSize', 'icp_transformation','icp_time']
    data = [voxel_size, tree, n_captures, 
            teaser_fitness, teaser_inlier_rmse, teaser_corr_set_size, teaser_transformation, teaser_time, 
            icp_fitness, icp_inlier_rmse, icp_corr_set_size, icp_transformation, icp_time]

    file_exists = os.path.exists(csv_file_path)
    with open(csv_file_path, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(fields)
        writer.writerow(data)


# ─────────────────────────────────────────────
#  Configuration & Arguments
# ─────────────────────────────────────────────

parser = argparse.ArgumentParser(description="Merge Helios ToF PLY captures into full trees using TEASER++ and ICP.")
parser.add_argument("--input", type=str, required=True, help="Path to input directory containing tree folders (e.g. helios/ or helios/B)")
parser.add_argument("-n", type=int, default=-1, help="Number of tree folders to process (default: -1 for all)")
parser.add_argument("--target", type=str, default="Filtered__noGrass/marker_captures", help="Subdirectory containing the PLY captures (default: Filtered__noGrass/marker_captures)")
parser.add_argument("--save-data", action="store_true", default=True, dest="saveData", help="Save merged PCD to disk (default)")
parser.add_argument("--no-save-data", action="store_false", dest="saveData", help="Do not save merged PCD to disk")
parser.add_argument("--params-json", type=str, default=None, help="Path to the teaser_best_params.json file generated by the optimizer")
args = parser.parse_args()

# --- Configs from JSON if provided ---
optimized_params = None
if args.params_json and os.path.exists(args.params_json):
    print(f"Loading optimized TEASER++ parameters from {args.params_json}")
    with open(args.params_json, 'r') as f:
        optimized_params = json.load(f)

voxel_size       = optimized_params.get("voxel_size", 0.02) if optimized_params else 0.02
NOISE_BOUND      = optimized_params.get("noise_bound", voxel_size) if optimized_params else voxel_size
SUCCESS_FITNESS_THRESHOLD = 0.5
visualisationFlag = False        # Show intermediate visualisations
do_ICP           = True          # Include ICP for comparison
saveData         = args.saveData # Save merged PCD to disk
saveTimeData     = False         # Save timing CSV

voxel002 = (voxel_size == 0.02)
print(f"voxel_size is 0.02: {voxel002}")

HELIOS_BASE = os.path.abspath(args.input)

# ── Auto-discover tree folders ─────────────────────────────
tree_folders = []
for root_dir, dirs, files in os.walk(HELIOS_BASE):
    for d in dirs:
        if d.startswith("tree_"):
            full_path = os.path.join(root_dir, d)
            capt_path = os.path.join(full_path, args.target)
            if os.path.isdir(capt_path):
                tree_folders.append((full_path, d))

# Sort by path to process them in a consistent order
tree_folders.sort()

if args.n > 0:
    tree_folders = tree_folders[:args.n]

if not tree_folders:
    print(f"No tree folders found in {HELIOS_BASE} containing {args.target}")
else:
    print(f"Found and sorted {len(tree_folders)} tree folders to process.")

# ─────────────────────────────────────────────
#  Main loop — one iteration per tree
# ─────────────────────────────────────────────

for path_to_tree_folder, tree in tree_folders:
    captures_path = os.path.join(path_to_tree_folder, args.target)

    # Determine B_A dynamically based on this specific tree's path
    # We look for /A/ or helios/A in the path to identify After, else default to Before (B)
    path_fwd = path_to_tree_folder.replace('\\', '/')
    B_A = "A" if ("/A/" in path_fwd or "helios/A" in path_fwd) else "B"

    # ── Discover all PLY files in the captures folder ──────────────────────
    ply_files = sorted(
        f for f in os.listdir(captures_path) if f.lower().endswith(".ply")
    )
    n_captures = len(ply_files)

    if n_captures < 2:
        print(f"[SKIP] {tree}: need at least 2 PLY captures, found {n_captures}")
        continue

    print(f"\n{'='*60}")
    print(f"Processing {tree}  ({n_captures} captures)")
    print(f"{'='*60}")

    # ── Load all PLY point clouds ───────────────────────────────────────────
    all_PCD_One_Tree = []
    for ply_name in ply_files:
        ply_path = os.path.join(captures_path, ply_name)
        print(f"  Loading: {ply_path}")
        pcd = o3d.io.read_point_cloud(ply_path)
        if visualisationFlag:
            o3d.visualization.draw_geometries(
                [pcd], window_name=f"Original PLY: {tree} / {ply_name}")
        all_PCD_One_Tree.append(pcd)

    print(f"  Loaded {n_captures} point clouds.")

    # ── TEASER++ and ICP registration ───────────────────────────────────────
    list_TeaserTime           = []
    list_IcpTime              = []
    
    values__teaser_fitness    = []
    values__icp_fitness       = []
    
    values__teaser_inlier_rmse = []
    values__icp_inlier_rmse   = []
    
    values__teaser_corr_set_size = []
    values__icp_corr_set_size = []
    
    transformation_teaser_list = []
    transformation_icp_list   = []

    voxelising_time_list   = []
    correspondence_time_list = []
    teaser_time_list       = []
    sum_TeaserTime_list    = []

    threshold = voxel_size

    # The first capture is the fixed target; each subsequent capture is a source
    target_teaser = all_PCD_One_Tree[0]
    target_icp = all_PCD_One_Tree[0]
    
    best_rmse = 999.9

    for k in range(0, n_captures - 1):

        source = all_PCD_One_Tree[k + 1]
        source_colors        = np.asarray(source.colors)
        target_colors_teaser = np.asarray(target_teaser.colors)
        target_colors_icp    = np.asarray(target_icp.colors)

        print(f"\n  -- Registering capture {k+1} → accumulated target ({k} merged) --")

        # Downsample and extract FPFH features
        t0 = time.time()
        source_pcd,       source_fpfh       = preprocess_point_cloud(source,        voxel_size)
        target_pcd_teaser, target_fpfh_teaser = preprocess_point_cloud(target_teaser, voxel_size)
        target_pcd_icp,   target_fpfh_icp   = preprocess_point_cloud(target_icp,    voxel_size)
        t1 = time.time()
        voxelising_time = t1 - t0

        # Optionally save voxelised clouds for debugging
        if saveData:
            if k == 0:
                save_voxelized_pcd(captures_path, target_pcd_teaser, 0, voxel002)
            save_voxelized_pcd(captures_path, source_pcd, k + 1, voxel002)

        if visualisationFlag:
            o3d.visualization.draw_geometries(
                [source_pcd, target_pcd_teaser],
                window_name=f"Preprocessed PCDs — step {k}")

        # Find FPFH correspondences
        t2 = time.time()
        source_corr_teaser, target_corr_teaser = find_correspondences(
            source_fpfh, target_fpfh_teaser)
        t3 = time.time()
        correspondence_time = t3 - t2

        # Extract 3-D coordinates for matched keypoints
        source_corr_pts = np.asarray(source_pcd.points)[source_corr_teaser].T      # (3, N)
        target_corr_pts = np.asarray(target_pcd_teaser.points)[target_corr_teaser].T  # (3, N)

        # ── TEASER++ global registration ───────────────────────────────────────
        start_teaser = timer()
        transformation_teaser, teaser_time = run_teaser(source_corr_pts, target_corr_pts, optimized_params)

        # Evaluate on voxelised clouds
        eval_result_teaser = o3d.pipelines.registration.evaluate_registration(
            source_pcd, target_pcd_teaser, threshold, transformation_teaser)

        print(f"  [TEASER] Fitness: {eval_result_teaser.fitness:.4f} | RMSE: {eval_result_teaser.inlier_rmse:.6f} | Corr. set: {len(eval_result_teaser.correspondence_set)}")

        values__teaser_fitness.append(eval_result_teaser.fitness)
        values__teaser_inlier_rmse.append(eval_result_teaser.inlier_rmse)
        values__teaser_corr_set_size.append(len(eval_result_teaser.correspondence_set))
        transformation_teaser_list.append(transformation_teaser)

        sum_TeaserTime = voxelising_time + correspondence_time + teaser_time
        list_TeaserTime.append(teaser_time)
        voxelising_time_list.append(voxelising_time)
        correspondence_time_list.append(correspondence_time)
        teaser_time_list.append(teaser_time)
        sum_TeaserTime_list.append(sum_TeaserTime)

        # Apply transformation and merge into the growing target cloud for TEASER
        source_temp_teaser = copy.deepcopy(source)
        target_temp_teaser = copy.deepcopy(target_teaser)
        source_temp_teaser.transform(transformation_teaser)

        source_temp_teaser.colors = o3d.utility.Vector3dVector(source_colors)
        target_temp_teaser.colors = o3d.utility.Vector3dVector(target_colors_teaser)
        target_teaser = target_temp_teaser + source_temp_teaser
        
        # ── ICP Registration ───────────────────────────────────────
        if do_ICP:
            z = 0
            stopper = 0
            best_correspondence_ransac = 0
            best_source_temp_color_icp = np.asarray(source.colors) 
            best_fake = 0
            best_transformation = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]])
            variable_forTime = 0.0

            while z < 5:
                result_ransac, ransac_time = execute_global_registration(source_pcd, target_pcd_icp, source_fpfh, target_fpfh_icp, voxel_size)
                result_icp, time_icp = refine_registration(source_pcd, target_pcd_icp, source_fpfh, target_fpfh_icp, voxel_size, result_ransac)
                
                source_temp_icp = copy.deepcopy(source)
                target_temp_icp = copy.deepcopy(target_icp)
                source_temp_icp.transform(result_icp.transformation)
                
                if len(result_icp.correspondence_set) > best_correspondence_ransac: 
                    if (z > 0) and (result_icp.inlier_rmse > best_fake*1.2):
                        pass # Has more points but less match, ignore
                    else:
                        best_source_temp_icp = source_temp_icp
                        best_source_temp_color_icp = np.asarray(source.colors)
                        best_correspondence_ransac = len(result_icp.correspondence_set)
                        if k < 1: 
                            best_rmse = result_icp.inlier_rmse
                        best_fake = result_icp.inlier_rmse
                        variable_forTime = time_icp
                        best_transformation = result_icp.transformation

                z += 1
                
                # TRANSLATION from original script:
                # "to merge a set of 3 images with the 4th image activates this case (because it certainly finds the best solution before),
                # the idea is to loop until it finds a result 50% worse than the best result found for the merge
                # the first two images because that's where he finds the best rmse of all connections (plus the rmse increases with each new added image, 
                # that's why it has to be a range of 50%)"
                # 
                # Note: Because Helios datasets have many captures (e.g. 9-15), the point cloud gets very dense.
                # The RMSE naturally grows beyond 1.5x of the first pair's RMSE by the 4th or 5th capture.
                # As a result, this strict 1.5x threshold unintentionally forces the script to exhaust all 
                # 10 RANSAC retries for later captures, drastically slowing down processing time.
                if z > 4 and best_rmse * 1.5 < best_fake:
                    z -= 1
                    stopper += 1
                    if stopper > 10:
                        break

            if stopper < 9:
                eval_result_icp = o3d.pipelines.registration.evaluate_registration(
                    source_pcd, target_pcd_icp, threshold, best_transformation)
                
                print(f"  [ICP]    Fitness: {eval_result_icp.fitness:.4f} | RMSE: {eval_result_icp.inlier_rmse:.6f} | Corr. set: {len(eval_result_icp.correspondence_set)}")

                values__icp_fitness.append(eval_result_icp.fitness)
                values__icp_inlier_rmse.append(eval_result_icp.inlier_rmse)
                values__icp_corr_set_size.append(len(eval_result_icp.correspondence_set))

                best_source_temp_icp.colors = o3d.utility.Vector3dVector(best_source_temp_color_icp)
                target_temp_icp.colors = o3d.utility.Vector3dVector(target_colors_icp)
                target_icp = target_temp_icp + best_source_temp_icp

                list_IcpTime.append(variable_forTime)
                transformation_icp_list.append(best_transformation)

    # ── Save final merged point cloud ───────────────────────────────────────
    print(f"\n  Final merged TEASER cloud has {len(target_teaser.points)} points.")
    if do_ICP:
        print(f"  Final merged ICP cloud has {len(target_icp.points)} points.")

    if saveData:
        save_reconstructed_PCD(target_teaser, "teaser", tree, captures_path, voxel002)
        if do_ICP:
            save_reconstructed_PCD(target_icp, "icp", tree, captures_path, voxel002)
            
            save_Teaser_ICP_values(
                voxel_size, B_A, tree, n_captures,
                values__teaser_fitness, values__teaser_inlier_rmse, values__teaser_corr_set_size, transformation_teaser_list, list_TeaserTime, 
                values__icp_fitness, values__icp_inlier_rmse, values__icp_corr_set_size, transformation_icp_list, list_IcpTime,
                voxel002, HELIOS_BASE)

    print(f"\n  ✓ DONE: {tree}")

print("\n\n" + "="*60)
print("All trees processed.")

# --- Final Validation Check ---
try:
    import ArchiveValidator
    print("\nRunning post-processing validation check...")
    unrecon, total = ArchiveValidator.get_unreconstructed_trees(HELIOS_BASE, args.target)
    
    print(f"\n{'='*40}")
    print(f" RECONSTRUCTION PROGRESS CHECK")
    print(f"{'='*40}")
    print(f"Total valid tree folders found: {total}")
    print(f"Successfully reconstructed: {total - len(unrecon)}")
    
    if unrecon:
        print(f"\n❌ Trees missing reconstruction outputs ({len(unrecon)} items):")
        for t in sorted(unrecon):
            print(f"  - {t}")
    else:
        if total > 0:
            print("\n🌟 All discovered trees have been successfully reconstructed!")
        else:
            print(f"\n⚠️ No tree folders containing '{args.target}' were found.")
except Exception as e:
    print(f"\nPost-processing validation check skipped or failed: {e}")
# ------------------------------
