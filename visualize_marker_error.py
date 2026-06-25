import os
import numpy as np
import open3d as o3d
import copy

from MarkerExtractor import extract_marker_centroids
from TeaserOptimizer import run_teaser, preprocess_point_cloud, find_correspondences

def create_sphere(center, color, radius=0.03):
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.compute_vertex_normals()
    sphere.translate(center)
    sphere.paint_uniform_color(color)
    return sphere

def create_line(p1, p2, color=[1, 0, 0]):
    points = [p1, p2]
    lines = [[0, 1]]
    colors = [color]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(lines),
    )
    line_set.colors = o3d.utility.Vector3dVector(colors)
    return line_set

def main():
    # Load 0.ply and 1.ply from the test folder
    src_path = "Archive_Filtered/helios/B/tree_0_V_0000/Filtered__noGrass/marker_captures/0.ply"
    tgt_path = "Archive_Filtered/helios/B/tree_0_V_0000/Filtered__noGrass/marker_captures/1.ply"
    
    print(f"Loading source: {src_path}")
    print(f"Loading target: {tgt_path}")

    # Just use the default safe params, but attach the STL for ICP
    marker_params = {
        "stl_path": "helios2DepthMarker.stl"
    }

    # 1. Extract the physical marker centers
    print("\n--- 1. Extracting Physical Markers (Ground Truth) ---")
    src_centroids = extract_marker_centroids(src_path, params=marker_params)
    tgt_centroids = extract_marker_centroids(tgt_path, params=marker_params)
    
    print(f"Found {len(src_centroids)} markers in source.")
    print(f"Found {len(tgt_centroids)} markers in target.")

    if len(src_centroids) == 0 or len(tgt_centroids) == 0:
        print("Failed to find markers in one of the clouds.")
        return

    # Let's just track the very first marker for visualization simplicity
    true_src_marker = src_centroids[0]
    true_tgt_marker = tgt_centroids[0]

    # 2. Let TEASER++ try to align the trees using geometry
    print("\n--- 2. Running TEASER++ to compute alignment ---")
    # Some arbitrary default parameters to test
    teaser_params = {
        "voxel_size": 0.02,
        "noise_bound": 0.05,
        "cbar2": 1.0,
        "rotation_gnc_factor": 1.4,
        "rotation_max_iterations": 100,
        "rotation_cost_threshold": 1e-12
    }

    src_pcd = o3d.io.read_point_cloud(src_path)
    tgt_pcd = o3d.io.read_point_cloud(tgt_path)

    # Fast downsample
    src_down, src_fpfh = preprocess_point_cloud(src_pcd, teaser_params["voxel_size"])
    tgt_down, tgt_fpfh = preprocess_point_cloud(tgt_pcd, teaser_params["voxel_size"])
    
    sc, tc = find_correspondences(src_fpfh, tgt_fpfh)
    src_pts = np.asarray(src_down.points)[sc].T
    tgt_pts = np.asarray(tgt_down.points)[tc].T

    # Get the 4x4 Transformation Matrix
    transformation_matrix = run_teaser(src_pts, tgt_pts, teaser_params)
    print("TEASER++ Transformation Matrix computed:\n", transformation_matrix)

    # 3. Calculate the actual error!
    print("\n--- 3. Calculating the Error ---")
    # Apply TEASER's transformation to the physical Source Marker
    transformed_src_marker_homo = transformation_matrix @ np.array([true_src_marker[0], true_src_marker[1], true_src_marker[2], 1.0])
    transformed_src_marker = transformed_src_marker_homo[:3]

    # Measure the Euclidean distance
    error_meters = np.linalg.norm(transformed_src_marker - true_tgt_marker)
    print(f"Physical Error Distance: {error_meters * 100:.2f} cm")

    # 4. Visualize it all!
    print("\n--- 4. Launching Visualization ---")
    # Paint clouds for clarity
    src_pcd.paint_uniform_color([1, 0.706, 0]) # Yellow Source
    tgt_pcd.paint_uniform_color([0, 0.651, 0.929]) # Blue Target

    # Transform the source cloud so they overlay
    src_pcd.transform(transformation_matrix)

    # Create Spheres
    tgt_sphere = create_sphere(true_tgt_marker, [0, 1, 0], radius=0.03) # Green = Perfect Target Marker
    src_trans_sphere = create_sphere(transformed_src_marker, [1, 0, 0], radius=0.03) # Red = Where TEASER thought it should be
    
    # Draw a line between them
    error_line = create_line(transformed_src_marker, true_tgt_marker, color=[1, 0, 0])

    geometries = [src_pcd, tgt_pcd, tgt_sphere, src_trans_sphere, error_line]
    print("Opening Open3D Viewer...")
    
    legend = (
        f"Error: {error_meters*100:.2f}cm | "
        "BLUE: Target Tree | "
        "YELLOW: Transformed Source Tree | "
        "GREEN: True Target Marker | "
        "RED: TEASER's Marker Guess"
    )
    o3d.visualization.draw_geometries(geometries, window_name=legend)

if __name__ == "__main__":
    main()
