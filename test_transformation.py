import open3d as o3d
import json
import numpy as np
import argparse
import os
import glob

def process_file(ply_path, json_path):
    print(f"\n=======================================================")
    print(f"Processing: {os.path.basename(ply_path)}")
    print(f"=======================================================")
    
    pcd = o3d.io.read_point_cloud(ply_path)
    if not pcd.has_points():
        print(f"Error: Could not read point cloud from {ply_path}")
        return

    # Set background color to light gray for better contrast
    pcd.paint_uniform_color([0.8, 0.8, 0.8])

    # Load annotations
    if not os.path.exists(json_path):
        print(f"No JSON annotations found at {json_path}. Skipping.")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    annotations = data.get('annotations', [])
    print(f"Loaded {len(annotations)} annotations.")

    if len(annotations) == 0:
        print("No annotations to visualize. Skipping.")
        return

    geometries = [pcd]
    colors = np.asarray(pcd.colors)

    for i, ann in enumerate(annotations):
        T_matrix = np.array(ann['transformation_matrix'])
        
        # Color the branch points
        branch_indices = ann.get('branch_point_indices', [])
        if branch_indices:
            colors[branch_indices] = [1.0, 0.0, 0.0]
            
        pruning_point_index = ann.get('pruning_point_index')
        cuboid_center = ann.get('cuboid_center')
        
        # Determine center point for the sphere marker
        if cuboid_center is not None:
            pruning_point = np.array(cuboid_center)
        elif pruning_point_index is not None and pruning_point_index < len(colors):
            colors[pruning_point_index] = [0.0, 1.0, 0.0] # Green for pruning point
            pruning_point = np.asarray(pcd.points)[pruning_point_index]
        else:
            pruning_point = T_matrix[:3, 3] # Extract directly from transformation matrix
            
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.015)
        sphere.paint_uniform_color([0.0, 1.0, 0.0])
        sphere.translate(pruning_point)
        geometries.append(sphere)

        # Visualize just the Z-axis (Blue arrow) for each transformation
        z_arrow = o3d.geometry.TriangleMesh.create_arrow(
            cylinder_radius=0.0015,
            cone_radius=0.004,
            cylinder_height=0.1,
            cone_height=0.03
        )
        z_arrow.paint_uniform_color([0.0, 0.0, 1.0])
        z_arrow.transform(T_matrix)
        geometries.append(z_arrow)

        # Create the cuboid to show the cut plane
        s, h = 0.08, 0.0025
        box = o3d.geometry.TriangleMesh.create_box(width=s, height=s, depth=h)
        box.translate([-s / 2, -s / 2, -h / 2])
        
        # Create the untransformed cuboid (before transformation) at the origin
        box_untransformed = o3d.geometry.TriangleMesh.create_box(width=s, height=s, depth=h)
        box_untransformed.translate([-s / 2, -s / 2, -h / 2])
        box_untransformed.paint_uniform_color([0.30, 0.60, 0.90]) # light blue
        box_untransformed.compute_vertex_normals()
        geometries.append(box_untransformed)
        
        # Add a Z-axis arrow at the origin for the untransformed box
        origin_z_arrow = o3d.geometry.TriangleMesh.create_arrow(
            cylinder_radius=0.0015,
            cone_radius=0.004,
            cylinder_height=0.1,
            cone_height=0.03
        )
        origin_z_arrow.paint_uniform_color([0.0, 0.0, 1.0])
        geometries.append(origin_z_arrow)

        box.paint_uniform_color([0.90, 0.30, 0.10]) # vivid orange-red
        box.compute_vertex_normals()
        box.transform(T_matrix)
        geometries.append(box)

    pcd.colors = o3d.utility.Vector3dVector(colors)

    print("\nVisualizing...")
    print(" - Light gray: Main point cloud")
    print(" - Red points: Branch points")
    print(" - Green sphere/point: Cuboid Center / Pruning Point")
    print(" - Light blue box: Cuboid BEFORE transformation (at origin)")
    print(" - Vivid orange-red box: Cuboid AFTER transformation (at cut plane)")
    print(" - Blue arrows: Z-axis direction (should point towards branch)")
    print("Close the Open3D window to process the next file.")

    # Visualize
    o3d.visualization.draw_geometries(geometries, window_name=f"Transformation Matrix Test - {os.path.basename(ply_path)}")

def main():
    parser = argparse.ArgumentParser(description="Test transformation matrix visually for all files in a folder.")
    parser.add_argument('--folder', type=str, default='example_data', help='Path to folder containing PLY and JSON files')
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"Error: {args.folder} is not a valid directory.")
        return

    ply_files = sorted(glob.glob(os.path.join(args.folder, '*.ply')))
    
    if not ply_files:
        print(f"No PLY files found in {args.folder}.")
        return

    print(f"Found {len(ply_files)} PLY files in {args.folder}.")
    
    for ply_path in ply_files:
        # Assuming JSON has the same base name as the PLY file
        base_name = os.path.splitext(ply_path)[0]
        json_path = base_name + '.json'
        
        process_file(ply_path, json_path)
        
    print("\nAll files processed successfully!")

if __name__ == "__main__":
    main()
