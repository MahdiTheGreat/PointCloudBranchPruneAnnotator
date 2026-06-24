import argparse
import json
import os
import shutil
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Archive training data to the results folder")
    parser.add_argument("--split-json", type=str, required=True, help="Path to the teaser_best_params_split.json file")
    args = parser.parse_args()

    if not os.path.exists(args.split_json):
        print(f"Error: Split JSON not found: {args.split_json}")
        sys.exit(1)

    # Determine the results directory from the JSON path
    results_dir = os.path.dirname(os.path.abspath(args.split_json))
    archive_dir = os.path.join(results_dir, "train_data_archive")

    with open(args.split_json, 'r') as f:
        split_data = json.load(f)

    train_paths = split_data.get("train", [])
    if not train_paths:
        print("No training data found in the split JSON.")
        sys.exit(1)

    print("=" * 60)
    print("           ARCHIVING TRAINING DATA")
    print("=" * 60)
    print(f"Found {len(train_paths)} training trees.")
    print(f"Destination: {archive_dir}")
    print("Warning: This may take a while and consume significant disk space.")
    print("=" * 60)

    os.makedirs(archive_dir, exist_ok=True)

    success_count = 0
    for path_str in train_paths:
        # path_str is like Archive_Filtered/helios/A/tree_0_V_0137/Filtered__noGrass/marker_captures
        # We want to copy the whole tree folder: Archive_Filtered/helios/A/tree_0_V_0137
        tree_root = Path(path_str).parents[1]
        
        # We'll preserve the relative structure (e.g. A/tree_0_V_0137)
        # Assuming the base directory is Archive_Filtered/helios
        try:
            rel_path = tree_root.relative_to("Archive_Filtered/helios")
        except ValueError:
            # Fallback if structure is different
            rel_path = Path(tree_root.name)
            
        dest_path = os.path.join(archive_dir, str(rel_path))
        
        if os.path.exists(dest_path):
            print(f"Skipping {tree_root.name} (already exists)")
            success_count += 1
            continue
            
        print(f"Copying {tree_root.name} ...")
        try:
            shutil.copytree(str(tree_root), dest_path)
            success_count += 1
        except Exception as e:
            print(f"  Error copying {tree_root}: {e}")

    print("=" * 60)
    print(f"Successfully archived {success_count}/{len(train_paths)} trees.")
    print("=" * 60)

if __name__ == "__main__":
    main()
