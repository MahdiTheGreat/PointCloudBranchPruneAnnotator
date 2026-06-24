import os
import argparse
import json
import re

# ====================================================================
# CORE API (Modular, can be imported by other scripts)
# ====================================================================

def get_directory_differences(dir1, dir2, ext=None, target_folder="Filtered__noGrass"):
    """
    Compares the file contents of dir1 and dir2 by relative path.
    Returns:
        only_in_1 (set): Files in dir1 but not dir2
        only_in_2 (set): Files in dir2 but not dir1
        count1 (int): Total files scanned in dir1
        count2 (int): Total files scanned in dir2
    """
    def get_files(d):
        files = set()
        for root, _, filenames in os.walk(d):
            path_parts = root.replace('\\', '/').split('/')
            if target_folder and target_folder not in path_parts:
                continue
            for f in filenames:
                if ext and not f.endswith(ext):
                    continue
                rel_path = os.path.relpath(os.path.join(root, f), d)
                files.add(rel_path.replace('\\', '/'))
        return files

    files1 = get_files(dir1)
    files2 = get_files(dir2)

    return files1 - files2, files2 - files1, len(files1), len(files2)


def get_scene_label_differences(d, target_folder="Filtered__noGrass"):
    """
    Validates that scene_labels.json matches the .ply files on disk.
    Returns:
        missing_on_disk (set): Files in JSON but not found physically on disk
        unlabeled_on_disk (set): Files physically on disk but missing from JSON
        total_in_json (int): Number of labeled files in JSON
        total_on_disk (int): Number of target PLY files found on disk
    """
    json_path = os.path.join(d, "scene_labels.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Cannot find {json_path}")
    
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    labeled_files = set(data.get("labels", {}).keys())
    
    actual_files = set()
    for root, _, files in os.walk(d):
        path_parts = root.replace('\\', '/').split('/')
        if target_folder and target_folder not in path_parts:
            continue
        for f in files:
            if f.endswith('.ply'):
                rel = os.path.relpath(os.path.join(root, f), d).replace('\\', '/')
                actual_files.add(rel)
                
    return labeled_files - actual_files, actual_files - labeled_files, len(labeled_files), len(actual_files)


def get_recon_label_differences(d):
    """
    Validates that reconstruction_labels.json matches the tree output files on disk.
    Returns:
        missing_on_disk (set): Trees in JSON but not found physically on disk
        unlabeled_on_disk (set): Trees physically on disk but missing from JSON
        total_in_json (int): Number of labeled trees in JSON
        total_on_disk (int): Number of reconstructed trees found on disk
    """
    json_path = os.path.join(d, "reconstruction_labels.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Cannot find {json_path}")
        
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    labeled_trees = set(data.get("labels", {}).keys())
    
    actual_trees = set()
    MERGED_PATTERN = re.compile(r"^(.+)_merged_(teaser|icp)\.ply$", re.IGNORECASE)
    
    for root, _, files in os.walk(d):
        if os.path.basename(root) in ["reconstruction", "reconstruction_Voxel002"]:
            for f in files:
                m = MERGED_PATTERN.match(f)
                if m:
                    parent_dir = os.path.dirname(root)
                    rel_key = os.path.relpath(parent_dir, d).replace('\\', '/')
                    actual_trees.add(rel_key)
                    
    return labeled_trees - actual_trees, actual_trees - labeled_trees, len(labeled_trees), len(actual_trees)


def get_unreconstructed_trees(d, target_input="Filtered__noGrass/marker_captures"):
    """
    Finds all tree folders that have input captures but lack reconstruction outputs.
    Returns:
        unreconstructed (list): List of relative paths to tree folders that have not been reconstructed
        total_found (int): Total number of valid tree folders found
    """
    unreconstructed = []
    total_found = 0
    target_input_norm = os.path.normpath(target_input)
    
    for root_dir, dirs, files in os.walk(d):
        for tdir in dirs:
            if tdir.startswith("tree_"):
                full_path = os.path.join(root_dir, tdir)
                capt_path = os.path.join(full_path, target_input_norm)
                if os.path.isdir(capt_path):
                    total_found += 1
                    # Check for reconstructed outputs in the standard output subfolders
                    is_reconstructed = False
                    # Search specifically under the Filtered__noGrass/[tree_id]/reconstruction_Voxel002/ structure
                    base_data = os.path.join(full_path, "Filtered__noGrass")
                    if os.path.isdir(base_data):
                        for sub in os.listdir(base_data):
                            recon_path = os.path.join(base_data, sub, "reconstruction_Voxel002")
                            if os.path.isdir(recon_path):
                                for f in os.listdir(recon_path):
                                    if f.endswith("_merged_teaser.ply") or f.endswith("_merged_icp.ply"):
                                        is_reconstructed = True
                                        break
                            if is_reconstructed: break
                    
                    if not is_reconstructed:
                        rel_tree = os.path.relpath(full_path, d).replace('\\', '/')
                        unreconstructed.append(rel_tree)
                        
    return unreconstructed, total_found

# ====================================================================
# CLI INTERFACE
# ====================================================================

def print_list(title, items):
    print(f"\n{title} ({len(items)} items):")
    for item in sorted(list(items)):
        print(f"  - {item}")

def _cli_compare_dirs(dir1, dir2, ext, target_folder):
    print(f"Scanning {dir1} and {dir2}...")
    only_in_1, only_in_2, c1, c2 = get_directory_differences(dir1, dir2, ext, target_folder)
    
    print(f"\n{'='*40}")
    print(f" DIRECTORY COMPARISON")
    print(f"{'='*40}")
    print(f"Files in Dir 1 ({dir1}): {c1}")
    print(f"Files in Dir 2 ({dir2}): {c2}")
    
    if only_in_1:
        print_list(f"❌ Missing in Dir 2", only_in_1)
    else:
        print(f"\n✅ No files missing from Dir 2.")

    if only_in_2:
        print_list(f"⚠️ Extra files in Dir 2", only_in_2)
    else:
        print(f"\n✅ No extra files in Dir 2.")

    if not only_in_1 and not only_in_2:
        print("\n🌟 Directories match perfectly!")

def _cli_check_scene(d, target_folder):
    try:
        missing, unlabeled, json_c, disk_c = get_scene_label_differences(d, target_folder)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return
        
    print(f"\n{'='*40}")
    print(f" SCENE LABELS VALIDATION")
    print(f"{'='*40}")
    print(f"Files in JSON: {json_c}")
    print(f"PLY files on disk: {disk_c}")
    
    if missing:
        print_list("❌ In JSON but missing on disk", missing)
    if unlabeled:
        print_list("⚠️ On disk but missing from JSON [Unlabeled]", unlabeled)
        
    if not missing and not unlabeled:
        print("\n🌟 Perfect match between scene_labels.json and disk!")

def _cli_check_recon(d):
    try:
        missing, unlabeled, json_c, disk_c = get_recon_label_differences(d)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return
        
    print(f"\n{'='*40}")
    print(f" RECONSTRUCTION LABELS VALIDATION")
    print(f"{'='*40}")
    print(f"Trees in JSON: {json_c}")
    print(f"Trees found on disk: {disk_c}")
    
    if missing:
        print_list("❌ Trees in JSON but missing on disk", missing)
    if unlabeled:
        print_list("⚠️ Trees on disk but missing from JSON [Unlabeled]", unlabeled)
        
    if not missing and not unlabeled:
        print("\n🌟 Perfect match between reconstruction_labels.json and disk!")

def _cli_check_unreconstructed(d, target_input):
    print(f"Scanning for unreconstructed trees in {d}...")
    unrecon, total = get_unreconstructed_trees(d, target_input)
    
    print(f"\n{'='*40}")
    print(f" RECONSTRUCTION PROGRESS CHECK")
    print(f"{'='*40}")
    print(f"Total valid tree folders found: {total}")
    print(f"Successfully reconstructed: {total - len(unrecon)}")
    
    if unrecon:
        print_list("❌ Trees missing reconstruction outputs", unrecon)
    else:
        if total > 0:
            print("\n🌟 All discovered trees have been successfully reconstructed!")
        else:
            print(f"\n⚠️ No tree folders containing '{target_input}' were found.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Archive Validator & Comparison Tool")
    parser.add_argument("--dir1", help="Original directory for comparison")
    parser.add_argument("--dir2", help="Filtered/Second directory for comparison")
    parser.add_argument("--ext", help="Optional file extension to filter by (e.g. .ply) when comparing directories")
    parser.add_argument("--target", default="Filtered__noGrass", help="Target subfolder to restrict scanning to (default: Filtered__noGrass)")
    parser.add_argument("--check-scene", metavar="DIR", help="Validate scene_labels.json against .ply files in the specified directory")
    parser.add_argument("--check-recon", metavar="DIR", help="Validate reconstruction_labels.json against tree folders in the specified directory")
    parser.add_argument("--check-progress", metavar="DIR", help="Check if all trees in DIR have been reconstructed")
    parser.add_argument("--target-input", default="Filtered__noGrass/marker_captures", help="Target input folder inside each tree folder for progress check (default: Filtered__noGrass/marker_captures)")
    
    args = parser.parse_args()
    did_something = False
    
    if args.dir1 and args.dir2:
        _cli_compare_dirs(args.dir1, args.dir2, args.ext, args.target)
        did_something = True
        
    if args.check_scene:
        _cli_check_scene(args.check_scene, args.target)
        did_something = True
        
    if args.check_recon:
        _cli_check_recon(args.check_recon)
        did_something = True
        
    if args.check_progress:
        _cli_check_unreconstructed(args.check_progress, args.target_input)
        did_something = True
        
    if not did_something:
        parser.print_help()
