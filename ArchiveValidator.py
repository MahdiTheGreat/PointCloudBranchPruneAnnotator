import os
import argparse
import json
import re

def compare_dirs(dir1, dir2, ext=None, target_folder="Filtered__noGrass"):
    """
    Compares the file contents of dir1 and dir2 by relative path.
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

    print(f"Scanning {dir1}...")
    files1 = get_files(dir1)
    print(f"Scanning {dir2}...")
    files2 = get_files(dir2)

    only_in_1 = files1 - files2
    only_in_2 = files2 - files1

    print(f"\n{'='*40}")
    print(f" DIRECTORY COMPARISON")
    print(f"{'='*40}")
    print(f"Files in Dir 1 ({dir1}): {len(files1)}")
    print(f"Files in Dir 2 ({dir2}): {len(files2)}")
    
    if only_in_1:
        print(f"\n❌ Missing in Dir 2 ({len(only_in_1)} files):")
        for f in sorted(list(only_in_1)):
            print(f"  - {f}")
    else:
        print(f"\n✅ No files missing from Dir 2.")

    if only_in_2:
        print(f"\n⚠️ Extra files in Dir 2 ({len(only_in_2)} files):")
        for f in sorted(list(only_in_2)):
            print(f"  - {f}")
    else:
        print(f"\n✅ No extra files in Dir 2.")

    if not only_in_1 and not only_in_2:
        print("\n🌟 Directories match perfectly!")


def check_scene_labels(d, target_folder="Filtered__noGrass"):
    """
    Validates that scene_labels.json matches the .ply files on disk.
    """
    json_path = os.path.join(d, "scene_labels.json")
    if not os.path.exists(json_path):
        print(f"❌ Cannot find {json_path}")
        return
    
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
                
    missing_on_disk = labeled_files - actual_files
    unlabeled_on_disk = actual_files - labeled_files
    
    print(f"\n{'='*40}")
    print(f" SCENE LABELS VALIDATION")
    print(f"{'='*40}")
    print(f"Files in JSON: {len(labeled_files)}")
    print(f"PLY files on disk: {len(actual_files)}")
    
    if missing_on_disk:
        print(f"\n❌ In JSON but missing on disk ({len(missing_on_disk)} files):")
        for f in sorted(list(missing_on_disk)): 
            print(f"  - {f}")
    
    if unlabeled_on_disk:
        print(f"\n⚠️ On disk but missing from JSON [Unlabeled] ({len(unlabeled_on_disk)} files):")
        for f in sorted(list(unlabeled_on_disk)): 
            print(f"  - {f}")
        
    if not missing_on_disk and not unlabeled_on_disk:
        print("\n🌟 Perfect match between scene_labels.json and disk!")


def check_recon_labels(d):
    """
    Validates that reconstruction_labels.json matches the tree output files on disk.
    """
    json_path = os.path.join(d, "reconstruction_labels.json")
    if not os.path.exists(json_path):
        print(f"❌ Cannot find {json_path}")
        return
        
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    labeled_trees = set(data.get("labels", {}).keys())
    
    # Scan trees based on expected merged pattern
    actual_trees = set()
    MERGED_PATTERN = re.compile(r"^(.+)_merged_(teaser|icp)\.ply$", re.IGNORECASE)
    
    for root, _, files in os.walk(d):
        # We only care about files in the reconstruction output directories
        if os.path.basename(root) in ["reconstruction", "reconstruction_Voxel002"]:
            for f in files:
                m = MERGED_PATTERN.match(f)
                if m:
                    actual_trees.add(m.group(1))
                    
    missing_on_disk = labeled_trees - actual_trees
    unlabeled_on_disk = actual_trees - labeled_trees
    
    print(f"\n{'='*40}")
    print(f" RECONSTRUCTION LABELS VALIDATION")
    print(f"{'='*40}")
    print(f"Trees in JSON: {len(labeled_trees)}")
    print(f"Trees found on disk: {len(actual_trees)}")
    
    if missing_on_disk:
        print(f"\n❌ Trees in JSON but missing on disk ({len(missing_on_disk)} trees):")
        for t in sorted(list(missing_on_disk)): 
            print(f"  - {t}")
    
    if unlabeled_on_disk:
        print(f"\n⚠️ Trees on disk but missing from JSON [Unlabeled] ({len(unlabeled_on_disk)} trees):")
        for t in sorted(list(unlabeled_on_disk)): 
            print(f"  - {t}")
        
    if not missing_on_disk and not unlabeled_on_disk:
        print("\n🌟 Perfect match between reconstruction_labels.json and disk!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Archive Validator & Comparison Tool")
    parser.add_argument("--dir1", help="Original directory for comparison")
    parser.add_argument("--dir2", help="Filtered/Second directory for comparison")
    parser.add_argument("--ext", help="Optional file extension to filter by (e.g. .ply) when comparing directories")
    parser.add_argument("--target", default="Filtered__noGrass", help="Target subfolder to restrict scanning to (default: Filtered__noGrass)")
    parser.add_argument("--check-scene", metavar="DIR", help="Validate scene_labels.json against .ply files in the specified directory")
    parser.add_argument("--check-recon", metavar="DIR", help="Validate reconstruction_labels.json against tree folders in the specified directory")
    
    args = parser.parse_args()
    
    did_something = False
    
    if args.dir1 and args.dir2:
        compare_dirs(args.dir1, args.dir2, args.ext, args.target)
        did_something = True
        
    if args.check_scene:
        check_scene_labels(args.check_scene, args.target)
        did_something = True
        
    if args.check_recon:
        check_recon_labels(args.check_recon)
        did_something = True
        
    if not did_something:
        parser.print_help()
