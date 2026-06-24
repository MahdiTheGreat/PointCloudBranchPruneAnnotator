import argparse
import subprocess
import sys
import os
import glob
import time

def run_cmd(cmd_list, description):
    print("\n" + "=" * 60)
    print(f"   PHASE: {description}")
    print("=" * 60)
    print(f"Running: {' '.join(cmd_list)}")
    try:
        # Run process and stream output to terminal
        subprocess.run(cmd_list, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n[!] Phase '{description}' failed with exit code {e.returncode}")
        sys.exit(e.returncode)
    except FileNotFoundError:
        print(f"\n[!] Error: Could not find command '{cmd_list[0]}'.")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Run END-TO-END TEASER++ optimization pipeline")
    parser.add_argument("--base-dir", type=str, default="Archive_Filtered/helios/B",
                        help="Base directory containing tree captures")
    parser.add_argument("--target", type=str, default="marker_captures",
                        help="Target subdirectory containing the captures to train on (default: marker_captures)")
    parser.add_argument("--stl-path", type=str, default="helios2DepthMarker.stl",
                        help="Path to STL blueprint of the marker")
    parser.add_argument("--n-trials", type=int, default=200,
                        help="Number of Optuna trials")
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Parallel Optuna workers")
    parser.add_argument("--archive", action="store_true",
                        help="WARNING: If set, copies ~13GB of training data into the results folder")
    args = parser.parse_args()

    print("=" * 60)
    print("   Starting END-TO-END TEASER++ Pipeline")
    print("=" * 60)
    print(f"Base Directory: {args.base_dir}")
    print(f"Target Folder:  {args.target}")
    print(f"STL Blueprint:  {args.stl_path}")
    print(f"Trials:         {args.n_trials}")
    print(f"Jobs:           {args.n_jobs}")
    print(f"Archiving:      {args.archive}")
    
    # 1. OPTIMIZATION PHASE
    opt_cmd = [
        "uv", "run", "TeaserOptimizer.py",
        "--base-dir", args.base_dir,
        "--target", args.target,
        "--stl-path", args.stl_path,
        "--n-trials", str(args.n_trials),
        "--n-jobs", str(args.n_jobs)
    ]
    run_cmd(opt_cmd, "OPTIMIZATION")
    
    # After optimization, the script generates a new results folder.
    # We find the most recently created results folder to know where our outputs are.
    time.sleep(1) # Small pause to ensure file system sync
    dirs = [d for d in glob.glob(f"results_trials{args.n_trials}_trees*") if os.path.isdir(d)]
    if not dirs:
        print("\n[!] Could not find the generated results directory. Aborting.")
        sys.exit(1)
        
    out_dir = max(dirs, key=os.path.getmtime)
    print(f"\n[i] Detected output directory: {out_dir}")
    
    params_json = os.path.join(out_dir, "teaser_best_params.json")
    split_json = os.path.join(out_dir, "teaser_best_params_split.json")
    val_csv = os.path.join(out_dir, "evaluation_val.csv")
    test_csv = os.path.join(out_dir, "evaluation_test.csv")
    
    # 2. VALIDATION EVALUATION PHASE
    val_cmd = [
        "uv", "run", "TeaserEvaluator.py",
        "--base-dir", args.base_dir,
        "--params-json", params_json,
        "--split-type", "val",
        "--out-csv", val_csv
    ]
    run_cmd(val_cmd, "VALIDATION EVALUATION")
    
    # 3. TEST EVALUATION PHASE
    test_cmd = [
        "uv", "run", "TeaserEvaluator.py",
        "--base-dir", args.base_dir,
        "--params-json", params_json,
        "--split-type", "test",
        "--out-csv", test_csv
    ]
    run_cmd(test_cmd, "TEST EVALUATION")
    
    # 4. BASELINE COMPARISON PHASE
    baseline_csv = "Archive_Filtered/helios/AboutTEASER_and_ICP__perTree_Voxel002_After.csv"
    if os.path.exists(baseline_csv):
        comp_cmd = [
            "uv", "run", "compare_baseline.py",
            "--old-csv", baseline_csv,
            "--new-csv", test_csv
        ]
        run_cmd(comp_cmd, "BASELINE COMPARISON")
    else:
        print(f"\n[!] Skipping baseline comparison: could not find {baseline_csv}")
        
    # 5. ARCHIVING PHASE
    if args.archive:
        arch_cmd = [
            "uv", "run", "archive_training_data.py",
            "--split-json", split_json
        ]
        run_cmd(arch_cmd, "ARCHIVING TRAINING DATA")
    else:
        print("\n" + "=" * 60)
        print("   PHASE: ARCHIVING TRAINING DATA (SKIPPED)")
        print("=" * 60)
        print("Archiving skipped because --archive flag was not provided.")
        
    print("\n" + "=" * 60)
    print(f"   PIPELINE COMPLETION")
    print("=" * 60)
    print(f"All operations finished successfully! Your results are in: {out_dir}")

if __name__ == "__main__":
    main()
