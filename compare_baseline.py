import argparse
import csv
import ast
import json
import os
import sys

def parse_old_csv(filepath):
    old_data = {}
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            tree = row['tree']
            # Safely parse the stringified lists
            try:
                # Some lists might be stored like "[0.8, 0.9]"
                teaser_fitness = ast.literal_eval(row['teaser_fitness'])
                teaser_rmse = ast.literal_eval(row['teaser_inlier_rmse'])
                icp_fitness = ast.literal_eval(row['icp_fitness'])
            except (ValueError, SyntaxError):
                continue
            
            # Store in dictionary with list index as implicit pair index
            old_data[tree] = {
                'teaser_fitness': teaser_fitness,
                'teaser_rmse': teaser_rmse,
                'icp_fitness': icp_fitness
            }
    return old_data

def main():
    parser = argparse.ArgumentParser(description="Compare Optimized Evaluation with Old Baseline CSV")
    parser.add_argument("--old-csv", type=str, required=True, help="Path to the original baseline CSV (e.g. AboutTEASER_and_ICP__perTree_Voxel002_After.csv)")
    parser.add_argument("--new-csv", type=str, required=True, help="Path to the new evaluation CSV (e.g. final_evaluation.csv)")
    args = parser.parse_args()

    if not os.path.exists(args.old_csv):
        print(f"Old CSV not found: {args.old_csv}")
        sys.exit(1)
    if not os.path.exists(args.new_csv):
        print(f"New CSV not found: {args.new_csv}")
        sys.exit(1)

    old_data = parse_old_csv(args.old_csv)
    
    total_pairs = 0
    improved_fitness = 0
    worsened_fitness = 0
    improved_rmse = 0
    
    # We need to map the flat new_csv rows back to the indexed old_csv rows
    # We will keep a counter for each tree
    tree_pair_idx = {}

    print(f"Comparing New ({args.new_csv}) vs Old ({args.old_csv})...")

    with open(args.new_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            tree = row['tree']
            pair = row['capture_pair']
            
            if tree not in old_data:
                continue
                
            if tree not in tree_pair_idx:
                tree_pair_idx[tree] = 0
                
            idx = tree_pair_idx[tree]
            tree_pair_idx[tree] += 1
            
            if idx >= len(old_data[tree]['teaser_fitness']):
                continue # Mismatch in counts
                
            old_fitness = old_data[tree]['teaser_fitness'][idx]
            old_rmse = old_data[tree]['teaser_rmse'][idx]
            
            try:
                new_fitness = float(row['opt_fitness'])
                new_rmse = float(row['opt_rmse'])
            except ValueError:
                continue

            total_pairs += 1
            
            if new_fitness > old_fitness + 0.01:
                improved_fitness += 1
            elif new_fitness < old_fitness - 0.01:
                worsened_fitness += 1
                
            if new_rmse < old_rmse - 0.001:
                improved_rmse += 1

    if total_pairs == 0:
        print("No matching pairs found between the two CSVs.")
        sys.exit(1)
        
    print("=" * 60)
    print("                BASELINE COMPARISON")
    print("=" * 60)
    print(f"Total matching pairs evaluated: {total_pairs}")
    print(f"Pairs with IMPROVED Fitness (>1%):   {improved_fitness} ({(improved_fitness/total_pairs)*100:.1f}%)")
    print(f"Pairs with WORSENED Fitness (<1%):   {worsened_fitness} ({(worsened_fitness/total_pairs)*100:.1f}%)")
    print(f"Pairs with SAME Fitness:             {total_pairs - improved_fitness - worsened_fitness}")
    print(f"Pairs with IMPROVED RMSE:            {improved_rmse} ({(improved_rmse/total_pairs)*100:.1f}%)")
    print("=" * 60)

if __name__ == "__main__":
    main()
