"""Run the whole Method 1 pipeline end to end (CPU only).

    python run_all.py            # full run: 100%, 25% and 5% of the training data
    python run_all.py --quick    # quick check: 5% of the training data only

Steps:
  1. Download the dataset into data/ if it is missing (about 273 MB, once).
  2. Build the evaluation subsamples in splits/ if they are missing (they are committed).
  3. Train and evaluate Method 1 (method1_tfidf_lr.py) -> preds/, results/m1_f*_metrics.json
  4. Full run only: error analysis and the results tables / figures (both use the 100% model).
  5. Print the full-test-set results table.
"""
import argparse
import json
import os
import time

import error_analysis
import make_figures_tables
import make_subsample
import method1_tfidf_lr
from data import download_dataset, load_civilcomments

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_FILES = ["test_subsample_3000_PROVISIONAL.csv", "val_subsample_3000_PROVISIONAL.csv", "val_tune_3000.csv"]


def print_results(fractions):
    """Print macro-F1 / AUROC / worst-group accuracy on the full test set."""
    print("\nMethod 1 (TF-IDF + LR), full test set")
    print(f"{'Train data':>10} | {'Macro-F1':>8} | {'AUROC':>6} | Worst-group acc")
    for frac in fractions:
        pct = int(round(frac * 100))
        with open(os.path.join(HERE, "results", f"m1_f{pct}_metrics.json"), encoding="utf-8") as f:
            r = json.load(f)["test_full"]
        print(f"{pct:>9}% | {r['macro_f1']:8.3f} | {r['auroc']:6.3f} | {r['worst_group_acc']:.3f} ({r['worst_group']})")


def main():
    ap = argparse.ArgumentParser(description="Run the Method 1 pipeline.")
    ap.add_argument("--quick", action="store_true", help="train on 5%% of the data only (a few minutes)")
    quick = ap.parse_args().quick
    fractions = [0.05] if quick else [1.0, 0.25, 0.05]
    start = time.time()

    download_dataset()
    df = load_civilcomments()  # loaded once and shared by all steps
    if not all(os.path.exists(os.path.join(HERE, "splits", f)) for f in SPLIT_FILES):
        make_subsample.main(df)
    method1_tfidf_lr.main(fractions, df)
    if not quick:
        error_analysis.main(df=df)
        make_figures_tables.main(df)

    print_results(fractions)
    print(f"\nDone in {(time.time() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
