"""Train Method 1 and rebuild the comparison for every method that has predictions.

    python run_all.py                 # train Method 1 on 100%, 25% and 5%; score saved preds; write tables
    python run_all.py --quick         # train Method 1 on 5% only, then the same scoring and tables
    python run_all.py --eval-only     # do not train; rescore preds/ and rebuild tables and figures

The 3,000-comment test subsample is splits/test_subsample_3000.csv when that file
exists, and splits/test_subsample_3000_PROVISIONAL.csv otherwise. Point at a
different id list with --test-subsample. After the official list is in place,
`python run_all.py --eval-only` recomputes Method 1 from its saved test scores
and scores Method 2 / Method 3 from preds/m2_*.csv and preds/m3_*.csv.

Steps:
  1. Download the dataset into data/ if it is missing (about 273 MB, once).
  2. Build the evaluation subsamples in splits/ if they are missing (they are committed).
  3. Unless --eval-only: train Method 1 (method1_tfidf_lr.py).
  4. Score whichever of Method 2 and Method 3 have prediction files.
  5. Recompute Method 1's subsample metrics when the id list changed.
  6. Full training run only: Method 1 error analysis (needs the 100% model).
  7. Write results/main_results.md and figures/ for every method that has metrics.
"""
import argparse
import json
import os
import time

import error_analysis
import evaluate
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
        path = os.path.join(HERE, "results", f"m1_f{pct}_metrics.json")
        if not os.path.exists(path):
            print(f"{pct:>9}% | (no metrics file)")
            continue
        with open(path, encoding="utf-8") as f:
            r = json.load(f)["test_full"]
        print(f"{pct:>9}% | {r['macro_f1']:8.3f} | {r['auroc']:6.3f} | {r['worst_group_acc']:.3f} ({r['worst_group']})")


def main():
    ap = argparse.ArgumentParser(description="Train Method 1 and build the comparison tables.")
    ap.add_argument("--quick", action="store_true", help="train Method 1 on 5%% of the data only")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training; score prediction files already in preds/ and rebuild tables")
    ap.add_argument("--test-subsample", default=None,
                    help="CSV of test ids (column: id) for the 3k subsample")
    args = ap.parse_args()
    if args.quick and args.eval_only:
        ap.error("pass only one of --quick and --eval-only")
    if args.test_subsample:
        if not os.path.exists(args.test_subsample):
            ap.error(f"not found: {args.test_subsample}")
        evaluate.set_test_subsample(args.test_subsample)
    fractions = [0.05] if args.quick else [1.0, 0.25, 0.05]
    start = time.time()

    download_dataset()
    df = load_civilcomments()  # loaded once and shared by all steps
    if not all(os.path.exists(os.path.join(HERE, "splits", f)) for f in SPLIT_FILES):
        make_subsample.main(df)
    if not args.eval_only:
        method1_tfidf_lr.main(fractions, df)
    notes = evaluate.score_saved_methods(df)
    refreshed = evaluate.refresh_m1_subsample(df)
    if refreshed:
        print("recomputed Method 1 subsample metrics for:", ", ".join(refreshed))
    if not args.eval_only and not args.quick:
        error_analysis.main(df=df)
    make_figures_tables.main(df)
    if not args.eval_only:
        print_results(fractions)
    if notes:
        print("\nPlug-in status")
        for note in notes:
            print(" ", note)
    print(f"\nTest subsample: {evaluate.test_subsample_path()}")
    print(f"Done in {(time.time() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
