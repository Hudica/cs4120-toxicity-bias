"""Converts the group repo's shared evaluation splits into Method 3's data format.

The group repo (../splits/) lists comment ids for:
  val_tune_3000.csv                     shared threshold-tuning set (uniform val sample)
  test_subsample_3000_PROVISIONAL.csv   shared identity-oversampled test subsample
Method 3 keeps its own pipeline (train / dev_4k / val_3k) and uses these two files only
for the reported numbers: the threshold is re-tuned on val_tune_3000 (shared protocol)
and the test subsample is scored once. dev_4k shares 292 comments with val_tune_3000;
this small overlap between the fusion fit and threshold tuning is accepted.

Writes data/shared_val_tune.csv and data/shared_test_sub.csv (same columns as val_3k.csv,
indexed by the WILDS row index, plus the WILDS comment id).

Usage:
  python shared_splits.py
"""
import argparse
import os

import pandas as pd

from prepare_data import IDENTITIES, load_wilds_csv

FILES = {"shared_val_tune": "val_tune_3000.csv",
         "shared_test_sub": "test_subsample_3000_PROVISIONAL.csv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wilds-csv", default="../data/all_data_with_identities.csv")
    ap.add_argument("--repo-splits", default="../splits")
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = load_wilds_csv(args.wilds_csv)
    keep = ["id", "comment_text", "toxicity", "y", "identity_any"] + IDENTITIES
    for name, f in FILES.items():
        ids = pd.read_csv(os.path.join(args.repo_splits, f))["id"]
        sub = df[df["id"].isin(ids)]
        assert len(sub) == len(ids), (name, len(sub), len(ids))
        sub[keep].to_csv(os.path.join(args.out_dir, f"{name}.csv"))
        print(f"{name}: {len(sub)} comments, {sub['y'].mean():.1%} toxic, "
              f"{sub['identity_any'].mean():.0%} mention an identity")


if __name__ == "__main__":
    main()
