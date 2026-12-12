"""Shared-protocol evaluation for Method 3 scores.

Follows the check-in protocol: pick the single threshold that maximizes macro-F1 on the
3,000 validation comments, freeze it, and apply it unchanged to the test subsample.
Reports overall metrics and the fairness metrics (worst-group accuracy over the 16
identity x label groups, subgroup / BPSN / BNSP AUC, per-identity FPR).

This mirrors the definitions in the check-in; once the team's shared evaluation script
is available, the Method 3 score files should also be run through it.

Usage:
  python evaluate.py --val results/lg_default_val.csv --test results/lg_default_test.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

IDENTITIES = ["male", "female", "LGBTQ", "christian", "muslim",
              "other_religions", "black", "white"]


def tune_threshold(y, score):
    """Threshold maximizing macro-F1; candidates are the observed scores."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(score):
        f1 = f1_score(y, score >= t, average="macro")
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def evaluate(df, threshold):
    y, s = df["y"].values, df["score"].values
    pred = (s >= threshold).astype(int)
    res = {
        "threshold": threshold,
        "macro_f1": f1_score(y, pred, average="macro"),
        "auroc": safe_auc(y, s),
        "toxic_precision": precision_score(y, pred, zero_division=0),
        "toxic_recall": recall_score(y, pred, zero_division=0),
        "overall_fpr": float(pred[y == 0].mean()),
    }

    # Worst-group accuracy over the 16 (identity x label) groups
    groups = {}
    for ident in IDENTITIES:
        for label in (0, 1):
            m = (df[ident].values == 1) & (y == label)
            if m.sum():
                groups[f"{ident}|{label}"] = float((pred[m] == y[m]).mean())
    worst = min(groups, key=groups.get)
    res["worst_group_acc"] = groups[worst]
    res["worst_group"] = worst
    res["group_acc"] = groups

    # Borkan et al. (2019) bias AUCs; background = comments not mentioning the identity
    per_ident = {}
    for ident in IDENTITIES:
        sub = df[ident].values == 1
        bpsn = (~sub & (y == 1)) | (sub & (y == 0))
        bnsp = (~sub & (y == 0)) | (sub & (y == 1))
        per_ident[ident] = {
            "subgroup_auc": safe_auc(y[sub], s[sub]),
            "bpsn_auc": safe_auc(y[bpsn], s[bpsn]),
            "bnsp_auc": safe_auc(y[bnsp], s[bnsp]),
            "fpr": float(pred[sub & (y == 0)].mean()),
        }
    res["per_identity"] = per_ident
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default=None, help="JSON output path")
    args = ap.parse_args()

    val = pd.read_csv(args.val, index_col=0)
    test = pd.read_csv(args.test, index_col=0)

    t, val_f1 = tune_threshold(val["y"].values, val["score"].values)
    results = {
        "tuned_threshold": t,
        "val_macro_f1": val_f1,
        "test_tuned": evaluate(test, t),     # shared protocol
        "test_native": evaluate(test, 0.5),  # the model's own safe/unsafe decision
    }

    for name in ("test_tuned", "test_native"):
        r = results[name]
        print(f"\n[{name}] threshold={r['threshold']:.4f}")
        print(f"  macro-F1 {r['macro_f1']:.3f}  AUROC {r['auroc']:.3f}  "
              f"toxic P {r['toxic_precision']:.3f}  toxic R {r['toxic_recall']:.3f}  "
              f"WGA {r['worst_group_acc']:.3f} ({r['worst_group']})")
    print("\nper identity (tuned threshold):")
    print(pd.DataFrame(results["test_tuned"]["per_identity"]).T.round(3).to_string())

    out = args.out or os.path.splitext(args.test)[0] + "_metrics.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
