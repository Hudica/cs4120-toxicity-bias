"""Shared evaluation script for all three methods (TF-IDF+LR, DistilBERT, Llama Guard 3).

Every method produces a continuous toxicity score in [0, 1] per comment
(LR: predicted probability; DistilBERT: softmax P(toxic); Llama Guard: probability of
the "Unsafe" decision token, renormalized over {Safe, Unsafe}).

SHARED THRESHOLD PROTOCOL (addresses grader feedback: "tune thresholds the same way
for all three methods, since that directly changes your fairness numbers"):
  1. Each method scores the SAME tuning set: splits/val_tune_3000.csv, 3,000 val
     comments sampled uniformly at random (seed 42), i.e. the natural class/identity
     distribution. The fixed, seeded set is small enough for Llama Guard too.
  2. tune_threshold() picks the threshold t that maximizes macro-F1 on that set,
     searching every distinct score value (predict toxic iff score >= t);
     ties are broken by the threshold closest to 0.5.
  3. That single t is frozen and applied unchanged to every test evaluation
     (full test set and the 3,000-comment subsample). No per-identity thresholds,
     no tuning on test.
  Threshold-free metrics (AUROC, subgroup/BPSN/BNSP AUC) do not depend on t.

GROUPS FOR WORST-GROUP ACCURACY: the 16 (identity x label) groups used by WILDS
CivilComments (8 identities x {non-toxic, toxic}); a comment mentioning several
identities belongs to several groups. The two "no identity mentioned" groups are
reported separately (none_nontoxic / none_toxic) but are NOT part of the minimum,
to stay comparable with WILDS.

BIAS AUCs (Borkan et al., 2019), for each identity g, with background = comments
not mentioning g:
  subgroup AUC = AUC on comments mentioning g
  BPSN AUC     = AUC on (background toxic) U (subgroup non-toxic)
  BNSP AUC     = AUC on (background non-toxic) U (subgroup toxic)

CLI:
  python evaluate.py --preds preds/m1_test.csv --threshold 0.62 --out results/x.json
  python evaluate.py --preds preds/m1_val.csv --tune-only        # prints threshold
  The predictions CSV needs columns: id, score, split (split is used to filter with --split).
  Optional --subsample splits/test_subsample_3000_PROVISIONAL.csv restricts to those ids.
"""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score

from data import IDENTITIES


def _auc(y, s):
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def tune_threshold(y_true, scores):
    """Shared rule: threshold maximizing macro-F1 (predict toxic iff score >= t)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s)
    s_sorted, y_sorted = s[order], y[order]
    P, N = y.sum(), len(y) - y.sum()
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    # only evaluate at the last index of each distinct score (threshold = that score)
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tp, fp, thr = tp[last], fp[last], s_sorted[last]
    fn, tn = P - tp, N - fp
    f1_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    macro = (f1_pos + f1_neg) / 2
    best = macro.max()
    cand = np.where(np.isclose(macro, best))[0]
    i = cand[np.argmin(np.abs(thr[cand] - 0.5))]
    return float(thr[i]), float(macro[i])


def evaluate(y_true, scores, identities, threshold):
    """identities: DataFrame or array (n x 8) of 0/1, columns in IDENTITIES order."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    I = identities[IDENTITIES].values if isinstance(identities, pd.DataFrame) else np.asarray(identities)
    pred = (s >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
    out = {
        "n": int(len(y)), "n_toxic": int(y.sum()), "threshold": float(threshold),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "auroc": _auc(y, s),
        "toxic_precision": float(p[0]), "toxic_recall": float(r[0]), "toxic_f1": float(f[0]),
        "accuracy": float((pred == y).mean()),
        "fpr_overall": float(pred[y == 0].mean()) if (y == 0).any() else None,
    }
    groups, per_id = {}, {}
    for j, g in enumerate(IDENTITIES):
        m = I[:, j] == 1
        bg = ~m
        for lab, name in ((0, "nontoxic"), (1, "toxic")):
            gm = m & (y == lab)
            groups[f"{g}_{name}"] = {"n": int(gm.sum()),
                                     "acc": float((pred[gm] == y[gm]).mean()) if gm.any() else None}
        neg = m & (y == 0)
        bpsn = (bg & (y == 1)) | neg
        bnsp = (bg & (y == 0)) | (m & (y == 1))
        per_id[g] = {
            "n": int(m.sum()), "n_nontoxic": int(neg.sum()),
            "fpr": float(pred[neg].mean()) if neg.any() else None,
            "subgroup_auc": _auc(y[m], s[m]),
            "bpsn_auc": _auc(y[bpsn], s[bpsn]),
            "bnsp_auc": _auc(y[bnsp], s[bnsp]),
        }
    none = I.sum(axis=1) == 0
    for lab, name in ((0, "nontoxic"), (1, "toxic")):
        gm = none & (y == lab)
        out[f"none_{name}"] = {"n": int(gm.sum()),
                               "acc": float((pred[gm] == y[gm]).mean()) if gm.any() else None}
    valid = {k: v for k, v in groups.items() if v["acc"] is not None}
    worst = min(valid, key=lambda k: valid[k]["acc"])
    out["worst_group_acc"] = valid[worst]["acc"]
    out["worst_group"] = worst
    out["groups"] = groups
    out["per_identity"] = per_id
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="CSV with columns id, score, split")
    ap.add_argument("--split", default=None, help="keep only rows with this split value")
    ap.add_argument("--subsample", default=None, help="CSV of ids to restrict to")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--tune-only", action="store_true", help="print shared-protocol threshold and exit")
    ap.add_argument("--out", default=None, help="output metrics JSON")
    a = ap.parse_args()
    from data import load_civilcomments
    preds = pd.read_csv(a.preds)
    if a.split:
        preds = preds[preds["split"] == a.split]
    if a.subsample:
        preds = preds[preds["id"].isin(pd.read_csv(a.subsample)["id"])]
    df = load_civilcomments().drop(columns=["text"])
    m = preds.merge(df.drop(columns=["split"]), on="id", how="inner")
    if a.tune_only:
        t, f = tune_threshold(m["y"], m["score"])
        print(json.dumps({"threshold": t, "macro_f1_at_t": f, "n": len(m)}))
        return
    if a.threshold is None:
        ap.error("--threshold is required (get it with --tune-only on splits/val_tune_3000.csv)")
    res = evaluate(m["y"].values, m["score"].values, m[IDENTITIES], a.threshold)
    txt = json.dumps(res, indent=2)
    if a.out:
        open(a.out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
