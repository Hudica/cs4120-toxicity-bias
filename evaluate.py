"""Shared evaluation for all three methods (TF-IDF+LR, DistilBERT, Llama Guard 3).

Every method produces a continuous toxicity score in [0, 1] per comment
(LR: predicted probability; DistilBERT: softmax P(toxic); Llama Guard: probability of
the "Unsafe" decision token, renormalized over {Safe, Unsafe}).

SHARED THRESHOLD PROTOCOL (the same rule for every method, because the threshold
changes the fairness numbers):
  1. Score the SAME tuning set: splits/val_tune_3000.csv, 3,000 val comments drawn
     uniformly at random (seed 42). This is not the identity-oversampled val subsample.
  2. tune_threshold() picks the threshold t that maximizes macro-F1 on that set
     (predict toxic iff score >= t), searching every distinct score value.
     Ties go to the threshold closest to 0.5.
  3. That single t is frozen and applied to every test evaluation (full test set
     and the 3,000-comment subsample). No per-identity thresholds, no tuning on test.
  Threshold-free metrics (AUROC, subgroup/BPSN/BNSP AUC) do not depend on t.

TEST SUBSAMPLE. The shared 3,000-comment test list is
splits/test_subsample_3000_PROVISIONAL.csv (one column, id). It over-samples
identity mentions, so those metrics are compared across methods. Method 1 and
Method 2 are also scored on the full test set. Evaluation uses
splits/test_subsample_3000.csv when that file exists (same column). Override either file with
--test-subsample or the TEST_SUBSAMPLE environment variable.

PREDICTION FILES. Method 2 and Method 3 are scored from the CSVs in preds/.
Method 1 writes its own prediction files when it trains.

  Columns: id, score, split
    id     CivilComments comment id
    score  P(toxic) in [0, 1], higher = more toxic
    split  "val" or "test" (optional if the filename contains val or test)

  preds/m2_val.csv or preds/m2_val_tune.csv    validation scores (the tuning ids)
  preds/m2_test.csv                            full test split, when it was scored
  preds/m2_test_sub.csv                        subsample only, when the full test was not
  preds/m2.csv                                 one file with both splits is also fine
  preds/m2_meta.json                           optional: method, n_train, cost
                                               (see score_method). Same names for m3_.

  python evaluate.py --method m3
  python evaluate.py --preds preds/m1_f100_val.csv --tune-only
  python evaluate.py --preds preds/m1_f100_test.csv --split test --threshold 0.698 --out results/x.json

GROUPS FOR WORST-GROUP ACCURACY: the 16 (identity x label) groups used by WILDS
CivilComments (8 identities x {non-toxic, toxic}). A comment that mentions several
identities belongs to several groups. The two "no identity mentioned" groups are
reported separately (none_nontoxic / none_toxic) and are not part of the minimum,
so the number stays comparable with WILDS.

BIAS AUCs (Borkan et al., 2019), for each identity g, with background = comments
not mentioning g:
  subgroup AUC = AUC on comments mentioning g
  BPSN AUC     = AUC on (background toxic) U (subgroup non-toxic)
  BNSP AUC     = AUC on (background non-toxic) U (subgroup toxic)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score

from data import IDENTITIES

HERE = os.path.dirname(os.path.abspath(__file__))
VAL_TUNE_CSV = os.path.join(HERE, "splits", "val_tune_3000.csv")
TEST_SUBSAMPLE_OFFICIAL = os.path.join(HERE, "splits", "test_subsample_3000.csv")
TEST_SUBSAMPLE_PROVISIONAL = os.path.join(HERE, "splits", "test_subsample_3000_PROVISIONAL.csv")
# A file that misses a handful of ids (the loader drops 2 empty comments) still counts.
# A file scored on a different 3,000-id list does not.
COVERAGE_MIN = 0.9
# Method 2 and Method 3 are scored from preds/. Method 1 writes its own files.
SCORE_PREFIXES = ("m2", "m3")
M1_PREFIXES = ("m1_f100", "m1_f25", "m1_f5")
DEFAULT_METHOD = {"m2": "Fine-tuned DistilBERT", "m3": "Llama Guard 3 8B"}
# Replaced whenever a method is re-scored, so a stale block cannot outlive a new subsample.
EVAL_DROP = {
    "threshold", "threshold_rule", "val_tune_macro_f1", "val_tune_coverage",
    "test_full", "test_full_note",
    "test_subsample_3000", "test_subsample_3000_PROVISIONAL",
    "test_subsample_note", "test_subsample_file",
    "test_subsample_provisional", "test_subsample_coverage",
}

_test_subsample_override = None


def R(*parts):
    """Path relative to the repo folder."""
    return os.path.join(HERE, *parts)


def _rel(path):
    """Repo-relative path when it stays inside the repo; otherwise the absolute path."""
    path = os.path.abspath(path)
    rel = os.path.relpath(path, HERE)
    if rel.startswith(".."):
        return path
    return rel.replace("\\", "/")


def set_test_subsample(path):
    """Use this id list for the rest of the process (the --test-subsample flag)."""
    global _test_subsample_override
    _test_subsample_override = path


def test_subsample_path(explicit=None):
    """CSV of test ids for the shared 3,000-comment subsample.

    Resolution order: explicit argument, set_test_subsample(), TEST_SUBSAMPLE,
    splits/test_subsample_3000.csv if it exists, otherwise
    splits/test_subsample_3000_PROVISIONAL.csv.
    """
    if explicit:
        return explicit
    if _test_subsample_override:
        return _test_subsample_override
    env = os.environ.get("TEST_SUBSAMPLE")
    if env:
        return env
    if os.path.exists(TEST_SUBSAMPLE_OFFICIAL):
        return TEST_SUBSAMPLE_OFFICIAL
    return TEST_SUBSAMPLE_PROVISIONAL


def subsample_is_provisional(path=None):
    return "PROVISIONAL" in os.path.basename(path or test_subsample_path())


def recorded_subsample_file(meta):
    """Which id list a metrics file was computed on, if we can tell."""
    if not meta:
        return None
    if meta.get("test_subsample_file"):
        return meta["test_subsample_file"]
    # Older metrics files stored the subsample block under this key.
    if "test_subsample_3000_PROVISIONAL" in meta and "test_subsample_3000" not in meta:
        return "splits/test_subsample_3000_PROVISIONAL.csv"
    return None


def subsample_metrics_stale(meta, sub_path=None):
    """True when `meta` was not computed on the subsample path we would use now."""
    recorded = recorded_subsample_file(meta)
    if recorded is None:
        return True
    return os.path.normpath(recorded) != os.path.normpath(_rel(sub_path or test_subsample_path()))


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
    # Several thresholds can tie on macro-F1; take the one closest to 0.5.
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
        # BPSN: background toxic plus this identity's non-toxic comments.
        # BNSP: background non-toxic plus this identity's toxic comments.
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
    # Worst-group accuracy is the lowest accuracy among the 16 identity x label groups.
    valid = {k: v for k, v in groups.items() if v["acc"] is not None}
    worst = min(valid, key=lambda k: valid[k]["acc"])
    out["worst_group_acc"] = valid[worst]["acc"]
    out["worst_group"] = worst
    out["groups"] = groups
    out["per_identity"] = per_id
    return out


def metrics_json_path(prefix):
    return R("results", f"{prefix}_metrics.json")


def prediction_files(prefix):
    """preds/<prefix>.csv and preds/<prefix>_*.csv, in a stable order.

    Files whose names contain 'sub' come last, so a full-split file wins when the
    same comment was scored twice.
    """
    d = R("preds")
    if not os.path.isdir(d):
        return []
    found = []
    for name in os.listdir(d):
        if not name.endswith(".csv"):
            continue
        stem = name[:-4]
        if stem == prefix or stem.startswith(prefix + "_"):
            found.append(os.path.join(d, name))
    return sorted(found, key=lambda p: ("sub" in os.path.basename(p).lower(), p))


def _infer_split(path):
    low = os.path.basename(path).lower()
    has_val, has_test = "val" in low, "test" in low
    if has_val and not has_test:
        return "val"
    if has_test and not has_val:
        return "test"
    raise SystemExit(
        f"{path} has no split column, and the filename does not say whether it is val or test. "
        "Add a split column with values val or test.")


def _load_prediction_files(paths):
    frames = []
    for p in paths:
        raw = pd.read_csv(p)
        missing = [c for c in ("id", "score") if c not in raw.columns]
        if missing:
            raise SystemExit(
                f"{p} is missing column(s) {missing}. Prediction CSVs need id, score, and split. "
                "score is P(toxic) in [0, 1]; split is val or test.")
        part = pd.DataFrame({
            "id": pd.to_numeric(raw["id"], errors="coerce"),
            "score": pd.to_numeric(raw["score"], errors="coerce"),
            "split": raw["split"].astype(str).str.strip() if "split" in raw.columns else _infer_split(p),
        })
        n_before = len(part)
        part = part.dropna(subset=["id", "score"])
        if len(part) < n_before:
            print(f"warning: {os.path.basename(p)} dropped {n_before - len(part)} rows with a missing id or score")
        part["id"] = part["id"].astype(np.int64)
        frames.append(part)
    if not frames:
        return pd.DataFrame(columns=["id", "score", "split"])
    allp = pd.concat(frames, ignore_index=True)
    dup = allp.duplicated(["id", "split"], keep="first")
    if dup.any():
        print(f"warning: dropped {int(dup.sum())} duplicate prediction rows "
              "(kept the fuller file when a subsample file repeats those ids)")
    return allp.loc[~dup, ["id", "score", "split"]].reset_index(drop=True)


def _label_frame(df):
    cols = ["id", "split", "y"] + IDENTITIES
    out = df[cols].copy()
    out["id"] = out["id"].astype(np.int64)
    return out


def _read_ids(path):
    return set(pd.read_csv(path)["id"].astype(np.int64))


def _load_json(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _brief(block):
    if not block:
        return "n/a"
    return (f"macroF1={block['macro_f1']:.4f} AUROC={block['auroc']:.4f} "
            f"WGA={block['worst_group_acc']:.4f} ({block['worst_group']})")


def score_method(prefix, df, out_path=None):
    """Tune on val_tune_3000 and write results/<prefix>_metrics.json from preds/<prefix>_*.csv.

    An existing metrics file keeps its non-metric fields (method name, cost, LoRA
    settings, data-efficiency curve). preds/<prefix>_meta.json fills those in when
    the metrics file does not already have them. Keys read by the results table:
      method, n_train,
      cost.train_seconds_featurize_plus_final_fit, cost.batch_latency_ms_per_comment.
    Returns the written dict, or None when the files cannot be scored.
    """
    paths = prediction_files(prefix)
    if not paths:
        print(f"{prefix}: no prediction files under preds/{prefix}_*.csv")
        return None
    preds = _load_prediction_files(paths)
    if preds.empty:
        print(f"{prefix}: prediction files are empty")
        return None
    labels = _label_frame(df)
    tune_ids = _read_ids(VAL_TUNE_CSV)
    sub_path = test_subsample_path()
    sub_ids = _read_ids(sub_path)
    provisional = subsample_is_provisional(sub_path)
    rel = _rel(sub_path)

    weird = sorted(set(preds["split"]) - {"val", "test"})
    if weird:
        print(f"warning: {prefix} has split values {weird}; only 'val' and 'test' are used")
    scores = preds["score"]
    if len(scores) and (scores.min() < -0.01 or scores.max() > 1.01):
        print(f"warning: {prefix} scores fall outside [0, 1] "
              f"(min {scores.min():.3f}, max {scores.max():.3f})")

    val_tune = preds[(preds["split"] == "val") & (preds["id"].isin(tune_ids))].drop_duplicates("id")
    merged_val = val_tune.merge(labels.drop(columns=["split"]), on="id", how="inner")
    if len(merged_val) < COVERAGE_MIN * len(tune_ids):
        print(f"{prefix}: validation scores cover {len(merged_val)}/{len(tune_ids)} ids in "
              f"splits/val_tune_3000.csv. Add preds/{prefix}_val.csv or preds/{prefix}_val_tune.csv.")
        return None
    thr, f_at = tune_threshold(merged_val["y"].values, merged_val["score"].values)

    n_test = int((labels["split"] == "test").sum())
    test_rows = labels.loc[labels["split"] == "test", ["id", "y"] + IDENTITIES]
    test_u = preds[preds["split"] == "test"].drop_duplicates("id")
    test_m = test_u.merge(test_rows, on="id", how="inner")
    computed = {
        "threshold": thr,
        "threshold_rule": "max macro-F1 on splits/val_tune_3000.csv (shared protocol)",
        "val_tune_macro_f1": f_at,
        "val_tune_coverage": f"{len(merged_val)}/{len(tune_ids)}",
        "test_subsample_file": rel,
        "test_subsample_provisional": bool(provisional),
    }
    # Full-test row needs scores for almost every test comment. A short file leaves that row unscored.
    if len(test_m) >= COVERAGE_MIN * n_test:
        computed["test_full"] = evaluate(test_m["y"].values, test_m["score"].values, test_m[IDENTITIES], thr)
    else:
        computed["test_full_note"] = (
            f"no full-test predictions ({len(test_m)} rows matched the test split of {n_test}). "
            f"Add preds/{prefix}_test.csv to fill this row.")

    sub_m = test_u[test_u["id"].isin(sub_ids)].merge(test_rows, on="id", how="inner")
    computed["test_subsample_coverage"] = f"{len(sub_m)}/{len(sub_ids)}"
    if sub_ids and len(sub_m) >= COVERAGE_MIN * len(sub_ids):
        computed["test_subsample_3000"] = evaluate(
            sub_m["y"].values, sub_m["score"].values, sub_m[IDENTITIES], thr)
    else:
        computed["test_subsample_note"] = (
            f"predictions cover {len(sub_m)}/{len(sub_ids)} ids in {rel}. "
            "Re-score this subsample and replace the test prediction file.")

    out_path = out_path or metrics_json_path(prefix)
    old = _load_json(out_path)
    extra = _load_json(R("preds", f"{prefix}_meta.json"))
    new = {k: v for k, v in old.items() if k not in EVAL_DROP}
    for k, v in extra.items():
        if k not in new or new[k] in (None, "", {}, []):
            new[k] = v
    new.update(computed)
    if not new.get("method"):
        new["method"] = DEFAULT_METHOD.get(prefix, prefix)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(new, f, indent=2)
    print(f"{prefix}: threshold={thr:.4f} on {computed['val_tune_coverage']} tune ids "
          f"(macro-F1 {f_at:.4f}); full test {_brief(computed.get('test_full'))}; "
          f"subsample {_brief(computed.get('test_subsample_3000'))} "
          f"[{computed['test_subsample_coverage']} of {rel}]")
    for key in ("test_full_note", "test_subsample_note"):
        if key in computed:
            print(f"  {computed[key]}")
    return new


def score_saved_methods(df):
    """Score Method 2 and Method 3 from the prediction files in preds/.

    Both are checked in. A missing file is reported and that method is left out of the table.
    Returns short status lines for the run log.
    """
    notes = []
    for prefix in SCORE_PREFIXES:
        if not prediction_files(prefix):
            notes.append(f"{prefix}: no preds/{prefix}_*.csv")
            continue
        meta = score_method(prefix, df)
        if meta is None:
            notes.append(f"{prefix}: prediction files were found but could not be scored")
        elif meta.get("test_subsample_note"):
            # A missing full-test file is already printed by score_method and shown as n/a.
            # A subsample gap is the one that hides the comparison, so it is listed here.
            notes.append(f"{prefix}: {meta['test_subsample_note']}")
    return notes


def refresh_m1_subsample(df):
    """Recompute Method 1's subsample block when the id list has changed.

    Uses the threshold frozen at training time and the saved full-test scores, so
    a different id list does not retrain Method 1. No-ops when the metrics
    file is already for the current id list. Returns the prefixes that were rewritten.
    """
    sub_path = test_subsample_path()
    sub_ids = _read_ids(sub_path)
    test_rows = _label_frame(df)
    test_rows = test_rows.loc[test_rows["split"] == "test", ["id", "y"] + IDENTITIES]
    updated = []
    for prefix in M1_PREFIXES:
        path = metrics_json_path(prefix)
        preds_path = R("preds", f"{prefix}_test.csv")
        if not (os.path.exists(path) and os.path.exists(preds_path)):
            continue
        meta = _load_json(path)
        if "threshold" not in meta or not subsample_metrics_stale(meta, sub_path):
            continue
        thr = meta["threshold"]
        scored = pd.read_csv(preds_path)
        scored["id"] = scored["id"].astype(np.int64)
        sub_m = scored[scored["id"].isin(sub_ids)].drop_duplicates("id").merge(test_rows, on="id", how="inner")
        for key in ("test_subsample_3000", "test_subsample_3000_PROVISIONAL", "test_subsample_note"):
            meta.pop(key, None)
        meta["test_subsample_file"] = _rel(sub_path)
        meta["test_subsample_provisional"] = bool(subsample_is_provisional(sub_path))
        meta["test_subsample_coverage"] = f"{len(sub_m)}/{len(sub_ids)}"
        if sub_ids and len(sub_m) >= COVERAGE_MIN * len(sub_ids):
            meta["test_subsample_3000"] = evaluate(
                sub_m["y"].values, sub_m["score"].values, sub_m[IDENTITIES], thr)
        else:
            meta["test_subsample_note"] = (
                f"predictions cover {len(sub_m)}/{len(sub_ids)} ids in {meta['test_subsample_file']}")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"{prefix}: subsample recomputed on {meta['test_subsample_file']} "
              f"({meta['test_subsample_coverage']}) at the frozen threshold {thr:.4f}")
        updated.append(prefix)
    return updated


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", default=None, help="CSV with columns id, score, split")
    ap.add_argument("--method", default=None,
                    help="score preds/<method>_*.csv with the shared protocol (m2, m3, or m1_f100)")
    ap.add_argument("--split", default=None, help="keep only rows with this split value")
    ap.add_argument("--subsample", default=None, help="with --preds: CSV of ids to restrict to")
    ap.add_argument("--test-subsample", default=None,
                    help="CSV of ids for the shared 3k test subsample (column: id)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--tune-only", action="store_true", help="print the shared-protocol threshold and exit")
    ap.add_argument("--out", default=None, help="output metrics JSON")
    a = ap.parse_args()
    if a.test_subsample:
        if not os.path.exists(a.test_subsample):
            ap.error(f"not found: {a.test_subsample}")
        set_test_subsample(a.test_subsample)
    from data import load_civilcomments
    if a.method:
        if a.preds:
            ap.error("pass either --method or --preds, not both")
        score_method(a.method, load_civilcomments(), out_path=a.out)
        return
    if not a.preds:
        ap.error("pass --preds or --method")
    preds = pd.read_csv(a.preds)
    if a.split:
        preds = preds[preds["split"] == a.split]
    if a.subsample:
        preds = preds[preds["id"].isin(pd.read_csv(a.subsample)["id"])]
    df = load_civilcomments().drop(columns=["text"])
    m = preds.merge(df.drop(columns=["split"]), on="id", how="inner")
    n_dropped = len(preds) - len(m)
    if n_dropped:
        print(f"warning: {n_dropped} prediction ids did not match the dataset and were dropped")
    if a.tune_only:
        t, f = tune_threshold(m["y"], m["score"])
        print(json.dumps({"threshold": t, "macro_f1_at_t": f, "n": len(m)}))
        return
    if a.threshold is None:
        ap.error("--threshold is required (get it with --tune-only on splits/val_tune_3000.csv)")
    res = evaluate(m["y"].values, m["score"].values, m[IDENTITIES], a.threshold)
    txt = json.dumps(res, indent=2)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
