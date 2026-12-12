"""Method 1: TF-IDF (word 1-2-grams + char 3-5-grams) + logistic regression.

Pipeline per training fraction (100%, 25%, 5% of the official train split, seed 42):
  1. Fit the two TF-IDF vocabularies + IDF on the training fraction (if the fraction
     has > FIT_CAP comments, on a seeded random FIT_CAP-comment subset of it, to keep
     memory low). Then transform ALL training comments of the fraction with them.
       word: ngram (1,2), min_df=3, max_features=200k, sublinear_tf, lowercase
       char: analyzer='char_wb', ngram (3,5), min_df=5, max_features=300k, sublinear_tf
  2. LogisticRegression(class_weight='balanced', solver='lbfgs'), C in {0.25, 1, 4},
     chosen by AUROC on the FULL val split.
  3. Shared threshold protocol (evaluate.tune_threshold on splits/val_tune_3000.csv).
  4. Evaluate on the full test split and on the 3,000-comment test subsample
     (official splits/test_subsample_3000.csv if present, else the provisional file).
Also records training time and inference latency (the cost axis of the comparison).

Usage: python method1_tfidf_lr.py [--fractions 1.0 0.25 0.05]
       (normally called through run_all.py)
Outputs: preds/m1_f{pct}_{val,test}.csv, results/m1_f{pct}_metrics.json,
         results/m1_top_features.csv (100% model only), results/m1_log.txt
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from data import load_civilcomments, get_split, IDENTITIES
from evaluate import VAL_TUNE_CSV, evaluate, test_subsample_path, tune_threshold

SEED = 42
C_GRID = [0.25, 1.0, 4.0]
FIT_CAP = 100_000   # max comments used to fit the TF-IDF vocabularies
CHUNK = 20_000      # comments transformed per batch (bounds memory)
HERE = os.path.dirname(os.path.abspath(__file__))


def R(*parts):
    """Path relative to the repo folder."""
    return os.path.join(HERE, *parts)


class Featurizer:
    """Word + character TF-IDF features, concatenated into one sparse matrix."""

    def __init__(self):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000,
                                    sublinear_tf=True, dtype=np.float32)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                                    max_features=300_000, sublinear_tf=True, dtype=np.float32)

    def fit(self, texts):
        self.word.fit(texts)
        self.char.fit(texts)
        return self

    def transform_chunk(self, texts):
        X = sp.hstack([self.word.transform(texts), self.char.transform(texts)], format="csr")
        return X.astype(np.float32)

    def transform(self, texts):
        """Transform in chunks into one preallocated float32 CSR matrix.

        Two passes (count non-zeros, then fill) so we never hold two copies of the
        full matrix; this keeps the 100% run at about 3 GB of RAM.
        """
        texts = list(texts)
        n = len(texts)
        nnz = sum(self.transform_chunk(texts[i:i + CHUNK]).nnz for i in range(0, n, CHUNK))
        data = np.empty(nnz, np.float32)
        idx = np.empty(nnz, np.int32)
        indptr = np.zeros(n + 1, np.int64)
        pos = 0
        for i in range(0, n, CHUNK):
            X = self.transform_chunk(texts[i:i + CHUNK])
            data[pos:pos + X.nnz] = X.data
            idx[pos:pos + X.nnz] = X.indices
            indptr[i + 1:i + 1 + X.shape[0]] = X.indptr[1:] + pos
            pos += X.nnz
        return sp.csr_matrix((data, idx, indptr), shape=(n, self.n_features))

    @property
    def n_features(self):
        return len(self.word.vocabulary_) + len(self.char.vocabulary_)

    def feature_names(self):
        return np.r_[["w:" + t for t in self.word.get_feature_names_out()],
                     ["c:" + t for t in self.char.get_feature_names_out()]]


def predict_scores(feat, clf, texts):
    """P(toxic) for each text, computed in chunks."""
    texts = list(texts)
    return np.concatenate([clf.predict_proba(feat.transform_chunk(texts[i:i + CHUNK]))[:, 1]
                           for i in range(0, len(texts), CHUNK)])


def run_fraction(df, frac, log):
    tag = f"f{int(round(frac * 100))}"
    tr = get_split(df, "train")
    if frac < 1.0:
        # Separate draw of this fraction (seed 42), redrawn for each fraction.
        tr = tr.sample(frac=frac, random_state=SEED).reset_index(drop=True)
    va, te = get_split(df, "val"), get_split(df, "test")
    log(f"[{tag}] train n={len(tr)}")

    # 1. Features
    t0 = time.time()
    fit_texts = tr["text"] if len(tr) <= FIT_CAP else tr["text"].sample(n=FIT_CAP, random_state=SEED)
    feat = Featurizer().fit(fit_texts)
    Xtr, ytr = feat.transform(tr["text"]), tr["y"].values
    t_feat = time.time() - t0
    log(f"[{tag}] features {Xtr.shape}, nnz={Xtr.nnz:,}, featurize {t_feat:.0f}s")
    Xva = feat.transform(va["text"])

    # 2. Pick C by AUROC on the full val split
    grid, models = {}, {}
    for C in C_GRID:
        t1 = time.time()
        clf = LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=3000, tol=1e-6)
        clf.fit(Xtr, ytr)
        fit_s = time.time() - t1
        auc = roc_auc_score(va["y"], clf.predict_proba(Xva)[:, 1])
        grid[C] = {"val_auroc": float(auc), "fit_seconds": fit_s, "n_iter": int(clf.n_iter_[0])}
        models[C] = clf
        log(f"[{tag}] C={C}: val AUROC={auc:.4f}, fit {fit_s:.0f}s, iters {clf.n_iter_[0]}")
    best_c = max(grid, key=lambda c: grid[c]["val_auroc"])
    clf = models[best_c]
    del models, Xtr
    va_s = clf.predict_proba(Xva)[:, 1]
    del Xva
    pd.DataFrame({"id": va["id"], "score": va_s, "split": "val"}).to_csv(R("preds", f"m1_{tag}_val.csv"), index=False)

    # 3. Shared threshold protocol: tune on the fixed 3,000-comment val sample only
    tune_ids = set(pd.read_csv(VAL_TUNE_CSV)["id"])
    m = va["id"].isin(tune_ids).values
    if int(m.sum()) < len(tune_ids):
        log(f"[{tag}] warning: scored {int(m.sum())} of {len(tune_ids)} shared tuning ids")
    thr, f_at = tune_threshold(va["y"].values[m], va_s[m])
    log(f"[{tag}] best C={best_c}; shared-protocol threshold={thr:.4f} (val_tune macro-F1 {f_at:.4f})")

    # 4. Test: score the full test split (timed), plus single-comment latency
    t2 = time.time()
    te_s = predict_scores(feat, clf, te["text"])
    batch_s = time.time() - t2
    pd.DataFrame({"id": te["id"], "score": te_s, "split": "test"}).to_csv(R("preds", f"m1_{tag}_test.csv"), index=False)
    single = []
    for txt in te["text"].sample(n=200, random_state=SEED):
        t3 = time.perf_counter()
        clf.predict_proba(feat.transform_chunk([txt]))
        single.append(time.perf_counter() - t3)
    res_full = evaluate(te["y"].values, te_s, te[IDENTITIES], thr)
    sub_path = test_subsample_path()
    sub_ids = set(pd.read_csv(sub_path)["id"])
    sm = te["id"].isin(sub_ids).values
    n_hit = int(sm.sum())
    sub_rel = os.path.relpath(sub_path, HERE).replace("\\", "/")
    if n_hit < 0.9 * len(sub_ids):
        log(f"[{tag}] warning: test predictions cover {n_hit}/{len(sub_ids)} ids in {sub_rel}")
    res_sub = evaluate(te["y"].values[sm], te_s[sm], te.loc[sm, IDENTITIES], thr) if n_hit else None

    meta = {
        "method": "TF-IDF (word 1-2 + char_wb 3-5) + LogisticRegression(class_weight=balanced)",
        "train_fraction": frac, "n_train": int(len(tr)), "n_features": int(feat.n_features),
        "C_grid": {str(k): v for k, v in grid.items()}, "best_C": best_c,
        "threshold": thr, "threshold_rule": "max macro-F1 on splits/val_tune_3000.csv (shared protocol)",
        "cost": {"train_seconds_featurize_plus_final_fit": round(t_feat + grid[best_c]["fit_seconds"], 1),
                 "featurize_seconds": round(t_feat, 1),
                 "final_fit_seconds": round(grid[best_c]["fit_seconds"], 1),
                 "grid_search_total_fit_seconds": round(sum(v["fit_seconds"] for v in grid.values()), 1),
                 "batch_inference_seconds_full_test": round(batch_s, 2),
                 "batch_latency_ms_per_comment": round(1000 * batch_s / len(te), 4),
                 "single_comment_latency_ms_median": round(1000 * float(np.median(single)), 3),
                 "single_comment_latency_ms_p95": round(1000 * float(np.percentile(single, 95)), 3),
                 "hardware": {"cpu": platform.processor() or platform.machine(),
                              "logical_cpus": os.cpu_count(), "gpu": "none",
                              "os": platform.system(), "python": platform.python_version()}},
    }
    payload = {
        **meta, "test_full": res_full,
        "test_subsample_file": sub_rel,
        "test_subsample_provisional": "PROVISIONAL" in os.path.basename(sub_path),
        "test_subsample_coverage": f"{n_hit}/{len(sub_ids)}",
    }
    if res_sub is not None:
        payload["test_subsample_3000"] = res_sub
    else:
        payload["test_subsample_note"] = f"predictions cover {n_hit}/{len(sub_ids)} ids in {sub_rel}"
    with open(R("results", f"m1_{tag}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    log(f"[{tag}] TEST full: macroF1={res_full['macro_f1']:.4f} AUROC={res_full['auroc']:.4f} "
        f"P={res_full['toxic_precision']:.4f} R={res_full['toxic_recall']:.4f} "
        f"WGA={res_full['worst_group_acc']:.4f} ({res_full['worst_group']})")
    if res_sub is not None:
        log(f"[{tag}] TEST sub3000 ({sub_rel}): macroF1={res_sub['macro_f1']:.4f} "
            f"AUROC={res_sub['auroc']:.4f} WGA={res_sub['worst_group_acc']:.4f} ({res_sub['worst_group']})")

    # Top positive-weight features of the 100% model (input to error_analysis.py)
    if frac == 1.0:
        coef = clf.coef_[0]
        order = np.argsort(-coef)[:200]
        pd.DataFrame({"feature": feat.feature_names()[order], "coef": coef[order]}).to_csv(
            R("results", "m1_top_features.csv"), index=False)
    return meta


def main(fractions=(1.0, 0.25, 0.05), df=None):
    for d in ("preds", "results"):
        os.makedirs(R(d), exist_ok=True)
    log_path = R("results", "m1_log.txt")
    # A 5% smoke run must not erase the full-run log the report quotes.
    log_mode = "a" if 1.0 not in fractions and os.path.exists(log_path) else "w"
    with open(log_path, log_mode, encoding="utf-8") as logf:
        def log(msg):
            line = time.strftime("%H:%M:%S ") + msg
            print(line, flush=True)
            logf.write(line + "\n")
            logf.flush()
        if log_mode == "a":
            logf.write("\n")
            log(f"partial run, fractions={list(fractions)} (full-run log kept above)")
        if df is None:
            df = load_civilcomments()
        for frac in fractions:
            run_fraction(df, frac, log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.25, 0.05])
    ap.add_argument("--test-subsample", default=None,
                    help="CSV of test ids for the 3k subsample (default: official file if present)")
    args = ap.parse_args()
    if args.test_subsample:
        from evaluate import set_test_subsample
        set_test_subsample(args.test_subsample)
    main(args.fractions)
