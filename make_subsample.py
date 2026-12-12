"""Fixed evaluation subsamples (seed 42).

splits/test_subsample_3000_PROVISIONAL.csv is the shared 3,000-comment test list
used by all three methods. It over-samples identity mentions, so metrics on it
are compared across methods (the mix differs from the full test set). The same
design on the validation split is splits/val_subsample_3000_PROVISIONAL.csv.
evaluate.test_subsample_path() uses splits/test_subsample_3000.csv when that
file is present (same id column); this script never writes that name.
run_all.py rebuilds the files below only when they are missing.

val_tune_3000.csv is the shared threshold-tuning set (3,000 val comments, uniform,
seed 42). It is not a placeholder: do not replace it with the oversampled val subsample.

Writes (ids only):
  splits/test_subsample_3000_PROVISIONAL.csv
      3,000 test comments that over-sample identity mentions:
        * 16 (identity x label) cells, 150 comments each = 2,400 identity-mentioning
          comments (cells filled in a fixed order, sampling without replacement;
          a comment mentioning several identities can count toward several cells)
        * 600 comments mentioning none of the 8 identities, stratified by label
          at that pool's natural toxic rate
  splits/val_subsample_3000_PROVISIONAL.csv   same design on the val split
  splits/val_tune_3000.csv
      3,000 val comments drawn uniformly at random (natural distribution).
      This is the SHARED threshold-tuning set every method uses (see evaluate.py).
"""
import os
import numpy as np
import pandas as pd
from data import load_civilcomments, get_split, IDENTITIES

SEED = 42
PER_CELL = 150
N_NONE = 600
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits")


def stratified_identity_subsample(df, seed=SEED, per_cell=PER_CELL, n_none=N_NONE):
    rng = np.random.RandomState(seed)
    chosen = set()
    for ident in IDENTITIES:
        for label in (0, 1):
            pool = df[(df[ident] == 1) & (df["y"] == label)]
            have = int(pool["id"].isin(chosen).sum())
            need = max(per_cell - have, 0)
            avail = pool[~pool["id"].isin(chosen)]
            take = avail.sample(n=min(need, len(avail)), random_state=rng)
            chosen.update(take["id"].tolist())
    n_ident = len(chosen)
    none = df[df["identity_any"] == 0]
    tox_rate = none["y"].mean()
    n_none_tox = int(round(n_none * tox_rate))
    parts = [none[none["y"] == 1].sample(n=n_none_tox, random_state=rng),
             none[none["y"] == 0].sample(n=n_none - n_none_tox, random_state=rng)]
    ids = sorted(chosen) + sorted(pd.concat(parts)["id"].tolist())
    # Cells filled after earlier cells may already contain >150 via overlap;
    # top up to exactly 3000 with extra identity comments if overlap left a gap.
    total_target = per_cell * 2 * len(IDENTITIES) + n_none
    if len(ids) < total_target:
        extra_pool = df[(df["identity_any"] == 1) & (~df["id"].isin(ids))]
        extra = extra_pool.sample(n=total_target - len(ids), random_state=rng)
        ids += extra["id"].tolist()
    return pd.DataFrame({"id": ids}), n_ident


def main(df=None):
    os.makedirs(OUT, exist_ok=True)
    if df is None:
        df = load_civilcomments()
    for split in ("test", "val"):
        d = get_split(df, split)
        sub, n_ident = stratified_identity_subsample(d)
        path = os.path.join(OUT, f"{split}_subsample_3000_PROVISIONAL.csv")
        sub.to_csv(path, index=False)
        s = d[d["id"].isin(sub["id"])]
        print(f"[{split}] wrote {len(sub)} ids -> {path} | toxic rate {s.y.mean():.3f} | "
              f"identity-mentioning {s.identity_any.sum()}")
        print("   cell sizes (non-toxic, toxic):",
              {i: (int(((s[i] == 1) & (s.y == 0)).sum()), int(((s[i] == 1) & (s.y == 1)).sum()))
               for i in IDENTITIES})
    v = get_split(df, "val").sample(n=3000, random_state=SEED)[["id"]]
    v.to_csv(os.path.join(OUT, "val_tune_3000.csv"), index=False)
    print("[val_tune] wrote 3000 uniformly random val ids")


if __name__ == "__main__":
    main()
