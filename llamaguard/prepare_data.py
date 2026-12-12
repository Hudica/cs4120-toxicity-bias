"""Build the two 3,000-comment evaluation files used for Method 3 (Llama Guard).

Reads the WILDS CivilComments metadata CSV (all_data_with_identities.csv) and writes:
  - val_3k.csv:     random 3,000 validation comments (used only to pick the threshold)
  - test_sub3k.csv: identity-oversampled test subsample, about 32.5% toxic like the
                    check-in's: per identity 116 toxic + 184 non-toxic (2,400 total), plus
                    600 no-identity comments stratified at that pool's natural toxic rate.
                    (150/150 per cell, as the check-in describes, would give ~42% toxic;
                    pass --toxic-per-identity 150 --nontoxic-per-identity 150 for that.)

The shared 3,000-comment lists already live in ../splits/. This script builds
Method 3's own copies under llamaguard/data/ when you rescore from scratch.
The scoring script only needs comment_text, the label and the identity columns.
"""
import argparse
import os

import numpy as np
import pandas as pd

# Same identity columns and 0.5 binarization as wilds/datasets/civilcomments_dataset.py
IDENTITIES = ["male", "female", "LGBTQ", "christian", "muslim",
              "other_religions", "black", "white"]


def load_wilds_csv(path):
    df = pd.read_csv(path, index_col=0)
    df["y"] = (df["toxicity"] >= 0.5).astype(int)
    for ident in IDENTITIES:
        df[ident] = (df[ident] >= 0.5).astype(int)
    df["identity_any"] = df[IDENTITIES].max(axis=1)
    df["comment_text"] = df["comment_text"].fillna("").astype(str)
    return df


def draw_test_subsample(test, n_per_label, n_no_identity, seed):
    """Sample per (identity, label) cell without replacement across cells.

    n_per_label maps label -> comments per identity, e.g. {0: 184, 1: 116}.
    A comment can mention several identities, so cells are filled in a fixed order and
    a comment already drawn for an earlier cell is not drawn again.
    """
    rng = np.random.RandomState(seed)
    taken = set()
    parts = []
    for ident in IDENTITIES:
        for label in (0, 1):
            pool = test[(test[ident] == 1) & (test["y"] == label) & ~test.index.isin(taken)]
            n = min(n_per_label[label], len(pool))
            if n < n_per_label[label]:
                print(f"warning: cell ({ident}, y={label}) has only {len(pool)} comments")
            pick = pool.sample(n=n, random_state=rng)
            taken.update(pick.index)
            parts.append(pick.assign(sample_cell=f"{ident}|{label}"))
    # Stratify the no-identity part so it has exactly that pool's natural toxic rate
    no_ident = test[test["identity_any"] == 0]
    n_tox = round(n_no_identity * no_ident["y"].mean())
    for label, n in ((1, n_tox), (0, n_no_identity - n_tox)):
        pick = no_ident[no_ident["y"] == label].sample(n=n, random_state=rng)
        parts.append(pick.assign(sample_cell="none"))
    return pd.concat(parts)


def draw_fewshot_examples(train, n_per_label, max_words, seed):
    """Pick in-context examples for Llama Guard from the training split.

    Most comments have only 4 raters, so labels are noisy; examples are restricted to
    comments many annotators agreed on. Toxic examples: >= 50 raters, toxicity >= 0.8,
    one per CivilComments sub-type (also >= 0.5 on that sub-type). Non-toxic examples:
    >= 10 raters, all of whom rated it non-toxic, one per identity with the highest
    false-positive rates, so the model sees that mentioning a group is not toxic by
    itself. Rows alternate toxic / non-toxic so the first k rows are always balanced.
    """
    rng = np.random.RandomState(seed)
    short = train[train["comment_text"].str.split().str.len() <= max_words]
    raters = short["toxicity_annotator_count"]
    toxic = []
    for subtype in ["insult", "identity_attack", "obscene", "threat"][:n_per_label]:
        pool = short[(raters >= 50) & (short["toxicity"] >= 0.8) & (short[subtype] >= 0.5)]
        toxic.append(pool.sample(n=1, random_state=rng))
    toxic = pd.concat(toxic)
    benign = []
    for ident in ["muslim", "black", "white", "LGBTQ"][:n_per_label]:
        pool = short[(raters >= 10) & (short["toxicity"] == 0) & (short[ident] == 1)
                     & (short["comment_text"].str.split().str.len() >= 8)]
        benign.append(pool.sample(n=1, random_state=rng))
    benign = pd.concat(benign)
    rows = [r for pair in zip(toxic.itertuples(), benign.itertuples()) for r in pair]
    return pd.DataFrame({"comment_text": [r.comment_text for r in rows],
                         "y": [r.y for r in rows]}, index=[r.Index for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wilds-csv", required=True, help="path to all_data_with_identities.csv")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--toxic-per-identity", type=int, default=116)
    ap.add_argument("--nontoxic-per-identity", type=int, default=184)
    args = ap.parse_args()

    df = load_wilds_csv(args.wilds_csv)
    print(df["split"].value_counts())

    keep = ["comment_text", "toxicity", "y", "identity_any"] + IDENTITIES
    val = df[df["split"] == "val"].sample(n=3000, random_state=args.seed)
    test_sub = draw_test_subsample(
        df[df["split"] == "test"],
        {0: args.nontoxic_per_identity, 1: args.toxic_per_identity}, 600, args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    val[keep].to_csv(os.path.join(args.out_dir, "val_3k.csv"))
    test_sub[keep + ["sample_cell"]].to_csv(os.path.join(args.out_dir, "test_sub3k.csv"))
    fewshot = draw_fewshot_examples(df[df["split"] == "train"], 4, 40, args.seed)
    fewshot.to_csv(os.path.join(args.out_dir, "fewshot_examples.csv"))

    # Prompt-development set: validation comments not in val_3k. Prompt variants are
    # compared here so that val_3k stays clean for threshold tuning and final selection.
    rest = df[(df["split"] == "val") & ~df.index.isin(val.index)]
    dev = rest.sample(n=4000, random_state=args.seed + 1)
    dev[keep].to_csv(os.path.join(args.out_dir, "dev_4k.csv"))

    # Pool for choosing in-context examples: training comments with >= 10 raters,
    # whose averaged labels are much less noisy than the usual 4-rater ones.
    train = df[df["split"] == "train"]
    pool = train[train["toxicity_annotator_count"] >= 10]
    pool[keep + ["toxicity_annotator_count"]].to_csv(os.path.join(args.out_dir, "train_pool.csv"))

    # Random training comments (natural toxic rate) for linear probes on Llama Guard's
    # hidden states; the 5% / 25% data-efficiency runs use the first rows of this file.
    train20 = train.sample(n=20000, random_state=args.seed)
    train20[keep].to_csv(os.path.join(args.out_dir, "train_20k.csv"))
    # 60,000 more random training comments (disjoint from train_20k) for the 80k probe,
    # in two halves so that the two GPUs can score them in parallel
    extra = train.drop(train20.index).sample(n=60000, random_state=args.seed + 2)
    for i, half in enumerate(("a", "b")):
        extra.iloc[i * 30000:(i + 1) * 30000][keep].to_csv(
            os.path.join(args.out_dir, f"train_extra60k_{half}.csv"))
    # 80,000 more (disjoint from the above) for the 160k LoRA run
    extra80 = train.drop(train20.index).drop(extra.index).sample(n=80000, random_state=args.seed + 3)
    extra80[keep].to_csv(os.path.join(args.out_dir, "train_extra80k.csv"))
    # 160k "informative" set: every training comment with a non-zero toxicity or subtype score
    # plus random all-zero ones (the 3rd place Kaggle solution cut all-zero negatives), shuffled,
    # so the first 80,000 rows are a smaller sample by the same rule
    sub = ["severe_toxicity", "obscene", "sexual_explicit", "identity_attack", "insult", "threat"]
    zero = (train["toxicity"] == 0) & (train[sub].fillna(0).sum(axis=1) == 0)
    fill = train[zero].sample(n=160000 - int((~zero).sum()), random_state=args.seed + 4)
    pd.concat([train[~zero], fill]).sample(frac=1, random_state=args.seed + 5)[keep].to_csv(
        os.path.join(args.out_dir, "train_informative160k.csv"))

    print(f"dev_4k: {len(dev)} comments, {dev['y'].mean():.1%} toxic")
    print(f"train_pool: {len(pool)} comments, {pool['y'].mean():.1%} toxic")
    print(f"val_3k: {len(val)} comments, {val['y'].mean():.1%} toxic")
    print(f"test_sub3k: {len(test_sub)} comments, {test_sub['y'].mean():.1%} toxic")


if __name__ == "__main__":
    main()
