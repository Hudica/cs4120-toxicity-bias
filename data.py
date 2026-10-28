"""Data loading for CivilComments (WILDS release).

Mirrors the rules of the official `wilds` v2.0.0 CivilCommentsDataset loader:
  * split column: 'train' / 'val' / 'test' (official split scheme)
  * label: toxic = 1 if toxicity >= 0.5 else 0
  * identity metadata: the 8 WILDS identity columns, mentioned if score >= 0.5
Additionally drops the 2 rows whose comment_text is missing.
"""
import os
import numpy as np
import pandas as pd

IDENTITIES = ["male", "female", "LGBTQ", "christian", "muslim",
              "other_religions", "black", "white"]

DEFAULT_CSV = os.environ.get(
    "CIVILCOMMENTS_CSV",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                 "all_data_with_identities.csv"))


def load_civilcomments(csv_path=DEFAULT_CSV):
    """Return a DataFrame with columns: id, text, split, y, <8 identity cols (0/1)>, identity_any."""
    usecols = ["id", "comment_text", "split", "toxicity"] + IDENTITIES
    df = pd.read_csv(csv_path, usecols=usecols)
    df = df[df["comment_text"].notna()].reset_index(drop=True)
    out = pd.DataFrame({
        "id": df["id"].astype(np.int64),
        "text": df["comment_text"].astype(str),
        "split": df["split"].astype(str),
        "y": (df["toxicity"].values >= 0.5).astype(np.int8),
    })
    for c in IDENTITIES:
        # NaN >= 0.5 is False -> not mentioned (same as wilds loader)
        out[c] = (df[c].values >= 0.5).astype(np.int8)
    out["identity_any"] = (out[IDENTITIES].sum(axis=1) > 0).astype(np.int8)
    return out


def get_split(df, split):
    return df[df["split"] == split].reset_index(drop=True)


if __name__ == "__main__":
    d = load_civilcomments()
    print(d.groupby("split").agg(n=("y", "size"), toxic=("y", "sum")))
