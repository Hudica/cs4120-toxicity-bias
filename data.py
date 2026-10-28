"""Data loading for CivilComments (WILDS release).

Mirrors the rules of the official `wilds` v2.0.0 CivilCommentsDataset loader:
  * split column: 'train' / 'val' / 'test' (official split scheme)
  * label: toxic = 1 if toxicity >= 0.5 else 0
  * identity metadata: the 8 WILDS identity columns, mentioned if score >= 0.5
Additionally drops the 2 rows whose comment_text is missing.

The CSV lives in data/ inside the repo (gitignored). `download_dataset()` fetches it
from the Hugging Face mirror if it is missing (the official CodaLab link is broken).
Run `python data.py` to download the file and print split sizes.
"""
import os
import shutil
import urllib.request

import numpy as np
import pandas as pd

IDENTITIES = ["male", "female", "LGBTQ", "christian", "muslim",
              "other_religions", "black", "white"]

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "data", "all_data_with_identities.csv")
CSV_URL = ("https://huggingface.co/datasets/shlomihod/civil-comments-wilds/"
           "resolve/main/all_data_with_identities.csv")


def download_dataset(path=CSV_PATH, url=CSV_URL):
    """Download the dataset CSV (about 273 MB) to `path` unless it already exists."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading {url}\n  -> {path} (about 273 MB, one-time)", flush=True)
    tmp = path + ".part"  # write to a temp file so an interrupted download is not mistaken for a full one
    try:
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
    except Exception as e:
        raise SystemExit(f"Download failed ({e}).\nDownload the file in a browser from\n  {url}\n"
                         f"and save it as {path}") from e
    os.replace(tmp, path)
    return path


def load_civilcomments(csv_path=CSV_PATH):
    """Return a DataFrame with columns: id, text, split, y, <8 identity cols (0/1)>, identity_any."""
    usecols = ["id", "comment_text", "split", "toxicity"] + IDENTITIES
    df = pd.read_csv(download_dataset(csv_path), usecols=usecols)
    df = df[df["comment_text"].notna()].reset_index(drop=True)
    out = pd.DataFrame({
        "id": df["id"].astype(np.int64),
        "text": df["comment_text"].astype(str),
        "split": df["split"].astype(str),
        "y": (df["toxicity"].values >= 0.5).astype(np.int8),
        "toxicity": df["toxicity"].astype(np.float64),  # raw score, used only for error analysis
    })
    for c in IDENTITIES:
        # NaN >= 0.5 is False -> not mentioned (same as wilds loader)
        out[c] = (df[c].values >= 0.5).astype(np.int8)
    out["identity_any"] = (out[IDENTITIES].sum(axis=1) > 0).astype(np.int8)
    return out


def get_split(df, split):
    """Rows of one official split ('train', 'val' or 'test')."""
    return df[df["split"] == split].reset_index(drop=True)


if __name__ == "__main__":
    d = load_civilcomments()
    print(d.groupby("split").agg(n=("y", "size"), toxic=("y", "sum")))
