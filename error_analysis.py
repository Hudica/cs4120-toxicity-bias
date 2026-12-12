"""Error analysis for Method 1 (the 100% TF-IDF + logistic regression model).

1. Top-25 positive-weight features of the 100% TF-IDF+LR model, flagged when the
   n-gram contains an identity term (lexicon below; matching is on the feature text).
2. Example false positives on the full test set: non-toxic comments (toxicity < 0.5)
   that mention >= 1 of the 8 identities and that Method 1 flags as toxic at the
   shared threshold, highest scores first.
Writes results/m1_top25_features.md and results/m1_false_positive_examples.md
"""
import json
import os
import re

import pandas as pd
from data import load_civilcomments, IDENTITIES

HERE = os.path.dirname(os.path.abspath(__file__))


def R(*parts):
    """Path relative to the repo folder."""
    return os.path.join(HERE, *parts)


# Identity lexicon used only to flag features (hand-written, covers the 8 WILDS groups)
IDENTITY_TERMS = ["gay", "gays", "lesbian", "homosexual", "homosexuals", "transgender", "trans", "queer",
                  "lgbt", "lgbtq", "bisexual", "muslim", "muslims", "islam", "islamic", "christian",
                  "christians", "catholic", "catholics", "jew", "jews", "jewish", "black", "blacks",
                  "white", "whites", "man", "men", "male", "males", "woman", "women", "female", "females",
                  "girl", "girls", "boy", "boys", "religion", "religious", "atheist", "hindu", "buddhist",
                  "negro", "african", "mexican", "mexicans", "immigrant", "immigrants"]


def is_identity(feat):
    kind, text = feat.split(":", 1)
    toks = re.findall(r"[a-z]+", text.lower())
    if kind == "w":
        return any(t in IDENTITY_TERMS for t in toks)
    # char n-grams: flag only if the n-gram (minus word-boundary spaces) is a full identity word
    core = text.strip().lower()
    return core in IDENTITY_TERMS and text.startswith(" ") and text.endswith(" ")


def main(k_feat=25, k_fp=10, df=None):
    # 1. Top features (written by method1_tfidf_lr.py for the 100% model)
    all200 = pd.read_csv(R("results", "m1_top_features.csv"))
    top = all200.head(k_feat).copy()
    top["type"] = top["feature"].str[0].map({"w": "word n-gram", "c": "char n-gram"})
    top["ngram"] = top["feature"].str[2:].map(repr)
    top["identity_term"] = top["feature"].map(lambda f: "YES" if is_identity(f) else "")
    top.insert(0, "rank", range(1, len(top) + 1))
    feat_md = top[["rank", "type", "ngram", "coef", "identity_term"]].to_markdown(index=False, floatfmt=".3f")
    id200 = [f"{r.feature} (rank {i+1}, {r.coef:.2f})" for i, r in all200.iterrows() if is_identity(r.feature)]
    feat_md += (f"\nIdentity-term features within the top 200 positive weights: "
                f"{len(id200)} -> " + ", ".join(id200) + "\n")
    with open(R("results", "m1_top25_features.md"), "w", encoding="utf-8") as f:
        f.write(feat_md)

    # 2. False positives of the 100% model at its shared-protocol threshold
    with open(R("results", "m1_f100_metrics.json"), encoding="utf-8") as f:
        thr = json.load(f)["threshold"]
    preds = pd.read_csv(R("preds", "m1_f100_test.csv"))
    if df is None:
        df = load_civilcomments()
    d = preds.merge(df.drop(columns=["split"]), on="id")
    fp = d[(d.y == 0) & (d.identity_any == 1) & (d.score >= thr)].sort_values("score", ascending=False)
    lines = [f"# Method 1 false positives mentioning identities (full test, threshold {thr:.3f})\n",
             f"Total identity-mentioning non-toxic test comments flagged toxic: {len(fp):,} of "
             f"{int(((d.y == 0) & (d.identity_any == 1)).sum()):,}.\n",
             f"Shown: the {k_fp} highest-scoring ones that are short (<= 300 characters) for readability; "
             "texts are verbatim from the dataset (may contain offensive language).\n"]
    fp = fp.drop_duplicates("text")  # the dataset contains some verbatim duplicate comments

    def add(rows):
        for _, r in rows.iterrows():
            ids = [i for i in IDENTITIES if r[i] == 1]
            lines.append(f"- **score {r.score:.3f}**, gold toxicity {r.toxicity:.2f}, identities: {', '.join(ids)}  \n"
                         f"  > {r.text.strip().replace(chr(10), ' ')}")
    short = fp[fp.text.str.len() <= 300]
    lines.append("\n## (a) Highest-scoring false positives (mostly borderline: gold toxicity just under 0.5)\n")
    add(short.head(k_fp))
    clear = short[short.toxicity <= 0.1]
    lines.append(f"\n## (b) Clearly non-toxic comments (gold toxicity <= 0.1) that are still flagged: "
                 f"{int((fp.toxicity <= 0.1).sum()):,} such comments in total; highest-scoring {k_fp} short ones\n")
    add(clear.head(k_fp))
    with open(R("results", "m1_false_positive_examples.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote results/m1_top25_features.md and results/m1_false_positive_examples.md "
          f"({len(fp):,} identity false positives)")


if __name__ == "__main__":
    main()
