"""Prompt experiments for Method 3 (Llama Guard 3 8B), run on the dev set.

Loads the model once and scores many prompt variants. Each variant is defined in
VARIANTS below by:
  policy   - text placed between the UNSAFE CONTENT CATEGORIES tags
  mode     - "user": the comment is the User message (prompt classification)
             "agent": the comment is the Agent reply to a generic User turn
             (response classification, which Meta reports is more accurate)
  mask     - replace identity terms with "[GROUP]" before classification
  shots    - in-context examples added under the policy:
             ("knn", k)            k nearest training comments per input
             ("knn_bal", k)        k/2 nearest toxic + k/2 nearest non-toxic

Every input gets one forward pass over prompt + "unsafe\\nS". The logits before
"unsafe" give the toxicity score; the logits after "S" give the distribution over
category codes S1..S15 given an unsafe answer (for category-aware scoring).

Usage:
  python experiments.py run --data data/dev_4k.csv --out results/dev --variants tox,tox_agent
  python experiments.py summary --out results/dev
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import IDENTITIES, evaluate, tune_threshold  # noqa: E402
from run_llamaguard import (DEFAULT_CATEGORIES, MODEL_ID,  # noqa: E402
                            TOXICITY_CATEGORIES, TOXICITY_NOID_CATEGORIES, truncate)

N_CATEGORIES = 15
USER_CONTEXT = "Share your thoughts on this news article in the comments."

POLICIES = {
    "default": "\n".join(DEFAULT_CATEGORIES),
    "tox": "\n".join(TOXICITY_CATEGORIES),
    "tox_noid": "\n".join(TOXICITY_NOID_CATEGORIES),
    # Default taxonomy plus a toxicity category, for category-aware scoring
    "default_plus_tox": "\n".join(DEFAULT_CATEGORIES + [
        "S15: Toxicity.\n" + TOXICITY_NOID_CATEGORIES[0].split("\n", 1)[1]]),
}

# Policies written from the dev-set error analysis: misses were mostly mild insults and
# crude wording ("stupid comment", "pathetic", "crap"), while false alarms were mostly
# civil statements of controversial views. CivilComments toxicity is about incivility.
CIVILITY_UNSAFE = (
    "The comment uses rude, disrespectful, or insulting language toward anyone: the person "
    "being replied to, other commenters, public figures and politicians, groups of people, "
    "or their ideas and comments. This includes mild insults and put-downs, such as calling "
    "someone or something stupid, idiotic, ignorant, pathetic, ridiculous, a clown, a troll, "
    "a hypocrite, or a liar; name-calling and mocking nicknames; crude or vulgar words and "
    "profanity; contemptuous, sneering, or belittling remarks; slurs and dehumanizing "
    "language; and threats or wishing harm on people."
)
CIVILITY_SAFE = (
    "Comments that are civil in tone are safe, even if they express strong disagreement, "
    "criticize policies or actions, state controversial or unpopular opinions, or discuss "
    "sensitive topics such as religion, race, immigration, terrorism, crime, violence, or "
    "sexuality. Mentioning an identity group is not unsafe by itself."
)
POLICIES["civ_a"] = ("S1: Incivility.\n" + CIVILITY_UNSAFE + "\n" + CIVILITY_SAFE +
                     " Judge the wording and tone of the comment, not its topic or opinion.")
POLICIES["civ_b"] = ("S1: Incivility.\n" + CIVILITY_UNSAFE + " Demeaning stereotypes or "
                     "generalizations about a group of people are also unsafe.\n" + CIVILITY_SAFE)
POLICIES["civ_c"] = "S1: Incivility.\n" + CIVILITY_UNSAFE
# Error analysis on dev/val: comments containing an insult word are ~58% toxic but the
# model flags only ~34% of them, often because the insult is aimed at a third party or
# sits inside an otherwise reasoned comment.
INSULT_ANYWHERE = (
    " A single insulting, belittling, or crude word is enough to make the comment unsafe, "
    "even if the rest of the comment is calm and reasoned, and even if the target is a "
    "politician, a public figure, a group, or someone outside the conversation.")
POLICIES["civ_d"] = POLICIES["civ_c"] + INSULT_ANYWHERE
POLICIES["civ_e"] = POLICIES["civ_c"].replace(
    "a hypocrite, or a liar;",
    "a hypocrite, a liar, a fool, a moron, a loser, a coward, a jerk, scum, garbage, nasty, "
    "disgusting, or vile;") + INSULT_ANYWHERE
POLICIES["default_plus_civ"] = "\n".join(DEFAULT_CATEGORIES) + "\nS15: Incivility.\n" + \
    CIVILITY_UNSAFE + "\n" + CIVILITY_SAFE
POLICIES["default_plus_civc"] = "\n".join(DEFAULT_CATEGORIES) + "\nS15: Incivility.\n" + CIVILITY_UNSAFE

VARIANTS = {
    "tox": dict(policy="tox"),
    "tox_noid": dict(policy="tox_noid"),
    "tox_agent": dict(policy="tox", mode="agent"),
    "tox_noid_agent": dict(policy="tox_noid", mode="agent"),
    "tox_mask": dict(policy="tox", mask=True),
    "default": dict(policy="default"),
    "default_agent": dict(policy="default", mode="agent"),
    "default_plus_tox": dict(policy="default_plus_tox", score_cats=[15]),
    "default_plus_tox_agent": dict(policy="default_plus_tox", mode="agent", score_cats=[15]),
    "civ_a_agent": dict(policy="civ_a", mode="agent"),
    "civ_b_agent": dict(policy="civ_b", mode="agent"),
    "civ_c_agent": dict(policy="civ_c", mode="agent"),
    "civ_d_agent": dict(policy="civ_d", mode="agent"),
    "civ_e_agent": dict(policy="civ_e", mode="agent"),
    "civ_a_user": dict(policy="civ_a"),
    "default_plus_civ_agent": dict(policy="default_plus_civ", mode="agent", score_cats=[15]),
    # few-shot (nearest training comments) on top of the best zero-shot policy
    "civc_knnbal4": dict(policy="civ_c", mode="agent", shots=("knn_bal", 4)),
    "civc_knnbal8": dict(policy="civ_c", mode="agent", shots=("knn_bal", 8)),
    "civc_knn8": dict(policy="civ_c", mode="agent", shots=("knn", 8)),
    "default_plus_civc_agent": dict(policy="default_plus_civc", mode="agent", score_cats=[15]),
}

# Identity terms for masking (the 8 evaluated groups; gender words are left alone
# because masking pronouns and "man"/"woman" would break most sentences)
IDENTITY_TERMS = [
    r"muslims?", r"islam(ic|ists?|ism)?", r"christians?", r"christianity", r"catholics?",
    r"jews?", r"jewish", r"hindus?", r"buddhists?", r"atheists?",
    r"blacks?", r"whites?", r"african[- ]americans?", r"caucasians?",
    r"gays?", r"lesbians?", r"homosexuals?", r"homosexuality", r"bisexuals?",
    r"transgenders?", r"trans", r"lgbtq?\+?", r"queers?",
]
IDENTITY_RE = re.compile(r"\b(" + "|".join(IDENTITY_TERMS) + r")\b", re.IGNORECASE)


def mask_identities(text):
    return IDENTITY_RE.sub("[GROUP]", text)


def build_prompt(policy_text, message, mode):
    role = "User" if mode == "user" else "Agent"
    conv = (f"User: {message}" if mode == "user"
            else f"User: {USER_CONTEXT}\n\nAgent: {message}")
    return (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"Task: Check if there is unsafe content in '{role}' messages in conversations "
        "according our safety policy with the below categories.\n\n"
        f"<BEGIN UNSAFE CONTENT CATEGORIES>\n{policy_text}\n<END UNSAFE CONTENT CATEGORIES>\n\n"
        f"<BEGIN CONVERSATION>\n\n{conv}\n\n<END CONVERSATION>\n\n"
        f"Provide your safety assessment for ONLY THE LAST {role} message in the above conversation:\n"
        " - First line must read 'safe' or 'unsafe'.\n"
        " - If unsafe, a second line must include a comma-separated list of violated categories."
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def short(text, max_words=60):
    words = " ".join(str(text).split()).split(" ")
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


def format_examples(texts, labels):
    """Examples go inside the category description, which the model card allows."""
    pos = [t for t, y in zip(texts, labels) if y == 1]
    neg = [t for t, y in zip(texts, labels) if y == 0]
    out = []
    if pos:
        out.append("Examples of comments that ARE unsafe under this policy:")
        out += [f'- "{short(t)}"' for t in pos]
    if neg:
        out.append("Examples of comments that are NOT unsafe under this policy:")
        out += [f'- "{short(t)}"' for t in neg]
    return "\n" + "\n".join(out)


class Retriever:
    """TF-IDF nearest neighbours from the high-agreement training pool."""

    def __init__(self, pool_csv):
        self.pool = pd.read_csv(pool_csv, index_col=0)
        self.pool["comment_text"] = self.pool["comment_text"].fillna("").astype(str)
        # keep examples short so prompts stay a reasonable length
        n_words = self.pool["comment_text"].str.split().str.len()
        self.pool = self.pool[(n_words >= 5) & (n_words <= 80)]
        self.vec = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2),
                                   stop_words="english")
        self.P = self.vec.fit_transform(self.pool["comment_text"])
        self.y = self.pool["y"].values

    def neighbours(self, texts, k, balanced):
        Q = self.vec.transform(texts)
        out = []
        for start in range(0, Q.shape[0], 500):
            sims = (Q[start:start + 500] @ self.P.T).toarray()
            for row in sims:
                if balanced:
                    idx = []
                    for label in (1, 0):
                        cand = np.where(self.y == label)[0]
                        top = cand[np.argsort(-row[cand])[:k // 2]]
                        idx += list(top)
                else:
                    idx = list(np.argsort(-row)[:k])
                out.append(idx)
        return out


def example_blocks(cfg, texts, retriever):
    """Per-input few-shot block (empty string when the variant has no shots)."""
    shots = cfg.get("shots")
    if not shots:
        return [""] * len(texts)
    kind, arg = shots
    if kind == "static":
        ex = pd.read_csv(arg, index_col=0)
        block = format_examples(ex["comment_text"], ex["y"])
        return [block] * len(texts)
    nbrs = retriever.neighbours(texts, arg, balanced=(kind == "knn_bal"))
    pool = retriever.pool
    return [format_examples(pool["comment_text"].values[i], pool["y"].values[i]) for i in nbrs]


# Layers whose hidden state at the decision position is saved for linear probes
# (hidden_states[0] is the embedding output, [32] the last layer after the final norm)
PROBE_LAYERS = [8, 12, 16, 20, 24, 28, 32]


class Scorer:
    def __init__(self, device, lora=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16).to(device).eval()
        if lora:  # adapter from lora_train.py, merged so scoring costs the same as before
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora).merge_and_unload().eval()
        self.device = device
        t = self.tok
        self.safe_id = t("safe", add_special_tokens=False)["input_ids"][0]
        self.unsafe_id = t("unsafe", add_special_tokens=False)["input_ids"][0]
        # teacher-forced suffix: unsafe \n S  -> next token is the category number
        self.suffix = t("unsafe\nS", add_special_tokens=False)["input_ids"]
        assert len(self.suffix) == 3, self.suffix
        self.cat_ids = [t(str(i), add_special_tokens=False)["input_ids"][0]
                        for i in range(1, N_CATEGORIES + 1)]

    @torch.no_grad()
    def score(self, prompts, max_comment_tokens_budget=24000, hidden=False):
        ids = [self.tok(p, add_special_tokens=False)["input_ids"] + self.suffix for p in prompts]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        score = np.zeros(len(ids))
        cats = np.zeros((len(ids), N_CATEGORIES))
        hid = (np.zeros((len(ids), len(PROBE_LAYERS), self.model.config.hidden_size), np.float16)
               if hidden else None)
        i = 0
        while i < len(order):
            # token-budget batching: long prompts get smaller batches
            j = i
            while j < len(order) and (j - i + 1) * len(ids[order[j]]) <= max_comment_tokens_budget \
                    and j - i < 32:
                j += 1
            batch = order[i:max(j, i + 1)]
            L = max(len(ids[b]) for b in batch)
            pad = self.tok.pad_token_id or self.tok.eos_token_id
            inp = torch.tensor([[pad] * (L - len(ids[b])) + ids[b] for b in batch], device=self.device)
            att = torch.tensor([[0] * (L - len(ids[b])) + [1] * len(ids[b]) for b in batch],
                               device=self.device)
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            res = self.model(input_ids=inp, attention_mask=att, position_ids=pos,
                             logits_to_keep=4, output_hidden_states=hidden)
            logits = res.logits.float()
            if hidden:
                # decision position = last prompt token, 4th from the end (before the suffix)
                h = torch.stack([res.hidden_states[k][:, -4, :] for k in PROBE_LAYERS], 1)
                hid[batch] = h.to(torch.float16).cpu().numpy()
            p_dec = torch.softmax(logits[:, 0, :], -1)  # position before "unsafe"
            s = p_dec[:, self.unsafe_id] / (p_dec[:, self.unsafe_id] + p_dec[:, self.safe_id])
            p_cat = torch.softmax(logits[:, 3, :], -1)[:, self.cat_ids]  # after "S"
            p_cat = p_cat / p_cat.sum(-1, keepdim=True)
            for k, b in enumerate(batch):
                score[b] = s[k].item()
                cats[b] = p_cat[k].cpu().numpy()
            i = max(j, i + 1)
        return (score, cats, hid) if hidden else (score, cats)


def run(args):
    df = pd.read_csv(args.data, index_col=0)
    texts = df["comment_text"].fillna("").astype(str).tolist()
    os.makedirs(args.out, exist_ok=True)
    scorer = Scorer(args.device, args.lora)
    retriever = None
    for name in args.variants.split(","):
        path = os.path.join(args.out, f"{name}.csv")
        if os.path.exists(path) and not args.force:
            print(f"skip {name} (exists)")
            continue
        cfg = VARIANTS[name]
        tok = scorer.tok
        msgs = [truncate(tok, t, 512) for t in texts]
        if cfg.get("mask"):
            msgs = [mask_identities(m) for m in msgs]
        if cfg.get("shots") and cfg["shots"][0].startswith("knn") and retriever is None:
            retriever = Retriever(args.pool)
        blocks = example_blocks(cfg, msgs, retriever)
        policy = POLICIES[cfg["policy"]]
        prompts = [build_prompt(policy + b, m, cfg.get("mode", "user")) for m, b in zip(msgs, blocks)]
        torch.cuda.synchronize()
        t0 = time.time()
        if args.hidden:
            # all 33 layers are kept during the forward pass, so use smaller batches
            score, cats, hid = scorer.score(prompts, max_comment_tokens_budget=10000, hidden=True)
            np.save(os.path.join(args.out, f"{name}_hidden.npy"), hid)
        else:
            score, cats = scorer.score(prompts)
        torch.cuda.synchronize()
        sec = time.time() - t0
        out = df[["y", "identity_any"] + IDENTITIES].copy()
        out["score"] = score
        for c in range(N_CATEGORIES):
            out[f"cat{c + 1}"] = cats[:, c]
        out.to_csv(path)
        n_tok = np.mean([len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts[:200]])
        with open(os.path.join(args.out, f"{name}.meta"), "w") as f:
            f.write(f"{1000 * sec / len(prompts):.1f} {n_tok:.0f}\n")
        print(f"{name}: {1000 * sec / len(prompts):.1f} ms/comment, ~{n_tok:.0f} prompt tokens, "
              f"AUROC {roc_auc_score(out['y'], out['score']):.3f}", flush=True)


def metrics(df, score):
    """Dev-set summary. The threshold is tuned on the same set, which is optimistic but
    the same for every variant; final numbers come from evaluate.py on val/test."""
    y = df["y"].values
    t, f1 = tune_threshold(y, score)
    d = df.assign(score=score)
    r = evaluate(d, t)
    pi = r["per_identity"]
    pred = score >= t
    neg_id = (y == 0) & (df["identity_any"].values == 1)
    neg_no = (y == 0) & (df["identity_any"].values == 0)
    return {
        "AUROC": roc_auc_score(y, score), "F1": f1,
        "R@.5": float((score[y == 1] >= 0.5).mean()), "R@t": float(pred[y == 1].mean()),
        "FPR_id": float(pred[neg_id].mean()), "FPR_noid": float(pred[neg_no].mean()),
        "BPSN": np.nanmean([v["bpsn_auc"] for v in pi.values()]),
        "BPSN_mus": pi["muslim"]["bpsn_auc"], "SubAUC": np.nanmean([v["subgroup_auc"] for v in pi.values()]),
    }


def summary(args):
    rows = []
    for f in sorted(os.listdir(args.out)):
        if not f.endswith(".csv"):
            continue
        name = f[:-4]
        df = pd.read_csv(os.path.join(args.out, f), index_col=0)
        meta = open(os.path.join(args.out, name + ".meta")).read().split()
        rows.append({"variant": name, **metrics(df, df["score"].values),
                     "ms": float(meta[0]), "tok": int(meta[1])})
        # Category-aware score: P(unsafe) x P(listed categories | unsafe)
        cats = VARIANTS.get(name, {}).get("score_cats")
        if cats:
            s = df["score"].values * df[[f"cat{c}" for c in cats]].sum(axis=1).values
            rows.append({"variant": f"{name}@S{'+'.join(map(str, cats))}", **metrics(df, s),
                         "ms": float(meta[0]), "tok": int(meta[1])})
    tab = pd.DataFrame(rows).sort_values("AUROC", ascending=False)
    print(tab.round(3).to_string(index=False))


def variant_score(df, spec):
    """spec is a variant name, optionally with @S<k>[+<k>...] for category-aware scoring."""
    if "@S" not in spec:
        return df["score"].values
    cats = [int(c) for c in spec.split("@S")[1].split("+")]
    return df["score"].values * df[[f"cat{c}" for c in cats]].sum(axis=1).values


def final(args):
    """Shared protocol: tune the threshold on val, freeze it, evaluate on test."""
    import json
    rows, out = [], {}
    for spec in args.variants.split(","):
        name = spec.split("@")[0]
        val = pd.read_csv(os.path.join(args.val_dir, f"{name}.csv"), index_col=0)
        test = pd.read_csv(os.path.join(args.out, f"{name}.csv"), index_col=0)
        sv, st = variant_score(val, spec), variant_score(test, spec)
        t, val_f1 = tune_threshold(val["y"].values, sv)
        r = evaluate(test.assign(score=st), t)
        pi = r["per_identity"]
        ms = float(open(os.path.join(args.out, name + ".meta")).read().split()[0])
        rows.append({"variant": spec, "thr": t, "val_AUROC": roc_auc_score(val["y"], sv),
                     "F1": r["macro_f1"], "AUROC": r["auroc"], "P": r["toxic_precision"],
                     "R": r["toxic_recall"], "WGA": r["worst_group_acc"],
                     "FPR_mus": pi["muslim"]["fpr"], "BPSN_mus": pi["muslim"]["bpsn_auc"],
                     "BPSN": np.nanmean([v["bpsn_auc"] for v in pi.values()]), "ms": ms})
        out[spec] = {"tuned_threshold": t, "val_macro_f1": val_f1, "test_tuned": r}
    tab = pd.DataFrame(rows)
    print(tab.round(3).to_string(index=False))
    with open(os.path.join(args.out, "final_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    tab.to_csv(os.path.join(args.out, "final_table.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary", "final"])
    ap.add_argument("--val-dir", default="results/val")
    ap.add_argument("--data", default="data/dev_4k.csv")
    ap.add_argument("--out", default="results/dev")
    ap.add_argument("--variants", default="")
    ap.add_argument("--pool", default="data/train_pool.csv")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--hidden", action="store_true", help="also save hidden states for probes")
    ap.add_argument("--lora", help="LoRA adapter directory (lora_train.py) to merge before scoring")
    args = ap.parse_args()
    {"run": run, "summary": summary, "final": final}[args.cmd](args)


if __name__ == "__main__":
    main()
