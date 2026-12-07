"""Writes Method 3's predictions and metrics in the group repo's format.

Uses only the saved scores in results/ (CPU, no model). The threshold is tuned on
val_tune_3000 and the metrics come from the repo's evaluate.py, same as the other methods.

Outputs:
  ../preds/m3_val_tune.csv, ../preds/m3_test_sub.csv   (id, score, split)
  ../results/m3_metrics.json                           (same keys as the M1 file, plus cost
                                                        and the data-efficiency points)

Cost is what the same work would cost with hosted LLM APIs (prices checked 2026-12-06):
inference at $0.20 per 1M tokens (Fireworks, 4B-16B models) and training at Together AI's
Llama 3.1 8B fine-tuning price. These are rough numbers: Llama Guard itself is not offered
for fine-tuning there, our loss is not available through their API, and we did not find a
provider that serves an 8B LoRA adapter serverless.

Usage (from llamaguard/):
  python m3_deliver.py
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

FINAL = "l13_160k_info_r64_mlp_aux_lr1e-4"
# data-efficiency points: training comments -> run (0 = zero-shot prompt, no training)
CURVE = {4000: "l4_4k_lr1e-4", 20000: "l0_20k_lr1e-4", 80000: "l1_80k_lr2e-4", 160000: FINAL}
API_INFER_USD_PER_M = 0.20          # $ per 1M tokens, input and output
API_INFER_SOURCE = ("https://docs.fireworks.ai/serverless/pricing (4B-16B tier, $0.20/1M in+out); "
                    "Llama Guard 3 8B on Together AI / Groq $0.19-0.20/1M per third-party listings")
API_TRAIN_USD_PER_M = (0.34, 0.38)  # $ per 1M training tokens, low / high
API_TRAIN_MIN_USD = 4.0
API_TRAIN_SOURCE = ("https://www.together.ai/pricing and https://docs.together.ai/docs/fine-tuning-pricing "
                    "(Llama 3.1 8B supervised fine-tuning, $0.34 / $0.38 per 1M tokens, $4.00 minimum)")
# Prompt tokens per comment (civ_c policy + Agent turn + comment, Llama Guard tokenizer), measured
# over all comments of each file: shared test subsample 342.15, val_tune 326.58,
# train_informative160k 329.41 (52,705,510 tokens in total).
PROMPT_TOKENS_TEST = 342.15
PROMPT_TOKENS_TRAIN = 329.41
OUTPUT_TOKENS = 1
VARIANT = "civ_c_agent"



def load_repo_evaluate(repo):
    """The repo's evaluate.py (its `from data import IDENTITIES` needs the repo on the path)."""
    sys.path.append(repo)
    spec = importlib.util.spec_from_file_location("shared_evaluate", os.path.join(repo, "evaluate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scores(run_dir, split):
    """Saved scores joined with labels/identities from data/<split>.csv."""
    d = pd.read_csv(f"data/{split}.csv", index_col=0)
    s = pd.read_csv(f"{run_dir}/{split}/{VARIANT}.csv", index_col=0)[["score"]]
    d = d.join(s, how="inner")
    assert len(d) == 3000, (run_dir, split, len(d))
    return d


def shared_eval(ev, run_dir):
    vt, ts = scores(run_dir, "shared_val_tune"), scores(run_dir, "shared_test_sub")
    t, f1 = ev.tune_threshold(vt["y"].values, vt["score"].values)
    r = ev.evaluate(ts["y"].values, ts["score"].values, ts[ev.IDENTITIES], t)
    return vt, ts, t, f1, r


def ms_per_comment(run_dir, split="shared_test_sub"):
    return float(open(f"{run_dir}/{split}/{VARIANT}.meta").read().split()[0])


def summary(run):
    """Run summary written by lora_train.py (a copy is kept in results/ for the CPU-only path)."""
    for p in (f"results/lora/{run}/summary.json", f"checkpoints/lora/{run}/summary.json"):
        if os.path.exists(p):
            return json.load(open(p))
    raise FileNotFoundError(run)


def train_usd(n_comments):
    tok = n_comments * PROMPT_TOKENS_TRAIN / 1e6
    return {"train_tokens_millions": round(tok, 2),
            "usd_low": round(max(tok * API_TRAIN_USD_PER_M[0], API_TRAIN_MIN_USD), 2),
            "usd_high": round(max(tok * API_TRAIN_USD_PER_M[1], API_TRAIN_MIN_USD), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="..", help="group repo checkout to write into")
    ap.add_argument("--repo", default="..", help="repo whose evaluate.py is used")
    args = ap.parse_args()
    ev = load_repo_evaluate(args.repo)
    os.makedirs(os.path.join(args.out, "preds"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "results"), exist_ok=True)

    run_dir = f"results/lora/{FINAL}"
    vt, ts, thr, f1_tune, res = shared_eval(ev, run_dir)
    for d, split, name in ((vt, "val", "m3_val_tune.csv"), (ts, "test", "m3_test_sub.csv")):
        pd.DataFrame({"id": d["id"].values, "score": d["score"].values, "split": split}).to_csv(
            os.path.join(args.out, "preds", name), index=False)

    summ = summary(FINAL)
    ms = ms_per_comment(run_dir)
    infer_h_per_1k = ms * 1000 / 1000 / 3600  # GPU-hours per 1,000 comments
    api_1k = 1000 * (PROMPT_TOKENS_TEST + OUTPUT_TOKENS) / 1e6 * API_INFER_USD_PER_M
    api_final = train_usd(summ["n_train"])

    curve = []
    # zero-shot prompt (the base model, no training): scores saved with the hidden states
    zr_vt, zr_ts = scores("results/hidden", "shared_val_tune"), scores("results/hidden", "shared_test_sub")
    zt, _ = ev.tune_threshold(zr_vt["y"].values, zr_vt["score"].values)
    zr = ev.evaluate(zr_ts["y"].values, zr_ts["score"].values, zr_ts[ev.IDENTITIES], zt)
    curve.append({"n_train": 0, "run": "zero-shot prompt", "threshold": zt, "macro_f1": zr["macro_f1"],
                  "auroc": zr["auroc"], "worst_group_acc": zr["worst_group_acc"], "train_gpu_hours": 0.0})
    for n, run in CURVE.items():
        _, _, t, _, r = shared_eval(ev, f"results/lora/{run}")
        h = summary(run)["train_gpu_hours"]
        curve.append({"n_train": n, "run": run, "threshold": t, "macro_f1": r["macro_f1"], "auroc": r["auroc"],
                      "worst_group_acc": r["worst_group_acc"], "train_gpu_hours": round(h, 3),
                      "train_cost_api_usd": train_usd(n)})

    out = {
        "method": "Llama Guard 3 8B (meta-llama/Llama-Guard-3-8B), LoRA-tuned on the decision token; "
                  "civ_c incivility policy, comment as the Agent turn; "
                  "score = P(unsafe) / (P(safe) + P(unsafe)) at the first output token",
        "lora": {k: summ[k] for k in ("r", "alpha", "dropout", "targets", "lr", "batch", "epochs", "mix",
                                     "aux_weight", "trainable_params", "steps")},
        "train_data": "llamaguard data/train_informative160k.csv: all 110,642 training comments with a "
                      "non-zero toxicity or subtype score + 49,358 random all-zero ones",
        "n_train": summ["n_train"],
        "selection": "configuration chosen on dev_4k / val_3k / val_tune_3000 AUROC; only this run scored on test",
        "threshold": thr,
        "threshold_rule": "max macro-F1 on splits/val_tune_3000.csv (shared protocol)",
        "val_tune_macro_f1": f1_tune,
        "cost": {
            # keys read by make_figures_tables.py
            "train_seconds_featurize_plus_final_fit": round(summ["train_s"], 1),
            "batch_latency_ms_per_comment": ms,
            # Method 3 details
            "train_gpu_hours": round(summ["train_gpu_hours"], 3),
            "train_peak_gpu_memory_gb": round(summ["peak_mem_gb"], 1),
            "inference_gpu_hours_per_1000_comments": round(infer_h_per_1k, 6),
            "api_usd_per_1000_predictions": round(api_1k, 4),
            "api_tokens_per_prediction": {"input": PROMPT_TOKENS_TEST, "output": OUTPUT_TOKENS},
            "api_usd_final_training_run": api_final,
            "api_prices": {"inference_usd_per_1m_tokens": API_INFER_USD_PER_M, "inference_source": API_INFER_SOURCE,
                           "training_usd_per_1m_tokens": API_TRAIN_USD_PER_M,
                           "training_min_usd_per_job": API_TRAIN_MIN_USD, "training_source": API_TRAIN_SOURCE,
                           "looked_up": "2026-12-06"},
            "api_caveats": ["Llama Guard 3 8B is not a listed fine-tuning base; priced as Llama 3.1 8B "
                            "(same architecture and size)",
                            "the decision-token loss with the auxiliary subtype head is not available through "
                            "an SFT API; the price is for the same number of training tokens",
                            "no provider found serves an 8B LoRA adapter serverless; the inference price assumes "
                            "base-model per-token pricing (in practice a dedicated endpoint billed per GPU-hour)"],
            "latency_note": "batched (sorted by length, up to 32 prompts / 24k tokens per pass), adapter merged; "
                            "ms/comment over the 3,000-comment shared test subsample",
            "hardware": {"gpu": summ["device"], "dtype": "bfloat16", "framework": "transformers + peft"},
        },
        "data_efficiency_shared_test": curve,
        "test_subsample_3000_PROVISIONAL": res,
    }
    path = os.path.join(args.out, "results", "m3_metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"threshold {thr:.4f} (val_tune F1 {f1_tune:.4f})")
    print(f"shared test: F1 {res['macro_f1']:.4f} AUROC {res['auroc']:.4f} P {res['toxic_precision']:.4f} "
          f"R {res['toxic_recall']:.4f} WGA {res['worst_group_acc']:.4f} ({res['worst_group']})")
    print(f"inference: {ms} ms/comment locally; API ${api_1k:.4f} per 1,000 predictions")
    print(f"final training: {summ['train_gpu_hours']:.2f} GPU-h locally; API {api_final}")
    for c in curve:
        print(f"  n={c['n_train']:>6}  F1 {c['macro_f1']:.4f}  AUROC {c['auroc']:.4f}  WGA {c['worst_group_acc']:.4f}")
    print(f"wrote {path} and preds/m3_val_tune.csv, preds/m3_test_sub.csv")


if __name__ == "__main__":
    main()
