"""Method 2: fine-tuned DistilBERT (distilbert-base-uncased) for binary toxicity.

Pipeline per training fraction (100%, 25%, 5% of the official train split, seed 42,
the same fractions and sampling as Method 1):
  1. Tokenize with DistilBERT's WordPiece tokenizer (lowercased). Unknown words are split
     into known sub-word pieces (e.g. "idiotic" -> "idiot", "##ic"), so there is no OOV
     problem; comments longer than --max-len tokens are truncated (the share is logged).
  2. Fine-tune the whole model plus a 2-way classification head with cross-entropy loss
     (no class weights: the shared threshold protocol handles the class imbalance).
     AdamW, lr 2e-5, weight decay 0.01, linear schedule with 6% warmup, batch size 32.
  3. After each epoch, compute AUROC on a fixed 10,000-comment val sample (seed 42) and
     keep the epoch with the best AUROC (model selection uses val only, never test).
  4. Shared threshold protocol (evaluate.tune_threshold on splits/val_tune_3000.csv).
  5. Evaluate on the full test split and on the shared 3,000-comment test subsample
     (evaluate.test_subsample_path(): the official list if present, else the provisional one).
Score = softmax P(toxic). Records training time, per-comment inference latency and
hardware (cost axis). Runs on an NVIDIA GPU (cuda, fp16 mixed precision), Apple Silicon
(mps) or CPU. The reported results were produced on a Colab T4 GPU (colab_method2.ipynb).

Usage:
  python method2_distilbert.py                        # 100%, 25%, 5%
  python method2_distilbert.py --fractions 0.05       # one fraction
  python method2_distilbert.py --smoke                # 2-minute check of the whole pipeline
Outputs (the names evaluate.py / run_all.py read for Method 2):
  100% run      preds/m2_val.csv, preds/m2_test.csv, preds/m2_meta.json (training settings and cost)
  5% / 25% runs preds/m2_fractions/m2_f{pct}_{val,test}.csv (kept out of preds/m2_*.csv on purpose:
                evaluate.py reads every preds/m2_*.csv as the one Method 2 model)
  every run     results/m2_fractions/m2_f{pct}_metrics.json, results/m2_log.txt
  checkpoints/m2_f{pct}/ (not committed). --smoke writes everything under smoke/ (not committed).
The table row results/m2_metrics.json is written by `python run_all.py --eval-only`, which re-tunes
the threshold from preds/m2_val.csv with the same rule and gets the same numbers.
"""
import argparse, copy, json, os, platform, random, time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # run any op MPS lacks on the CPU
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data import load_civilcomments, get_split, IDENTITIES
from evaluate import evaluate, subsample_is_provisional, test_subsample_path, tune_threshold

SEED = 42
MODEL_NAME = "distilbert-base-uncased"
N_VAL_SELECT = 10_000  # val comments used to pick the best epoch
HERE = os.path.dirname(os.path.abspath(__file__))


def R(*parts):
    """Path relative to the repo folder."""
    return os.path.join(HERE, *parts)


def out_paths(tag, smoke):
    """Where one run writes its val/test scores and metrics (see the module docstring)."""
    if smoke:
        base = R("smoke")
        return {"val": os.path.join(base, f"m2_{tag}_val.csv"), "test": os.path.join(base, f"m2_{tag}_test.csv"),
                "metrics": os.path.join(base, f"m2_{tag}_metrics.json"), "meta": None}
    metrics = R("results", "m2_fractions", f"m2_{tag}_metrics.json")
    if tag == "f100":
        return {"val": R("preds", "m2_val.csv"), "test": R("preds", "m2_test.csv"),
                "metrics": metrics, "meta": R("preds", "m2_meta.json")}
    return {"val": R("preds", "m2_fractions", f"m2_{tag}_val.csv"),
            "test": R("preds", "m2_fractions", f"m2_{tag}_test.csv"), "metrics": metrics, "meta": None}


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def hardware(device):
    if device.type == "cuda":
        gpu = torch.cuda.get_device_name(0)
    elif device.type == "mps":
        gpu = "Apple Silicon GPU (MPS)"
    else:
        gpu = "none"
    return {"device": device.type, "cpu": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(), "gpu": gpu, "os": platform.system(),
            "python": platform.python_version(), "torch": torch.__version__}


def sync(device):
    """Wait for queued GPU work, so wall-clock timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def predict_scores(model, tok, texts, device, max_len, batch_size=128):
    """P(toxic) for each text. Batches are sorted by length so padding is minimal."""
    model.eval()
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])
    out = np.empty(len(texts), dtype=np.float32)
    for i in range(0, len(texts), batch_size):
        idx = order[i:i + batch_size]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**enc).logits.float()
        out[idx] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return out


def train(model, tok, texts, labels, val_texts, val_y, args, device, log, tag):
    """Fine-tune for args.epochs epochs; return the state dict of the best epoch (val AUROC)."""
    texts, labels = list(texts), np.asarray(labels)
    n = len(texts)
    steps_per_epoch = (n + args.batch_size - 1) // args.batch_size
    total = steps_per_epoch * args.epochs
    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for k, p in model.named_parameters() if not any(s in k for s in no_decay)], "weight_decay": 0.01},
        {"params": [p for k, p in model.named_parameters() if any(s in k for s in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    use_amp = device.type == "cuda"  # fp16 mixed precision on NVIDIA GPUs (about 2x faster on a T4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(SEED)
    best = {"auroc": -1.0, "epoch": None, "state": None}
    epochs = []
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(n)
        t0, run_loss = time.time(), 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch_size:(s + 1) * args.batch_size]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=args.max_len,
                      padding=True, return_tensors="pt").to(device)
            y = torch.as_tensor(labels[idx], dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            run_loss += loss.item()
            if (s + 1) % args.log_every == 0 or s + 1 == steps_per_epoch:
                el = time.time() - t0
                eta = el / (s + 1) * (steps_per_epoch - s - 1)
                log(f"[{tag}] epoch {ep} step {s + 1}/{steps_per_epoch} loss {run_loss / (s + 1):.4f} "
                    f"({el / 60:.1f} min, ~{eta / 60:.0f} min left in epoch)")
        sync(device)
        ep_s = time.time() - t0
        auc = float(roc_auc_score(val_y, predict_scores(model, tok, val_texts, device, args.max_len)))
        epochs.append({"epoch": ep, "train_loss": run_loss / steps_per_epoch, "val_select_auroc": auc,
                       "epoch_seconds": round(ep_s, 1)})
        log(f"[{tag}] epoch {ep}: val AUROC (n={len(val_y)}) = {auc:.4f}, epoch time {ep_s / 60:.1f} min")
        if auc > best["auroc"]:
            best = {"auroc": auc, "epoch": ep, "state": copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})}
    return best, epochs


def run_fraction(df, frac, args, device, log):
    tag = f"f{int(round(frac * 100))}"
    suffix = "_smoke" if args.smoke else ""
    paths = out_paths(tag, args.smoke)
    sub_path = test_subsample_path()
    set_seed(SEED)
    tr = get_split(df, "train")
    if frac < 1.0:
        tr = tr.sample(frac=frac, random_state=SEED).reset_index(drop=True)  # same sample as Method 1
    va, te = get_split(df, "val"), get_split(df, "test")
    if args.smoke:  # tiny run to check the pipeline end to end, not for reporting
        tr = tr.sample(n=min(2000, len(tr)), random_state=SEED).reset_index(drop=True)
        keep = set(pd.read_csv(R("splits", "val_tune_3000.csv"))["id"])
        va = va[va["id"].isin(keep)].reset_index(drop=True)
        keep = set(pd.read_csv(sub_path)["id"])
        te = te[te["id"].isin(keep)].reset_index(drop=True)
    log(f"[{tag}{suffix}] train n={len(tr)}, device={device.type}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    lens = np.array([len(x) for x in tok(tr["text"].sample(n=min(20_000, len(tr)), random_state=SEED).tolist())["input_ids"]])
    trunc = float((lens > args.max_len).mean())
    log(f"[{tag}] tokens per comment: median {np.median(lens):.0f}, p95 {np.percentile(lens, 95):.0f}; "
        f"{trunc:.1%} truncated at {args.max_len}")

    # 1-3. Fine-tune, choosing the epoch by AUROC on a fixed val sample
    sel = va.sample(n=min(N_VAL_SELECT, len(va)), random_state=SEED)
    t0 = time.time()
    best, epochs = train(model, tok, tr["text"], tr["y"].values, sel["text"].tolist(), sel["y"].values,
                         args, device, log, tag)
    train_s = time.time() - t0  # includes the per-epoch val checks
    model.load_state_dict(best["state"])
    model.to(device)
    if not args.smoke:
        ck = R("checkpoints", f"m2_{tag}")
        model.save_pretrained(ck); tok.save_pretrained(ck)

    va_s = predict_scores(model, tok, va["text"], device, args.max_len)
    pd.DataFrame({"id": va["id"], "score": va_s, "split": "val"}).to_csv(paths["val"], index=False)

    # 4. Shared threshold protocol: tune on the fixed 3,000-comment val sample only
    tune_ids = set(pd.read_csv(R("splits", "val_tune_3000.csv"))["id"])
    m = va["id"].isin(tune_ids).values
    thr, f_at = tune_threshold(va["y"].values[m], va_s[m])
    log(f"[{tag}] best epoch={best['epoch']}; shared-protocol threshold={thr:.4f} (val_tune macro-F1 {f_at:.4f})")

    # 5. Test: score the test split (timed), plus single-comment latency
    sync(device); t2 = time.time()
    te_s = predict_scores(model, tok, te["text"], device, args.max_len)
    sync(device); batch_s = time.time() - t2
    pd.DataFrame({"id": te["id"], "score": te_s, "split": "test"}).to_csv(paths["test"], index=False)
    single = []
    for txt in te["text"].sample(n=min(200, len(te)), random_state=SEED):
        t3 = time.perf_counter()
        predict_scores(model, tok, [txt], device, args.max_len)
        sync(device)
        single.append(time.perf_counter() - t3)
    sub_ids = set(pd.read_csv(sub_path)["id"])
    sm = te["id"].isin(sub_ids).values
    res_sub = evaluate(te["y"].values[sm], te_s[sm], te.loc[sm, IDENTITIES], thr)
    res_full = None if args.smoke else evaluate(te["y"].values, te_s, te[IDENTITIES], thr)

    meta = {
        "method": f"{MODEL_NAME} fine-tuned (all layers + 2-way head), cross-entropy, softmax P(toxic)",
        "train_fraction": frac, "n_train": int(len(tr)), "smoke": bool(args.smoke),
        "hyperparameters": {"max_len": args.max_len, "batch_size": args.batch_size, "lr": args.lr,
                            "weight_decay": 0.01, "warmup": 0.06, "schedule": "linear",
                            "max_epochs": args.epochs, "grad_clip": 1.0, "seed": SEED,
                            "mixed_precision": "fp16" if device.type == "cuda" else "none"},
        "share_truncated": trunc, "epochs": epochs, "best_epoch": best["epoch"],
        "threshold": thr, "threshold_rule": "max macro-F1 on splits/val_tune_3000.csv (shared protocol)",
        "cost": {"train_seconds_featurize_plus_final_fit": round(train_s, 1),  # key name shared with M1 for the tables
                 "train_seconds": round(train_s, 1),
                 "batch_inference_seconds_test": round(batch_s, 2),
                 "batch_latency_ms_per_comment": round(1000 * batch_s / len(te), 4),
                 "single_comment_latency_ms_median": round(1000 * float(np.median(single)), 3),
                 "single_comment_latency_ms_p95": round(1000 * float(np.percentile(single, 95)), 3),
                 "n_parameters": int(sum(p.numel() for p in model.parameters())),
                 "hardware": hardware(device)},
    }
    out = {**meta, "test_subsample_3000": res_sub,
           "test_subsample_file": os.path.relpath(sub_path, HERE).replace("\\", "/"),
           "test_subsample_provisional": bool(subsample_is_provisional(sub_path))}
    if res_full is not None:
        out["test_full"] = res_full
    with open(paths["metrics"], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    if paths["meta"]:  # training settings and cost for the results table (evaluate.score_method reads it)
        info = {k: v for k, v in meta.items() if k not in ("threshold", "threshold_rule", "smoke")}
        info.update({"method": "DistilBERT (distilbert-base-uncased), fine-tuned",
                     "training_script": "method2_distilbert.py (run on Colab with colab_method2.ipynb)",
                     "fraction_runs": "5% and 25% runs: preds/m2_fractions/, results/m2_fractions/"})
        with open(paths["meta"], "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
    if res_full is not None:
        log(f"[{tag}] TEST full: macroF1={res_full['macro_f1']:.4f} AUROC={res_full['auroc']:.4f} "
            f"P={res_full['toxic_precision']:.4f} R={res_full['toxic_recall']:.4f} "
            f"WGA={res_full['worst_group_acc']:.4f} ({res_full['worst_group']})")
    log(f"[{tag}] TEST sub3000: macroF1={res_sub['macro_f1']:.4f} AUROC={res_sub['auroc']:.4f} "
        f"WGA={res_sub['worst_group_acc']:.4f} ({res_sub['worst_group']})")
    return meta


def main(fractions=(1.0, 0.25, 0.05), args=None, df=None):
    for d in (("smoke",) if args.smoke else ("preds/m2_fractions", "results/m2_fractions", "checkpoints")):
        os.makedirs(R(d), exist_ok=True)
    device = pick_device()
    with open(R("smoke", "m2_log.txt") if args.smoke else R("results", "m2_log.txt"), "a", encoding="utf-8") as logf:
        def log(msg):
            line = time.strftime("%H:%M:%S ") + msg
            print(line, flush=True)
            logf.write(line + "\n")
            logf.flush()
        if df is None:
            df = load_civilcomments()
        for frac in fractions:
            run_fraction(df, frac, args, device, log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.25, 0.05])
    ap.add_argument("--epochs", type=int, default=2, help="max epochs; the best one by val AUROC is kept")
    ap.add_argument("--max-len", type=int, default=128, help="max WordPiece tokens per comment")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--log-every", type=int, default=200, help="log every N training steps")
    ap.add_argument("--smoke", action="store_true", help="2,000 train comments, 1 epoch, 3k val/test only")
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.log_every = 1, 20
    main(a.fractions, a)
