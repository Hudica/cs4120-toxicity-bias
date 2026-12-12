"""LoRA fine-tuning of Llama Guard 3 8B on the civ_c_agent prompt.

The input is exactly the prompt used for scoring (civ_c policy, comment as the Agent
reply). Only the decision is trained: at the last prompt token the model's logits for
"unsafe" and "safe" give z = logit(unsafe) - logit(safe), and sigmoid(z) is the same
renormalized P(unsafe) that experiments.py reads. The loss is binary cross-entropy of
sigmoid(z) against the mixed target 0.5 * y + 0.5 * toxicity (annotator fraction), the
target used for the probes. Scoring, thresholds and evaluation are unchanged; the trained
adapter is merged into the weights for scoring (`experiments.py run --lora DIR`).

Optional, from the Jigsaw Unintended Bias (Civil Comments) Kaggle solutions:
  --aux-weight L   auxiliary soft targets for the six toxicity subtypes (severe_toxicity,
                   obscene, sexual_explicit, identity_attack, insult, threat), predicted by a
                   linear head on the final hidden state at the decision position; loss =
                   main BCE + L * mean subtype BCE. The head is used only in training.
  --annot-weight   per-comment weight sqrt(min(toxicity_annotator_count, 20)), normalized
                   to mean 1, so labels from more raters count more.
Both read the extra columns from the WILDS CSV (--raw), joined on the comment index.

LoRA r=16, alpha=32, dropout 0.05 on q/k/v/o of all 32 layers (--targets adds e.g. the MLP
gate/up/down projections); the base model stays in
bf16, frozen. AdamW, cosine schedule with 3% warmup, effective batch 32 comments, one
epoch. dev_4k AUROC is computed --evals times per epoch and the best adapter is kept.

Usage:
  python lora_train.py --name l0_20k_lr1e-4 --train data/train_20k.csv --lr 1e-4
  python lora_train.py --name l1_80k_lr1e-4 --lr 1e-4      # 80k (default)
  python lora_train.py --name l4_4k --train data/train_20k.csv --n 4000 --lr 1e-4
  python lora_train.py --name l7_20k_r64_mlp --train data/train_20k.csv --r 64 --alpha 128 \
      --targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from experiments import POLICIES, build_prompt  # noqa: E402
from run_llamaguard import MODEL_ID, truncate  # noqa: E402

TRAIN_80K = "data/train_20k.csv,data/train_extra60k_a.csv,data/train_extra60k_b.csv"
POLICY, MODE = "civ_c", "agent"
SUBTYPES = ["severe_toxicity", "obscene", "sexual_explicit", "identity_attack", "insult", "threat"]


def encode(tok, texts):
    msgs = [truncate(tok, str(t), 512) for t in texts]
    prompts = [build_prompt(POLICIES[POLICY], m, MODE) for m in msgs]
    return [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]


def micro_batches(ids, idx, budget):
    """Split one batch (sorted by length) into micro-batches of at most `budget` tokens."""
    idx = sorted(idx, key=lambda i: len(ids[i]))
    out, cur = [], []
    for i in idx:
        if cur and (len(cur) + 1) * len(ids[i]) > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


def decision_logit(model, ids, batch, pad, device, safe_id, unsafe_id, hidden=False):
    """z = logit(unsafe) - logit(safe) at the last prompt token (left padding).
    With hidden=True also returns the final hidden state there (for the auxiliary head)."""
    L = max(len(ids[b]) for b in batch)
    inp = torch.tensor([[pad] * (L - len(ids[b])) + ids[b] for b in batch], device=device)
    att = torch.tensor([[0] * (L - len(ids[b])) + [1] * len(ids[b]) for b in batch], device=device)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    if hidden:
        lm = model.get_base_model()
        h = lm.model(input_ids=inp, attention_mask=att, position_ids=pos,
                     use_cache=False).last_hidden_state[:, -1]
        logits = lm.lm_head(h).float()
        return logits[:, unsafe_id] - logits[:, safe_id], h.float()
    logits = model(input_ids=inp, attention_mask=att, position_ids=pos, logits_to_keep=1,
                   use_cache=False).logits[:, -1].float()
    return logits[:, unsafe_id] - logits[:, safe_id]


@torch.no_grad()
def score_ids(model, ids, pad, device, safe_id, unsafe_id, budget=24000):
    model.eval()
    z = np.zeros(len(ids))
    for mb in micro_batches(ids, range(len(ids)), budget):
        for k in range(0, len(mb), 32):  # at most 32 prompts per forward pass
            part = mb[k:k + 32]
            z[part] = decision_logit(model, ids, part, pad, device, safe_id, unsafe_id).cpu().numpy()
    model.train()
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", default=TRAIN_80K, help="comma-separated training CSVs")
    ap.add_argument("--n", type=int, help="use only the first N training comments")
    ap.add_argument("--dev", default="data/dev_4k.csv")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj", help="modules to adapt")
    ap.add_argument("--batch", type=int, default=32, help="comments per optimizer step")
    ap.add_argument("--token-budget", type=int, default=12000, help="tokens per micro-batch")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--evals", type=int, default=4, help="dev evaluations per epoch")
    ap.add_argument("--mix", type=float, default=0.5, help="target = mix*y + (1-mix)*toxicity")
    ap.add_argument("--drop-band", help="lo,hi: leave out training comments with lo <= toxicity < hi")
    ap.add_argument("--aux-weight", type=float, default=0.0, help="weight of the subtype loss (0 = off)")
    ap.add_argument("--annot-weight", action="store_true", help="weight comments by annotator count")
    ap.add_argument("--raw", default="../data/all_data_with_identities.csv")
    ap.add_argument("--max-steps", type=int, help="stop early (timing pilot)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="checkpoints/lora")
    args = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    out = os.path.join(args.out_dir, args.name)
    os.makedirs(out, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tr = pd.concat([pd.read_csv(f, index_col=0) for f in args.train.split(",")])
    if args.n:
        tr = tr.iloc[:args.n]
    if args.drop_band:  # ablation: train only on comments the annotators agree on
        lo, hi = map(float, args.drop_band.split(","))
        tr = tr[~((tr["toxicity"] >= lo) & (tr["toxicity"] < hi))]
    dev = pd.read_csv(args.dev, index_col=0)
    t_train = (args.mix * tr["y"].values + (1 - args.mix) * tr["toxicity"].values).astype(np.float32)
    w_train = np.ones(len(tr), np.float32)
    if args.aux_weight or args.annot_weight:
        raw = pd.read_csv(args.raw, index_col=0, usecols=["Unnamed: 0", "toxicity"] + SUBTYPES +
                          ["toxicity_annotator_count"]).reindex(tr.index)
        assert np.allclose(raw["toxicity"].values, tr["toxicity"].values)
        aux_t = raw[SUBTYPES].fillna(0).values.astype(np.float32)
        if args.annot_weight:
            w_train = np.sqrt(np.minimum(raw["toxicity_annotator_count"].values, 20)).astype(np.float32)
            w_train /= w_train.mean()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad = tok.pad_token_id or tok.eos_token_id
    safe_id = tok("safe", add_special_tokens=False)["input_ids"][0]
    unsafe_id = tok("unsafe", add_special_tokens=False)["input_ids"][0]
    t0 = time.time()
    ids_tr = encode(tok, tr["comment_text"].fillna(""))
    ids_dev = encode(tok, dev["comment_text"].fillna(""))
    print(f"{len(ids_tr)} train / {len(ids_dev)} dev comments tokenized in {time.time() - t0:.0f}s; "
          f"mean train prompt {np.mean([len(x) for x in ids_tr]):.0f} tokens", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(args.device)
    model.config.use_cache = False
    cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                     target_modules=args.targets.split(","), task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)  # adapter weights are kept in fp32
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {n_train:,} ({100 * n_train / n_all:.2f}%)", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    if args.aux_weight:
        aux_head = torch.nn.Linear(model.config.hidden_size, len(SUBTYPES)).to(args.device)
        params += list(aux_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(ids_tr) * args.epochs / args.batch)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(args.warmup * steps)), steps)
    eval_at = set(round(steps * k / args.evals) for k in range(1, args.evals + 1))

    def dev_auc():
        z = score_ids(model, ids_dev, pad, args.device, safe_id, unsafe_id)
        return roc_auc_score(dev["y"].values, z), z

    log = open(os.path.join(out, "log.jsonl"), "a")
    auc0, _ = dev_auc()
    print(f"step 0: dev AUROC {auc0:.4f}", flush=True)
    log.write(json.dumps({"step": 0, "dev_auroc": auc0}) + "\n")
    best = {"dev_auroc": auc0, "step": 0}

    # One shuffled pass per epoch, repeated until there are enough comments for every step.
    order = []
    while len(order) < steps * args.batch:
        perm = list(range(len(ids_tr)))
        random.shuffle(perm)
        order += perm
    model.train()
    torch.cuda.reset_peak_memory_stats(args.device)
    torch.cuda.synchronize()
    t_start, step_loss, n_seen, train_s = time.time(), [], 0, 0.0
    for step in range(1, steps + 1):
        batch = order[(step - 1) * args.batch: step * args.batch]
        step_loss.append(0.0)
        for mb in micro_batches(ids_tr, batch, args.token_budget):
            t = torch.tensor(t_train[mb], device=args.device)
            w = torch.tensor(w_train[mb], device=args.device)
            if args.aux_weight:
                z, h = decision_logit(model, ids_tr, mb, pad, args.device, safe_id, unsafe_id, hidden=True)
                a = F.binary_cross_entropy_with_logits(
                    aux_head(h), torch.tensor(aux_t[mb], device=args.device), reduction="none").mean(-1)
            else:
                z = decision_logit(model, ids_tr, mb, pad, args.device, safe_id, unsafe_id)
                a = 0.0
            bce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
            # Divide by the full batch, not the micro-batch, so the accumulated gradient matches one step.
            loss = (w * (bce + args.aux_weight * a)).sum() / len(batch)
            loss.backward()
            step_loss[-1] += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        n_seen += len(batch)
        if step % 50 == 0 or step == steps:
            el = train_s + time.time() - t_start
            print(f"step {step}/{steps}  loss (last 50 steps) {np.mean(step_loss[-50:]):.4f}  "
                  f"{el / n_seen * 1000:.0f} ms/comment  ETA {(steps - step) * el / step / 60:.0f} min  "
                  f"peak {torch.cuda.max_memory_allocated(args.device) / 2**30:.1f} GB", flush=True)
        if step in eval_at:
            torch.cuda.synchronize()
            train_s += time.time() - t_start
            auc, _ = dev_auc()
            rec = {"step": step, "comments": n_seen, "dev_auroc": auc, "lr": sched.get_last_lr()[0],
                   "train_loss": float(np.mean(step_loss[-(steps // args.evals):])), "train_s": train_s}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            # Keep the adapter with the best dev AUROC. The untrained model at step 0 can win.
            if auc > best["dev_auroc"]:
                best = {"dev_auroc": auc, "step": step}
                model.save_pretrained(os.path.join(out, "best"))
            t_start = time.time()
    summary = {"name": args.name, "train": args.train, "n_train": len(ids_tr), "lr": args.lr,
               "r": args.r, "alpha": args.alpha, "dropout": args.dropout, "targets": args.targets,
               "batch": args.batch,
               "steps": steps, "epochs": args.epochs, "mix": args.mix, "drop_band": args.drop_band,
               "aux_weight": args.aux_weight, "annot_weight": args.annot_weight,
               "trainable_params": n_train, "dev_auroc_step0": auc0, "best": best,
               "train_s": train_s, "train_gpu_hours": train_s / 3600,
               "peak_mem_gb": torch.cuda.max_memory_allocated(args.device) / 2**30,
               "device": torch.cuda.get_device_name(args.device)}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
