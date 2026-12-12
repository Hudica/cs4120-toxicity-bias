# Method 3: Llama Guard 3 8B

We use Llama Guard 3 8B as a toxicity classifier. Each comment is put in Llama Guard's prompt
as the `Agent` turn, with a one-category "incivility" policy (`civ_c`) instead of the default
safety categories. The score is P("unsafe") / (P("safe") + P("unsafe")) for the first output
token. The final model adds a LoRA adapter trained on this score. The prompt and the scoring
stay the same.

Run all commands from this folder. The scripts read the dataset CSV
(`../data/all_data_with_identities.csv`, downloaded by `python ../data.py`), `../splits/` and
`../evaluate.py`. They write to `data/` and `checkpoints/` (both ignored by git) and `results/`.

## Final model

- LoRA with r = 64, alpha = 128, dropout 0.05 on the attention and MLP projections of all 32
  layers (168M trainable parameters). The base model is frozen in bf16.
- Trained for one epoch on 160,000 training comments: every comment with a non-zero toxicity
  or subtype score (110,642) plus 49,358 random comments with all scores at zero.
- Loss: binary cross-entropy between the score and 0.5 * label + 0.5 * toxicity fraction.
  During training only, a small extra head also predicts the six toxicity subtypes.
- AdamW, lr 1e-4, cosine schedule, batch size 32.
- Settings were chosen on validation AUROC. Only the final run was scored on the test subsample.
- The adapter is on Hugging Face: [harry2546/Llama-Guard-3-8B-fairness-lora](https://huggingface.co/harry2546/Llama-Guard-3-8B-fairness-lora).

## Results

Test subsample, threshold tuned on val_tune_3000:

| Method | Training comments | F1 | AUROC | P | R | WGA | Max identity FPR |
|---|---|---|---|---|---|---|---|
| Method 1: TF-IDF + LR | 269,038 | 0.766 | 0.876 | 0.745 | 0.608 | 0.520 | 36.8% |
| Method 3: zero-shot | 0 | 0.672 | 0.767 | 0.630 | 0.452 | 0.425 | 25.1% |
| Method 3: LoRA | 4,000 | 0.755 | 0.871 | 0.782 | 0.548 | 0.480 | 21.1% |
| Method 3: LoRA | 20,000 | 0.820 | 0.916 | 0.774 | 0.736 | 0.665 | 31.8% |
| Method 3: LoRA (r = 16) | 80,000 | 0.825 | 0.926 | 0.787 | 0.734 | 0.665 | 29.1% |
| Method 3: LoRA (final) | 160,000 | 0.838 | 0.930 | 0.814 | 0.741 | 0.670 | 28.3% |

The final threshold is 0.370. The overall FPR is 8.1%; the highest identity FPRs are White
(28.3%) and Black (21.8%).

Cost, using hosted API prices from December 2026 (sources in `m3_deliver.py`):
- Inference: 342 prompt tokens + 1 output token per comment at $0.20 per 1M tokens, so about
  $0.07 per 1,000 predictions. On our RTX 5090 it takes 28 ms per comment.
- Training: 52.7M tokens at Together AI's Llama 3.1 8B fine-tuning price ($0.34-0.38 per 1M),
  so $18-20. On our GPU it took 7.1 hours and 25.3 GB of memory.

## Reproduce

On CPU, from the saved scores:

```bash
pip install -r ../requirements.txt
python shared_splits.py
python m3_deliver.py      # writes ../preds/m3_*.csv and ../results/m3_metrics.json
cd .. && python make_figures_tables.py
```

On GPU (16 GB for scoring, about 26 GB for training). You need access to the gated
Llama Guard 3 model on Hugging Face.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # needed for RTX 50-series
pip install -r requirements.txt
huggingface-cli login

python prepare_data.py --wilds-csv ../data/all_data_with_identities.csv
python shared_splits.py

# zero-shot scores
for s in shared_val_tune shared_test_sub; do
  python experiments.py run --data data/$s.csv --out results/hidden/$s --variants civ_c_agent
done

# final model: either download the adapter
for s in shared_val_tune shared_test_sub; do
  python experiments.py run --data data/$s.csv --out results/lora/l13_160k_info_r64_mlp_aux_lr1e-4/$s \
    --variants civ_c_agent --lora harry2546/Llama-Guard-3-8B-fairness-lora
done
# or train it (about 7 hours) and score it
BIG="--lr 1e-4 --r 64 --alpha 128 --targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj --aux-weight 1.0"
python lora_train.py --name l13_160k_info_r64_mlp_aux_lr1e-4 --train data/train_informative160k.csv $BIG
bash lora_score.sh l13_160k_info_r64_mlp_aux_lr1e-4

# smaller runs for the data-efficiency curve
python lora_train.py --name l4_4k_lr1e-4 --train data/train_20k.csv --n 4000 --lr 1e-4
python lora_train.py --name l0_20k_lr1e-4 --train data/train_20k.csv --lr 1e-4
python lora_train.py --name l1_80k_lr2e-4 --lr 2e-4
for r in l4_4k_lr1e-4 l0_20k_lr1e-4 l1_80k_lr2e-4; do bash lora_score.sh $r; done

python m3_deliver.py
```

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | Makes the training, dev and validation files from the WILDS CSV |
| `shared_splits.py` | Turns the shared split ids into data files for Method 3 |
| `run_llamaguard.py` | Llama Guard prompt, default policy and scoring |
| `experiments.py` | Scores a data file with one or more prompts, with an optional LoRA adapter (`--lora`) |
| `evaluate.py` | Metrics for Method 3's own splits (same as `../evaluate.py`) |
| `lora_train.py` | LoRA training; keeps the adapter with the best dev AUROC |
| `lora_score.sh` | Scores dev, validation and test files with a trained adapter |
| `m3_deliver.py` | Writes the predictions and `results/m3_metrics.json`, including cost |
| `results/` | Saved scores and training summaries used by `m3_deliver.py` |
