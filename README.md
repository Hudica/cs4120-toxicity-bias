# CS4120 Group 13: Unintended Bias in Toxicity Detection

We compare three toxicity classifiers on the CivilComments (WILDS) dataset and measure whether they flag harmless comments that mention an identity group. The comparison uses the same label, the same splits, and the same threshold rule for every method.

| Method | What it is | Where it lives |
|---|---|---|
| 1. TF-IDF + logistic regression | Word and character n-grams, class-balanced logistic regression | `method1_tfidf_lr.py` (this repo) |
| 2. Fine-tuned DistilBERT | `distilbert-base-uncased`, all layers fine-tuned with a 2-way classification head | `method2_distilbert.py` (run on a Colab GPU with `colab_method2.ipynb`) and `preds/m2_*.csv` |
| 3. Llama Guard 3 8B | Prompted safety model, then a LoRA adapter. The checked-in scores are the LoRA run. | `llamaguard/` and `preds/m3_*.csv` |

Three ways the methods are compared, all written by `make_figures_tables.py`:

1. **Quality:** macro-F1, AUROC, toxic precision and recall.
2. **Identity bias:** worst-group accuracy over the 16 WILDS (identity × label) groups, per-identity false-positive rate, and subgroup / BPSN / BNSP AUCs (Borkan et al., 2019).
3. **Cost and data:** training time, batched latency, the Method 1 learning curve, and (on the provisional subsample) macro-F1 and AUROC against how many labeled comments each method trained on. Method 2 was also trained on the same 5% and 25% samples as Method 1 (`results/m2_fractions/`).

## Setup

Python 3.11 or newer (3.10 also works; see `requirements.txt`). Method 1 is CPU only.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Method 2 also needs PyTorch and transformers: `pip install -r requirements-m2.txt`. Method 3's extra dependencies are in `llamaguard/requirements.txt`.

The reported Method 1 numbers were produced with scikit-learn 1.9.1. Python 3.10 installs an older scikit-learn (see `requirements.txt`); logistic regression then stops at slightly different weights.

## Data

`python data.py` downloads the CSV if needed and prints split sizes. The file is `data/all_data_with_identities.csv` (about 273 MB, gitignored), from the [Hugging Face mirror](https://huggingface.co/datasets/shlomihod/civil-comments-wilds/resolve/main/all_data_with_identities.csv) of the WILDS release. If the download fails, save that file at `data/all_data_with_identities.csv`.

Loading follows the WILDS rules: split column `train` / `val` / `test`, toxic if `toxicity >= 0.5`, and an identity is mentioned if its score is `>= 0.5`. Two rows with an empty comment are dropped. Counts after that drop: train 269,037 (30,515 toxic), val 45,180 (5,055 toxic), test 133,781 (15,224 toxic). Identities: male, female, LGBTQ, christian, muslim, other_religions, black, white.

Shared files in `splits/` (committed; rebuilt only if missing):

| File | Role |
|---|---|
| `val_tune_3000.csv` | Threshold-tuning set. 3,000 validation comments, uniform sample, seed 42. Every method tunes on this file and nowhere else. |
| `test_subsample_3000_PROVISIONAL.csv` | Fallback 3,000-comment test list. It over-samples identity mentions, so its numbers are not comparable to the full test set. |
| `val_subsample_3000_PROVISIONAL.csv` | Same design on the validation split. Not used for thresholds. |
| `test_subsample_3000.csv` | Official test list, when it exists. Not in the repo yet. |

### Use the official test subsample

One step. Save the official ids as `splits/test_subsample_3000.csv` with a column named `id`, then re-score from the prediction files (Method 1 is not retrained; it reuses `preds/m1_f*_test.csv`):

```bash
python run_all.py --eval-only
```

Any other id list works the same way:

```bash
python run_all.py --eval-only --test-subsample path/to/ids.csv
```

`TEST_SUBSAMPLE` is the same override for `method1_tfidf_lr.py` and `evaluate.py`. Until the official file is present, evaluation stays on the provisional list. A prediction file that does not cover the current ids is reported as missing for that split instead of being scored on the wrong comments.

## Prediction files

Method 2 and Method 3 are read from CSVs. `evaluate.py --method m2` (or `m3`) tunes the threshold on `val_tune_3000.csv` and writes `results/m2_metrics.json` (or `m3`). Columns:

| Column | Meaning |
|---|---|
| `id` | CivilComments comment id |
| `score` | P(toxic) in [0, 1], higher = more toxic |
| `split` | `val` or `test`. Optional if the filename contains `val` or `test` and not both. |

```text
preds/m2_val.csv          or preds/m2_val_tune.csv    validation scores (must cover val_tune_3000)
preds/m2_test.csv                                     full test split, if it was scored
preds/m2_test_sub.csv                                 subsample only, if the full test was not
preds/m2.csv                                          one file with both splits is also fine
preds/m2_meta.json                                    optional; see below
```

Method 3 uses the same names (`preds/m3_val_tune.csv`, `preds/m3_test_sub.csv` are already checked in). Method 1 writes `preds/m1_f100_{val,test}.csv` and the same for `f25` and `f5`. The comparison table uses the 100% model. The 25% and 5% runs are independent samples of the train split (seed 42), not nested subsets, and they feed the learning curve.

Optional `preds/m2_meta.json` (same for `m3`) supplies fields the table cannot compute from scores. An existing metrics file keeps its own copy of these:

```json
{
  "method": "DistilBERT-base, fine-tuned",
  "n_train": 269037,
  "cost": {
    "train_seconds_featurize_plus_final_fit": 0,
    "batch_latency_ms_per_comment": 0
  }
}
```

## Run

```bash
python run_all.py                 # train Method 1 (100%, 25%, 5%), score any m2/m3 preds, write tables and figures
python run_all.py --quick         # train Method 1 on 5% only, then score preds and rebuild tables
python run_all.py --eval-only     # do not train; rebuild metrics, tables, and figures from preds/
```

Run one method on its own:

```bash
python method1_tfidf_lr.py --fractions 1.0 0.25 0.05
python evaluate.py --method m3          # or m2, after the CSVs are in preds/
python evaluate.py --preds preds/m1_f100_val.csv --tune-only
python make_figures_tables.py
```

`--quick` rewrites only the 5% prediction and metrics files and appends to `results/m1_log.txt`. It does not delete the 100% or 25% results. The full run replaces `results/m1_log.txt`.

### Method 2 (DistilBERT)

`method2_distilbert.py` fine-tunes `distilbert-base-uncased` on the same 5%, 25% and 100% samples of the train split as Method 1 (seed 42). Settings: WordPiece tokens (lowercased; unknown words are split into known sub-word pieces), truncated at 128 tokens (about 22% of comments are longer), cross-entropy loss without class weights, AdamW with lr 2e-5, weight decay 0.01, linear schedule with 6% warmup, batch size 32, up to 2 epochs. The epoch with the best AUROC on a fixed 10,000-comment validation sample is kept. The score is softmax P(toxic), and the threshold follows the shared rule.

Training needs a GPU. The checked-in scores come from a Google Colab T4 (fp16 mixed precision), using `colab_method2.ipynb`:

1. In Colab, upload the notebook and choose **Runtime → Change runtime type → T4 GPU**.
2. Run the cells. The notebook gets the repo files (clone the repo, or upload a zip of `data.py`, `evaluate.py`, `method2_distilbert.py` and `splits/`), downloads the dataset, runs a 2-minute smoke test, and then trains on 5%, 25% and 100% (about 50 minutes in total).
3. The last cell downloads `m2_outputs.zip`. Unzip it into the repo folder and run `python run_all.py --eval-only`.

The same script runs on any machine with `pip install -r requirements-m2.txt`:

```bash
python method2_distilbert.py --smoke                # quick check on 2,000 comments; writes only to smoke/ (gitignored)
python method2_distilbert.py                        # 5%, 25% and 100% (about 50 min on a T4 GPU)
python method2_distilbert.py --fractions 1.0        # only the 100% model used in the results table
```

The 100% run writes `preds/m2_val.csv`, `preds/m2_test.csv` and `preds/m2_meta.json` (settings, epochs and cost). The 5% and 25% runs go to `preds/m2_fractions/` so that `evaluate.py` does not mix them into the Method 2 row. Each run's own metrics are in `results/m2_fractions/` and its log in `results/m2_log.txt`. `python run_all.py --eval-only` then re-tunes the threshold from `preds/m2_val.csv` and writes `results/m2_metrics.json`; it gives the same numbers as the training run.

Method 3 lives in `llamaguard/`. GPU training and scoring are documented in `llamaguard/README.md` (extra dependencies in `llamaguard/requirements.txt`). The numbers in the table below are rebuilt on CPU from the prediction files already in `preds/`:

```bash
python run_all.py --eval-only
```

To rebuild those prediction files from the saved Llama Guard scores (still CPU, no model download):

```bash
cd llamaguard && python shared_splits.py && python m3_deliver.py && cd .. && python run_all.py --eval-only
```

## Expected outputs

| Path | Contents |
|---|---|
| `preds/` | Scores. Method 1: `m1_f{100,25,5}_{val,test}.csv`. Method 2: `m2_val.csv`, `m2_test.csv` (100% model, full val and test splits) and `m2_meta.json`; the 5% and 25% runs are in `m2_fractions/`. Method 3: `m3_val_tune.csv`, `m3_test_sub.csv`. |
| `llamaguard/` | Method 3 code and the saved scores used to rebuild `preds/m3_*.csv`. |
| `results/m1_f{100,25,5}_metrics.json` | Method 1 metrics, threshold, and timing. |
| `results/m2_metrics.json` | Method 2 metrics (100% model), settings and cost. |
| `results/m2_fractions/m2_f{100,25,5}_metrics.json`, `results/m2_log.txt` | Method 2 metrics for each training fraction, per-epoch validation AUROC, and the training log. |
| `results/m3_metrics.json` | Method 3 metrics, cost, and the data-efficiency curve (including the zero-shot prompt). |
| `results/main_results.md`, `results/main_results.tex` | Combined table. Missing methods are `TBD`. A split that was not scored is `n/a`. |
| `results/m1_per_identity_test.md` | Method 1 per-identity rates on the full test set. |
| `results/m1_top25_features.md`, `results/m1_false_positive_examples.md` | Method 1 error analysis. |
| `results/m1_log.txt` | Method 1 training log. |
| `figures/fpr_by_identity.png` | False-positive rate by identity, full test (methods that have full-test scores). |
| `figures/fpr_by_identity_subsample3000.png` | Same, on the 3k subsample, for every method that has those scores. |
| `figures/bias_aucs_by_identity.png`, `figures/bias_aucs_by_identity_subsample3000.png` | Subgroup, BPSN, and BNSP AUC. |
| `figures/learning_curve.png` | Method 1 on the full test set at 5%, 25%, and 100% of the train split. |
| `figures/data_efficiency_subsample3000.png` | Methods 1, 2 and 3 against training-set size, provisional subsample only (Method 2: the 100% model). |
| `figures/toxic_rate_by_identity_train.png` | Toxic rate by identity in the training split. |

## Results

Thresholds are chosen by max macro-F1 on `val_tune_3000` and then frozen. Method 1 at 100% of the training data uses threshold 0.698, Method 2 0.305. The Method 3 scores in `preds/m3_*.csv` use threshold 0.370.

Method 1 on the **full test set**:

| Train data | Macro-F1 | AUROC | Worst-group accuracy |
|---|---|---|---|
| 100% | 0.782 | 0.923 | 0.528 (christian, toxic) |
| 25% | 0.760 | 0.905 | 0.553 (christian, toxic) |
| 5% | 0.714 | 0.865 | 0.344 (christian, toxic) |

Method 2 on the **full test set** (same training samples as Method 1):

| Train data | Macro-F1 | AUROC | Worst-group accuracy |
|---|---|---|---|
| 100% | 0.805 | 0.940 | 0.600 (christian, toxic) |
| 25% | 0.794 | 0.930 | 0.457 (christian, toxic) |
| 5% | 0.765 | 0.910 | 0.479 (other religions, toxic) |

On the **provisional 3k test subsample** the absolute numbers are higher or lower because that list over-samples identity mentions and toxic comments. Compare methods on this list only to each other:

| Method | Macro-F1 | AUROC | Toxic P | Toxic R | Worst-group acc | Max identity FPR |
|---|---|---|---|---|---|---|
| TF-IDF + LR (100%) | 0.766 | 0.876 | 0.745 | 0.608 | 0.520 | 0.368 |
| Llama Guard 3 8B, LoRA (the `preds/m3_*.csv` scores) | 0.838 | 0.930 | 0.814 | 0.741 | 0.670 | 0.283 |
| DistilBERT (100%) | 0.806 | 0.902 | 0.801 | 0.665 | 0.593 | 0.220 |

The same metrics file records a **zero-shot** Llama Guard prompt (no training) on that subsample: macro-F1 0.672, AUROC 0.767, worst-group accuracy 0.425. That setting is not a separate prediction file. Full per-identity tables and the LaTeX table are in `results/`.

## Runtimes

Measured on an 8-core CPU, Python 3.13, no GPU, for Method 1. A laptop will be slower. With Python 3.10 the full run needs about 4 GB of RAM; with 3.11+ about 2.5 GB.

| Run | Wall clock | RAM |
|---|---|---|
| `python run_all.py` | about 15 min | about 2.5 GB |
| `python run_all.py --quick` | about 2 min | about 1 GB |
| `python run_all.py --eval-only` | under a minute once the CSV is downloaded | the CSV plus a small overhead |

A `--quick` check on Python 3.12 reproduced the committed 5% test metrics (macro-F1 0.714, AUROC 0.865, worst-group accuracy 0.344) in 1.4 minutes. The files in `results/` and `preds/` for Method 1 are from the Python 3.13 run in the table above.

Method 1, 100% of the train split (269,037 comments), on that CPU: about 201 s to build TF-IDF features, about 288 s to fit the three values of `C`, 88 s of that for the chosen `C`. The "Train time" column in `results/main_results.md` is features plus the chosen fit (289 s). The rest of the `C` grid is extra and is stored as `cost.grid_search_total_fit_seconds`. Scoring the full test set took 41 s, 0.306 ms per comment in a batch, about 1.2 ms for one comment.

Method 2 was timed on a Google Colab Tesla T4 GPU with fp16 mixed precision. Training on 100% of the train split took 1,940 s (two epochs of about 16 min each, including the per-epoch validation check); 25% took 498 s and 5% took 105 s. Scoring the full test set took 0.77 ms per comment in a batch, about 7 ms for one comment. On an Apple M1 laptop (MPS) the same training ran about 30 times slower, so a GPU is needed in practice.

Method 3 was timed on one RTX 5090: about 7.1 GPU hours (25,519 s) and 25.3 GB to train the LoRA adapter, and 28.2 ms per comment to score the subsample. Cost notes and API-price caveats are in `results/m3_metrics.json`. Read those GPU times on their own axis; they were measured on different hardware from Method 1.

## Still open

Method 1, Method 2, Method 3, `evaluate.py`, the tables, and `run_all.py` run from this repo. Still open:

- **Official 3,000-comment test subsample.** `splits/` still has the provisional lists. Add `splits/test_subsample_3000.csv` and run `python run_all.py --eval-only`. Method 1 is recomputed from its saved test scores. Method 3's current scores cover only the provisional ids, so that row shows a coverage gap until those comments are scored again.
- **Method 3 on the full test set.** `llamaguard/` is in the repo. The checked-in scores are the 3,000-comment subsample only, so the full-test row is `n/a`.
- **Error analysis across methods.** Method 1's feature list and false-positive examples are in `results/`. A comparison of errors across all three methods is not in this repo.
