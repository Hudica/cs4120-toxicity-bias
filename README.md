# CS4120 Group 13 — Unintended Bias in Toxicity Detection (Method 1 + shared evaluation)

Part of the CS4120 (Fall 2026) final project comparing three toxicity classifiers on CivilComments (WILDS):
TF-IDF + logistic regression (Method 1, this code), fine-tuned DistilBERT (Method 2), and Llama Guard 3 8B (Method 3).
This mini-repo contains the data loader, the **shared evaluation script that all three methods must use**,
Method 1, and the results tables and figures.

## Setup
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install pandas numpy scipy scikit-learn matplotlib tabulate jinja2
```
Tested with Python 3, scikit-learn 1.9.1, CPU only.

## Data
We use `all_data_with_identities.csv`, the file the official `wilds` package (v2.0.0) loads for CivilComments.
* Official source: `wilds.get_dataset("civilcomments", download=True)`, which downloads from
  `https://worksheets.codalab.org/rest/bundles/0x8cd3de0634154aeaad2ee6eb96723c6e/contents/blob/`.
  **As of Oct 21, 2026, that CodaLab URL fails with an expired TLS certificate.**
* Mirror we used: the Hugging Face dataset `shlomihod/civil-comments-wilds`
  (`https://huggingface.co/datasets/shlomihod/civil-comments-wilds/resolve/main/all_data_with_identities.csv`, about 273 MB).
  Its split sizes match the published WILDS split sizes exactly: train 269,038 / val 45,180 / test 133,782 (448,000 total).
* Put the file at `../data/all_data_with_identities.csv` (relative to this folder) or set `CIVILCOMMENTS_CSV=/path/to/file.csv`.
  The dataset is not committed (too large); use this link.

`data.py` applies the same rules as the WILDS loader: the official `split` column; toxic = `toxicity >= 0.5`;
the 8 identities (male, female, LGBTQ, christian, muslim, other_religions, black, white) count as mentioned if their score is `>= 0.5`.
It also drops the 2 rows with missing text (1 train, 1 test), which leaves train 269,037 / val 45,180 / test 133,781.

## Scripts (run from this folder)
| Step | Command | Output |
|---|---|---|
| 1. Evaluation subsamples | `python make_subsample.py` | `splits/*.csv` (ids) |
| 2. Method 1 (100%, 25%, 5% of train) | `python method1_tfidf_lr.py --fractions 1.0 0.25 0.05` | `preds/m1_f*_{val,test}.csv`, `results/m1_f*_metrics.json`, `results/m1_top_features.csv`, `results/m1_log.txt` |
| 3. Error-analysis seed | `python error_analysis.py` | `results/m1_top25_features.md`, `results/m1_false_positive_examples.md` (top-scoring identity false positives, plus clearly non-toxic ones with gold toxicity ≤ 0.1; duplicates removed) |
| 4. Tables + figures | `python make_figures_tables.py` | `results/main_results.{md,tex}`, `results/m1_per_identity_test.{md,tex}`, `figures/*.png` (`fpr_by_identity.png`, `fpr_by_identity_subsample3000.png`, `bias_aucs_by_identity.png`, `learning_curve.png`, `toxic_rate_by_identity_train.png`) |
| Any method: evaluate a predictions CSV | see below | metrics JSON |

On the 8-vCPU Linux VM we used, step 2 takes roughly 15–25 minutes; most of it is the 100% run. Peak memory is about 3 GB.

### Subsamples (`make_subsample.py`), PROVISIONAL
**Vicente owns the official 3,000-comment subsample.** These files are placeholders so we can develop tonight;
replace them when the official ids exist and re-run the evaluation.
* `splits/test_subsample_3000_PROVISIONAL.csv`: 3,000 test comments, seed 42. It contains 150 comments per (identity × label) cell
  for all 16 cells, sampled without replacement in a fixed order (a comment can count toward several cells, so most cells end up with more than 150),
  for 2,400 identity-mentioning comments. It adds 600 comments that mention no identity, stratified at that pool's natural toxic rate.
  The result is 32.5% toxic and over-represents identities, so its absolute numbers are **not** comparable to the full test set.
* `splits/val_subsample_3000_PROVISIONAL.csv`: the same design on val (for Llama Guard analyses, if needed).
* `splits/val_tune_3000.csv`: 3,000 val comments drawn **uniformly at random** (seed 42). This is the shared threshold-tuning set.

## Shared evaluation protocol (`evaluate.py`): every method must use this
**Scores.** Each method outputs one continuous score in [0,1] per comment: LR P(toxic), DistilBERT softmax P(toxic),
and for Llama Guard the probability of the `Unsafe` decision token, renormalized over {Safe, Unsafe}.

**Threshold (addresses the grader's feedback: "tune thresholds the same way for all three methods, since that directly changes your fairness numbers").**
1. Score the same tuning set, `splits/val_tune_3000.csv` (3,000 random val comments, natural distribution; small enough for Llama Guard).
2. `tune_threshold(y, score)` returns the t that maximizes **macro-F1** on that set (predict toxic iff score ≥ t). It searches every distinct score value and breaks ties toward 0.5.
3. Freeze t and apply it unchanged to every test evaluation (full test and subsample). We use no per-identity thresholds and no tuning on test.

Threshold-free metrics (AUROC and the bias AUCs) do not depend on t. For Method 1 we also report the threshold that full-val tuning would give, as a sanity check.

**Metrics (`evaluate(y_true, scores, identities, threshold)`).**
* Overall: macro-F1, AUROC, precision / recall / F1 on the toxic class, accuracy, and overall FPR on non-toxic comments.
* Worst-group accuracy over the **16 (identity × label) groups** used by WILDS (8 identities × {non-toxic, toxic}).
  A comment that mentions several identities belongs to several groups. The two groups with no identity mentioned
  (`none_nontoxic`, `none_toxic`) are reported but **excluded** from the minimum, to stay comparable with WILDS.
* Per identity g, where background = comments not mentioning g (Borkan et al., 2019):
  subgroup AUC (comments mentioning g), BPSN AUC (background toxic ∪ subgroup non-toxic),
  BNSP AUC (background non-toxic ∪ subgroup toxic), and FPR on non-toxic comments mentioning g.

**CLI** (predictions CSV with columns `id,score,split`):
```bash
python evaluate.py --preds preds/m2_val.csv --subsample splits/val_tune_3000.csv --tune-only   # -> threshold
python evaluate.py --preds preds/m2_test.csv --split test --threshold <t> --out results/m2_test_full.json
python evaluate.py --preds preds/m2_test.csv --split test --subsample splits/test_subsample_3000_PROVISIONAL.csv \
                   --threshold <t> --out results/m2_test_sub3000.json
```
To add Method 2 or 3 to the main table and figures, write `results/m2_metrics.json` / `results/m3_metrics.json` with keys
`threshold`, `cost`, `test_full`, `test_subsample_3000_PROVISIONAL` (same layout as `results/m1_f100_metrics.json`)
and re-run `make_figures_tables.py`.

## Method 1 details (`method1_tfidf_lr.py`)
* Features: word 1–2-gram TF-IDF (min_df 3, max 200k features) concatenated with char_wb 3–5-gram TF-IDF (min_df 5, max 300k), sublinear tf, float32.
  The vocabulary and IDF are fit on a seeded 100k-comment subset of the training data when the training fraction is larger
  than that (memory limit), and then applied to all training comments.
* Classifier: `LogisticRegression(class_weight="balanced", solver="lbfgs", tol=1e-6, max_iter=3000)`, with C ∈ {0.25, 1, 4} chosen by **validation AUROC** on the full val split.
* Data efficiency: random 5% / 25% / 100% of train (seed 42), with C re-tuned and the threshold re-derived for each fraction using the same protocol.
* Cost: wall-clock featurization and final-fit time, batch and single-comment inference latency, and hardware are recorded in the metrics JSON.

## Current Method 1 results (run of Oct 21, 2026; full numbers in `results/`)
Shared-protocol threshold, CPU only (8 vCPU Intel Xeon VM, 16.8 GB RAM, no GPU).

| Train data | n train | Threshold | Macro-F1 | AUROC | Toxic P / R | Worst-group acc (group) |
|---|---|---|---|---|---|---|
| 100% | 269,037 | 0.698 | 0.782 | 0.923 | 0.618 / 0.607 | 0.528 (Christian, toxic) |
| 25% | 67,259 | 0.540 | 0.760 | 0.905 | 0.527 / 0.647 | 0.553 (Christian, toxic) |
| 5% | 13,452 | 0.609 | 0.714 | 0.865 | 0.573 / 0.418 | 0.344 (Christian, toxic) |

Full test set (133,781 comments). On the provisional 3k subsample the 100% model gets macro-F1 0.766, AUROC 0.876,
worst-group accuracy 0.520 (Christian, toxic). Training (featurize + final fit) took 289 s at 100%,
plus 288 s total for the 3-value C grid; batch inference is about 0.31 ms per comment and single-comment latency about 1.2 ms (median).
Highest per-identity FPRs on non-toxic test comments: Black 0.269, White 0.236, LGBTQ 0.208 (overall FPR 0.048).
