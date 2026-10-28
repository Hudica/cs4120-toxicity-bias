# CS4120 Group 13: Unintended Bias in Toxicity Detection

Work in progress for the CS4120 (Fall 2026) final project. We compare three toxicity classifiers on the CivilComments (WILDS) dataset and check whether they unfairly flag harmless comments that mention identity groups.

| Method | Status |
|---|---|
| 1. TF-IDF + logistic regression | Initial version done (`method1_tfidf_lr.py`) |
| 2. Fine-tuned DistilBERT | TODO |
| 3. Zero-shot Llama Guard 3 | TODO |

## Setup
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install pandas numpy scipy scikit-learn matplotlib tabulate jinja2
```

## Data
The dataset is too large to commit. Download `all_data_with_identities.csv` (about 273 MB) from the
[Hugging Face mirror](https://huggingface.co/datasets/shlomihod/civil-comments-wilds/resolve/main/all_data_with_identities.csv)
and put it at `../data/all_data_with_identities.csv`, or set `CIVILCOMMENTS_CSV=/path/to/file.csv`.

## How to run (from this folder)
1. `python make_subsample.py`: builds the evaluation subsamples in `splits/`.
2. `python method1_tfidf_lr.py --fractions 1.0 0.25 0.05`: trains Method 1 and writes predictions and metrics.
3. `python error_analysis.py`: lists top features and example false positives.
4. `python make_figures_tables.py`: builds the results tables and figures.

`evaluate.py` is the shared evaluation script. Every method uses the same threshold-tuning set and the same metrics (macro-F1, AUROC, worst-group accuracy, and per-identity bias AUCs and false positive rates).

## Initial results (Method 1, full test set)
| Train data | Macro-F1 | AUROC | Worst-group accuracy |
|---|---|---|---|
| 100% | 0.782 | 0.923 | 0.528 |
| 25% | 0.760 | 0.905 | 0.553 |
| 5% | 0.714 | 0.865 | 0.344 |

## TODO
- Replace the provisional 3,000-comment test subsample in `splits/` with the official one and re-run the evaluation.
- Add Method 2 (DistilBERT) and Method 3 (Llama Guard 3).
- Error analysis across all three methods.
- Final comparison tables and figures.
