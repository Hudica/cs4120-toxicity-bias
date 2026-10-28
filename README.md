# CS4120 Group 13: Unintended Bias in Toxicity Detection

Work in progress for the CS4120 (Fall 2026) final project. We compare three toxicity classifiers on the CivilComments (WILDS) dataset and check whether they unfairly flag harmless comments that mention identity groups.

| Method | Status |
|---|---|
| 1. TF-IDF + logistic regression | Initial version done (`method1_tfidf_lr.py`) |
| 2. Fine-tuned DistilBERT | TODO |
| 3. Zero-shot Llama Guard 3 | TODO |

## Setup
Python 3.11 or newer (3.10 also works, see `requirements.txt`). CPU only, no GPU needed.
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python run_all.py            # full run: about 15 min, about 2.5 GB of RAM
python run_all.py --quick    # quick check (5% of the training data only): about 2 min, about 1 GB of RAM
```
The first run downloads the dataset (`all_data_with_identities.csv`, about 273 MB) from the
[Hugging Face mirror](https://huggingface.co/datasets/shlomihod/civil-comments-wilds/resolve/main/all_data_with_identities.csv)
into `data/` (not committed). If the download fails, save that file as `data/all_data_with_identities.csv` yourself.
Times were measured on an 8-core CPU with Python 3.13; a laptop may take somewhat longer. (With Python 3.10 the full run needs about 4 GB of RAM.)

The full run trains Method 1 on 100%, 25% and 5% of the training data, evaluates each on the full test set,
and prints the results table below. It writes:
- `preds/`: predicted toxicity scores for the val and test comments.
- `results/`: metrics per run (`m1_f100_metrics.json`, ...), a log, the results tables, top features and example false positives.
- `figures/`: per-identity false positive rates, bias AUCs, learning curve, toxic rate by identity.

The quick mode only rewrites the 5% outputs.

`evaluate.py` is the shared evaluation script. Every method uses the same threshold-tuning set (`splits/val_tune_3000.csv`) and the same metrics (macro-F1, AUROC, worst-group accuracy, and per-identity bias AUCs and false positive rates).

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
