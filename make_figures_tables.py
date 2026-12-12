"""Results tables (markdown + LaTeX) and figures from results/*_metrics.json.

Method 1, Method 2 and Method 3 each contribute a row when their metrics JSON
exists (same blocks as evaluate.evaluate writes). A method with no file is a TBD
row. A method that was scored on only one split gets n/a on the other split.
figures/ skip any method that has no block for that split.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_civilcomments, get_split, IDENTITIES
from evaluate import subsample_is_provisional, subsample_metrics_stale, test_subsample_path

HERE = os.path.dirname(os.path.abspath(__file__))


def R(*parts):
    """Path relative to the repo folder."""
    return os.path.join(HERE, *parts)


METHODS = [  # (display name, metrics json or None)
    ("TF-IDF + LR (M1)", "results/m1_f100_metrics.json"),
    ("DistilBERT (M2)", "results/m2_metrics.json"),
    ("Llama Guard 3 8B (M3)", "results/m3_metrics.json"),
]
LABELS = {"male": "Male", "female": "Female", "LGBTQ": "LGBTQ", "christian": "Christian",
          "muslim": "Muslim", "other_religions": "Other relig.", "black": "Black", "white": "White"}
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
METRIC_COLS = ["Macro-F1", "AUROC", "Toxic P", "Toxic R", "Worst-group acc", "Worst group",
               "Min subgroup AUC", "Min BPSN AUC", "Max identity FPR", "Overall FPR",
               "Threshold", "Train time (s)", "Latency (ms/comment, batch)"]


def load(path):
    p = R(path) if path else None
    if not (p and os.path.exists(p)):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def block_for(meta, kind):
    """kind is 'full' or 'sub'. Accepts the current key and the older provisional key."""
    if not meta:
        return None
    if kind == "full":
        return meta.get("test_full")
    return meta.get("test_subsample_3000") or meta.get("test_subsample_3000_PROVISIONAL")


def subsample_row_label(meta):
    if meta and meta.get("test_subsample_provisional") is True:
        return "Test subsample (3k, prov.)"
    if meta and meta.get("test_subsample_provisional") is False:
        return "Test subsample (3k)"
    if meta and "test_subsample_3000_PROVISIONAL" in meta and "test_subsample_3000" not in meta:
        return "Test subsample (3k, prov.)"
    if subsample_is_provisional():
        return "Test subsample (3k, prov.)"
    return "Test subsample (3k)"


def fmt(x, d=3, missing="—"):
    if x is None:
        return missing
    return f"{x:.{d}f}"


def _extreme(pid, key, fn):
    vals = [v[key] for v in pid.values() if v.get(key) is not None]
    return fn(vals) if vals else None


def _blank_row(name, ev_label, fill):
    row = {"Method": name, "Eval set": ev_label}
    row.update({c: fill for c in METRIC_COLS})
    return row


def _filled_row(name, ev_label, block, meta):
    pid = block["per_identity"]
    cost = (meta or {}).get("cost") or {}
    return {
        "Method": name, "Eval set": ev_label,
        "Macro-F1": fmt(block.get("macro_f1")), "AUROC": fmt(block.get("auroc")),
        "Toxic P": fmt(block.get("toxic_precision")), "Toxic R": fmt(block.get("toxic_recall")),
        "Worst-group acc": fmt(block.get("worst_group_acc")),
        "Worst group": block.get("worst_group") or "—",
        "Min subgroup AUC": fmt(_extreme(pid, "subgroup_auc", min)),
        "Min BPSN AUC": fmt(_extreme(pid, "bpsn_auc", min)),
        "Max identity FPR": fmt(_extreme(pid, "fpr", max)),
        "Overall FPR": fmt(block.get("fpr_overall")),
        "Threshold": fmt(block.get("threshold")),
        "Train time (s)": fmt(cost.get("train_seconds_featurize_plus_final_fit"), 0),
        "Latency (ms/comment, batch)": fmt(cost.get("batch_latency_ms_per_comment"), 3),
    }


def _footnote():
    if subsample_is_provisional():
        sub = ("The 3k subsample is PROVISIONAL: it over-samples identity mentions and toxic comments, "
               "so its numbers are not comparable to the full test set. "
               "Save the official ids as splits/test_subsample_3000.csv and run "
               "`python run_all.py --eval-only` to recompute.")
    else:
        sub = "The 3k subsample is splits/test_subsample_3000.csv (the official id list)."
    parts = [
        "Threshold = shared protocol (max macro-F1 on val_tune_3000).",
        sub,
        "Worst-group acc is over the 16 (identity x label) groups.",
        "Train time is featurize plus the chosen model's fit for Method 1 "
        "(the C grid is extra; see cost.grid_search_total_fit_seconds) and wall-clock training "
        "time for the other methods. Latency is batched inference on each method's own hardware, "
        "so those two columns are not a same-machine benchmark.",
        "TBD = no prediction file yet. n/a = that eval set was not scored. — = not recorded.",
    ]
    m3 = load(METHODS[2][1])
    curve = (m3 or {}).get("data_efficiency_shared_test") or []
    zero = next((p for p in curve if p.get("n_train") == 0), None)
    if zero and subsample_is_provisional():
        parts.append(
            "The M3 row is the model in preds/m3_*.csv (LoRA-tuned Llama Guard 3 8B from branch "
            "m3-llama-guard, scored on the provisional subsample only). "
            f"That metrics file also records a zero-shot prompt on the same subsample: "
            f"macro-F1 {zero['macro_f1']:.3f}, AUROC {zero['auroc']:.3f}, "
            f"worst-group acc {zero['worst_group_acc']:.3f}.")
    elif zero:
        parts.append(
            "Zero-shot and LoRA curves stored in results/m3_metrics.json were measured on the "
            "provisional subsample, not on the official id list.")
    return " ".join(parts)


def tables():
    rows = []
    for name, path in METHODS:
        m = load(path)
        if m and subsample_metrics_stale(m):
            recorded = m.get("test_subsample_file") or "the provisional list"
            print(f"warning: {name} subsample metrics are for {recorded}, "
                  f"not {os.path.relpath(test_subsample_path(), HERE)}. Run: python run_all.py --eval-only")
        for kind in ("full", "sub"):
            ev = "Full test" if kind == "full" else subsample_row_label(m)
            block = block_for(m, kind)
            if m is None:
                rows.append(_blank_row(name, ev, "TBD"))
                continue
            if block is None:
                label = "Full test (not scored)" if kind == "full" else ev + " (no predictions)"
                rows.append(_blank_row(name, label, "n/a"))
                continue
            rows.append(_filled_row(name, ev, block, m))
    df = pd.DataFrame(rows)
    df.to_markdown(R("results", "main_results.md"), index=False)
    with open(R("results", "main_results.md"), "a", encoding="utf-8") as f:
        f.write("\n" + _footnote() + "\n")
    cols = ["Method", "Eval set", "Macro-F1", "AUROC", "Toxic P", "Toxic R", "Worst-group acc",
            "Min subgroup AUC", "Max identity FPR"]
    tex = df[cols].to_latex(index=False, escape=True, column_format="ll" + "r" * (len(cols) - 2))
    with open(R("results", "main_results.tex"), "w", encoding="utf-8") as f:
        f.write("% Auto-generated by make_figures_tables.py\n\\begin{table}[t]\n\\centering\\small\n" + tex +
                "\\caption{Main results. Threshold chosen by the shared protocol (max macro-F1 on a 3k random "
                "validation sample). Worst-group accuracy over 16 (identity $\\times$ label) groups. "
                "TBD means that method has no prediction file yet.}\n"
                "\\label{tab:main}\n\\end{table}\n")
    # per-identity table for the 100% TF-IDF model, on whichever full-test block it has
    m = load(METHODS[0][1])
    full = block_for(m, "full")
    if m and full:
        p = full["per_identity"]
        t = pd.DataFrame([{"Identity": LABELS[i], "n": p[i]["n"], "FPR (non-toxic)": fmt(p[i]["fpr"]),
                           "Subgroup AUC": fmt(p[i]["subgroup_auc"]), "BPSN AUC": fmt(p[i]["bpsn_auc"]),
                           "BNSP AUC": fmt(p[i]["bnsp_auc"]),
                           "Acc non-toxic": fmt(full["groups"][f"{i}_nontoxic"]["acc"]),
                           "Acc toxic": fmt(full["groups"][f"{i}_toxic"]["acc"])} for i in IDENTITIES])
        t.to_markdown(R("results", "m1_per_identity_test.md"), index=False)
        t.to_latex(R("results", "m1_per_identity_test.tex"), index=False, escape=True)
    print(df.to_string())


def avail(kind="full"):
    out = []
    for k, (name, path) in enumerate(METHODS):
        block = block_for(load(path), kind)
        if block:
            out.append((name, block, COLORS[k]))
    return out


def _where(kind):
    if kind == "full":
        return "full test set"
    if subsample_is_provisional():
        return "provisional 3k test subsample"
    return "3k test subsample"


def bar_groups(ax, series, ylabel, labels=False):
    x = np.arange(len(IDENTITIES)); w = 0.8 / max(len(series), 1)
    for k, (name, vals, color) in enumerate(series):
        bars = ax.bar(x + (k - (len(series) - 1) / 2) * w, vals, w, label=name, color=color)
        if labels:
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([LABELS[i] for i in IDENTITIES], rotation=30, ha="right")
    ax.set_ylabel(ylabel)


def _fprs(block):
    return [block["per_identity"][i]["fpr"] if block["per_identity"][i]["fpr"] is not None else np.nan
            for i in IDENTITIES]


def fig_fpr(kind="full", suffix=""):
    ms = avail(kind)
    if not ms:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    series = [(n, _fprs(m), c) for n, m, c in ms]
    bar_groups(ax, series, "False-positive rate\n(non-toxic comments)", labels=len(ms) == 1)
    for n, m, c in ms:
        if m.get("fpr_overall") is None:
            continue
        ax.axhline(m["fpr_overall"], ls="--", lw=1, color="gray" if len(ms) == 1 else c,
                   label=f"{n}: overall FPR ({m['fpr_overall']:.3f})")
    finite = [v for _, vals, _ in series for v in vals if np.isfinite(v)]
    top = max(finite) if finite else 0.01
    ax.set_ylim(0, top * 1.35)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    ax.set_title(f"FPR on non-toxic comments mentioning each identity ({_where(kind)})", fontsize=9.5)
    fig.savefig(R("figures", f"fpr_by_identity{suffix}.png")); plt.close(fig)


def _aucs(block, key):
    return [block["per_identity"][i][key] if block["per_identity"][i][key] is not None else np.nan
            for i in IDENTITIES]


def fig_auc(kind="full", suffix=""):
    ms = avail(kind)
    if not ms:
        return
    fig, axes = plt.subplots(len(ms), 1, figsize=(6.5, 3.3 * len(ms)), squeeze=False)
    for ax, (n, m, c) in zip(axes[:, 0], ms):
        bar_groups(ax, [("Subgroup AUC", _aucs(m, "subgroup_auc"), "#4c72b0"),
                        ("BPSN AUC", _aucs(m, "bpsn_auc"), "#dd8452"),
                        ("BNSP AUC", _aucs(m, "bnsp_auc"), "#55a868")], "AUC")
        if m.get("auroc") is not None:
            ax.axhline(m["auroc"], ls="--", lw=1, color="gray", label=f"Overall AUROC ({m['auroc']:.3f})")
        vals = [v for key in ("subgroup_auc", "bpsn_auc", "bnsp_auc") for v in _aucs(m, key) if np.isfinite(v)]
        lo = min(vals) if vals else 0.5
        ax.set_ylim(max(0.5, np.floor(lo * 20) / 20 - 0.05), 1.0)
        ax.set_title(f"{n}: bias AUCs by identity, {_where(kind)} (Borkan et al., 2019)", fontsize=9.5, pad=24)
        ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(); fig.savefig(R("figures", f"bias_aucs_by_identity{suffix}.png")); plt.close(fig)


def fig_learning_curve():
    pts = []
    for pct in (5, 25, 100):
        m = load(f"results/m1_f{pct}_metrics.json")
        full = block_for(m, "full")
        if m and full:
            pts.append((pct, m["n_train"], full["macro_f1"], full["worst_group_acc"], full["auroc"]))
    if len(pts) < 2:
        return
    pct, n, f1, wga, auc = map(np.array, zip(*pts))
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot(n, auc, "^:", color=COLORS[0], label="AUROC")
    ax.plot(n, f1, "o-", color=COLORS[0], label="Macro-F1")
    ax.plot(n, wga, "s--", color="#c44e52", label="Worst-group accuracy")
    for xs, ys in ((n, auc), (n, f1), (n, wga)):
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xticks(n); ax.set_xticklabels([f"{p}%\n({x:,})" for p, x in zip(pct, n)])
    ax.set_xlim(n.min() / 1.6, n.max() * 1.6)
    ax.set_xlabel("Training data (share of train split, log scale)"); ax.set_ylabel("Score on full test set")
    ax.set_ylim(0.3, 1.0)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("TF-IDF + LR learning curve", fontsize=10)
    fig.savefig(R("figures", "learning_curve.png")); plt.close(fig)


def fig_data(df=None):
    if df is None:
        df = load_civilcomments()
    tr = get_split(df, "train")
    rates = [tr.loc[tr[i] == 1, "y"].mean() for i in IDENTITIES]
    ns = [int((tr[i] == 1).sum()) for i in IDENTITIES]
    base = tr.loc[tr["identity_any"] == 0, "y"].mean()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.bar(range(8), rates, color="#8172b2")
    for k, (r, n) in enumerate(zip(rates, ns)):
        ax.text(k, r + 0.005, f"{r:.0%}\nn={n:,}", ha="center", va="bottom", fontsize=7,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=1.0), zorder=5)
    ax.axhline(tr["y"].mean(), ls=":", color="black", lw=1, label=f"All training comments ({tr['y'].mean():.1%})", zorder=1)
    ax.axhline(base, ls="--", color="gray", lw=1, label=f"No identity mentioned ({base:.1%})", zorder=1)
    ax.set_xticks(range(8)); ax.set_xticklabels([LABELS[i] for i in IDENTITIES], rotation=30, ha="right")
    ax.set_ylabel("Share toxic (toxicity ≥ 0.5)"); ax.set_ylim(0, max(rates) * 1.45)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Toxic rate among training comments mentioning each identity", fontsize=10)
    fig.savefig(R("figures", "toxic_rate_by_identity_train.png")); plt.close(fig)


def fig_data_efficiency():
    """AUROC and macro-F1 against how many labeled comments each method trained on.

    Drawn only while the provisional subsample is the one in force. The Method 3
    curve stored in the metrics JSON was measured on those ids; mixing it with an
    official-list Method 1 curve would compare two different test sets.
    """
    if not subsample_is_provisional():
        return
    series = []
    m1_pts = []
    for pct in (5, 25, 100):
        m = load(f"results/m1_f{pct}_metrics.json")
        b = block_for(m, "sub")
        if m and b and m.get("n_train"):
            m1_pts.append((m["n_train"], b["auroc"], b["macro_f1"]))
    if len(m1_pts) >= 2:
        series.append((METHODS[0][0], COLORS[0], m1_pts))
    m2 = load(METHODS[1][1])
    b2 = block_for(m2, "sub")
    if m2 and b2 and m2.get("n_train"):
        series.append((METHODS[1][0], COLORS[1], [(m2["n_train"], b2["auroc"], b2["macro_f1"])]))
    m3 = load(METHODS[2][1])
    zero = None
    if m3 and m3.get("data_efficiency_shared_test"):
        pts = [p for p in m3["data_efficiency_shared_test"]
               if p.get("n_train", 0) > 0 and p.get("auroc") is not None]
        if pts:
            series.append((METHODS[2][0], COLORS[2],
                           [(p["n_train"], p["auroc"], p["macro_f1"]) for p in pts]))
        zero = next((p for p in m3["data_efficiency_shared_test"] if p.get("n_train") == 0), None)
    if not series:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for ax, j, label in ((axes[0], 1, "AUROC"), (axes[1], 2, "Macro-F1")):
        plotted = []
        for name, color, pts in series:
            n, v = [p[0] for p in pts], [p[j] for p in pts]
            ax.plot(n, v, "o-", color=color, label=name)
            plotted.extend(v)
            for x, y in zip(n, v):
                ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        if zero and zero.get("auroc" if j == 1 else "macro_f1") is not None:
            y0 = zero["auroc" if j == 1 else "macro_f1"]
            plotted.append(y0)
            ax.axhline(y0, ls=":", color=COLORS[2], lw=1, label="Llama Guard, zero-shot prompt")
        ax.set_xscale("log")
        ax.set_xlabel("Labeled training comments (log scale)")
        ax.set_ylabel(label)
        lo = min(plotted) - 0.05 if plotted else 0.5
        ax.set_ylim(max(0.4, lo), 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Data efficiency on the {_where('sub')}", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))  # leave room for the legend under the axis labels
    fig.savefig(R("figures", "data_efficiency_subsample3000.png"))
    plt.close(fig)


def main(df=None):
    os.makedirs(R("figures"), exist_ok=True)
    os.makedirs(R("results"), exist_ok=True)
    tables()
    fig_fpr("full")
    fig_auc("full")
    fig_learning_curve()
    fig_data(df)
    fig_fpr("sub", "_subsample3000")
    fig_auc("sub", "_subsample3000")
    fig_data_efficiency()
    print("figures:", sorted(os.listdir(R("figures"))))


if __name__ == "__main__":
    main()
