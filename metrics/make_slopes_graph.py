"""Figure 3 of the paper draft: configuration-level sensitivity to patch subsampling.

For every dataset, encoder x aggregator configuration and fold, the slope of macro-AUC against log10(p)
(pp macro-AUC per decade of the patch sampling ratio p) is fitted by ordinary least squares through the five
ratios. One point per configuration and fold (4 encoders x 4 aggregators x 5 folds = 80 per dataset), coloured
and shaped by aggregator and jittered horizontally; the solid black bar marks the mean, the dashed bar the median over all points of the dataset.
With complete data, this mean equals the slope of a single least-squares line through all runs of the dataset.
A positive slope means AUC drops as fewer patches are sampled. The means are printed to the console.

Two panels: (a) subsampling at training only, i.e. the trained model is tested on all patches
(column 100_test_auc_macro), (b) subsampling at training and inference (column test_auc_macro).

    python make_slopes_graph.py --results ../data/train_results.csv --fig-save-dir out/
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REGIMES = [
    ("100_test_auc_macro", "(a) Subsampling at training only"),
    ("test_auc_macro", "(b) Subsampling at training and inference"),
]

# same colours and markers as the aggregators in make_overall_scores_graph.py (Figure 1);
# markers differ as well, so identity never relies on colour alone.
AGGREGATOR_STYLE = {
    "ABMIL": ("#0072B2", "o"),
    "CLAM": ("#D55E00", "^"),
    "MeanPooling": ("#999999", "D"),
    "WiKG": ("#009E73", "s"),
}
FALLBACK_COLORS = ["#009E73", "#CC79A7", "#999999", "#000000"]
FALLBACK_MARKERS = ["v", "P", "X", "*"]


def aggregator_styles(names):
    styles, k = {}, 0
    for name in names:
        if name in AGGREGATOR_STYLE:
            styles[name] = AGGREGATOR_STYLE[name]
        else:
            styles[name] = (FALLBACK_COLORS[k % len(FALLBACK_COLORS)], FALLBACK_MARKERS[k % len(FALLBACK_MARKERS)])
            k += 1
    return styles


def fold_slopes(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """One row per (dataset, encoder, aggregator, fold): least-squares slope of metric vs. log10(p)."""
    rows = []
    for (ds, enc, agg, fold), fr in df.groupby(["dataset", "encoder", "model_name", "current_fold"]):
        fm = fr.groupby("patch_sampling_ratio")[metric].mean().sort_index().dropna()
        if len(fm) < 5:
            print(f"warning: {ds} / {enc} / {agg} / fold {fold}: slope fitted on {len(fm)} of 5 ratios")
        if len(fm) >= 2:
            rows.append(dict(dataset=ds, encoder=enc, aggregator=agg, fold=fold, n_ratios=len(fm),
                             slope=np.polyfit(np.log10(fm.index.values), fm.values, 1)[0]))
    return pd.DataFrame(rows)


def make_graph(df: pd.DataFrame, out_path: str = "out/", show: bool = False):
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    datasets = sorted(df["dataset"].unique())
    aggregators = sorted(df["model_name"].unique())
    styles = aggregator_styles(aggregators)

    fig, axes = plt.subplots(1, len(REGIMES), figsize=(7.2, 2.8), sharey=True, squeeze=False)
    tables = []
    for ax, (metric, title) in zip(axes[0], REGIMES):
        sl = fold_slopes(df, metric)
        sl.insert(0, "regime", metric)
        tables.append(sl)
        rng = np.random.default_rng(0)                  # fixed jitter, identical between runs
        print(f"\n{title} ({metric}): mean slope over all configuration x fold points (pp AUC per decade of p)")
        for i, ds in enumerate(datasets):
            s = sl[sl["dataset"] == ds]
            for _, r in s.iterrows():
                color, marker = styles[r["aggregator"]]
                ax.plot(i + rng.uniform(-0.28, 0.28), r["slope"], marker=marker, color=color, ms=2.8,
                        mfc="white", mew=0.8, alpha=0.85, ls="none")
            mean = s["slope"].mean()
            ax.hlines(mean, i - 0.36, i + 0.36, color="black", lw=1.6, zorder=5)
            ax.hlines(s["slope"].median(), i - 0.36, i + 0.36, color="black", lw=1.3, ls=(0, (3, 2)), zorder=5)
            print(f"  {ds:<12} mean {mean:6.2f}   median {s['slope'].median():6.2f}   n = {len(s)}")
        ax.axhline(0, color="0.3", lw=0.8, ls="--", zorder=0)
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets)
        ax.set_xlim(-0.6, len(datasets) - 0.4)
        ax.set_title(title, loc="left")
        ax.grid(True, axis="y", color="0.9", lw=0.6)
    axes[0, 0].set_ylabel("slope (pp AUC per decade of $p$)")

    handles = [Line2D([], [], color=styles[a][0], marker=styles[a][1], mfc="white", mew=1.1, ms=4, ls="none", label=a)
               for a in aggregators]
    handles.append(Line2D([], [], color="black", lw=1.6, label="mean"))
    handles.append(Line2D([], [], color="black", lw=1.3, ls=(0, (3, 2)), label="median"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "config_slopes"
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    pd.concat(tables).round(3).to_csv(out.with_suffix(".csv"), index=False)  # every plotted slope
    if show:
        plt.show()
    plt.close(fig)


def load_result_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=False, default="../data/train_results.csv")
    ap.add_argument("--fig-save-dir", required=False, default="out/")
    args = ap.parse_args()

    df = load_result_df(args.results)
    make_graph(df, out_path=args.fig_save_dir)


if __name__ == '__main__':
    main()
