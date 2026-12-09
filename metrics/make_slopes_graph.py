"""Figure 3 of the paper draft: configuration-level sensitivity to patch subsampling.

For every dataset, encoder x aggregator configuration and fold, the slope of macro-AUC against log10(p)
(pp macro-AUC per decade of the patch sampling ratio p) is fitted by ordinary least squares through the five
ratios. One point per configuration and fold (4 encoders x 4 aggregators x 5 folds = 80 per dataset), coloured
and shaped by aggregator and jittered horizontally; the solid black bar marks the mean, the dashed bar the median over all points of the dataset.
With complete data, this mean equals the slope of a single least-squares line through all runs of the dataset.
A positive slope means AUC drops as fewer patches are sampled. The means are printed to the console.

Two regimes, each saved as its own file (no panel titles, to be stacked as sub-figures in LaTeX):
  config_slopes_train_only.{pdf,png}       subsampling at training only, i.e. the trained model is tested on
                                           all patches (column 100_test_auc_macro)
  config_slopes_train_inference.{pdf,png}  subsampling at training and inference (column test_auc_macro)
Both files have the same width (one text column, 3.4 in), plot area and y-range; by default only the second
file carries the legend (--legend last|all|none). All slopes go into config_slopes.csv.

    python make_slopes_graph.py --results ../data/train_results.csv --fig-save-dir out/
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REGIMES = [  # column, description, file name suffix
    ("100_test_auc_macro", "Subsampling at training only", "train_only"),
    ("test_auc_macro", "Subsampling at training and inference", "train_inference"),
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
# ---- layout of the separate panel files ----------------------------------------------------------------------
# Every panel is saved as its own file with a fixed axes box (in inches) and without bbox_inches="tight", so the
# files of both regimes have exactly the same width and plot area. Stacked in LaTeX with
# \includegraphics[width=\linewidth]{...} they are scaled identically and their axes line up.
FIG_WIDTH = 3.4                                         # one text column of a two-column journal (in)
AX_HEIGHT = 1.9                                         # height of the plot area (in)
MARGIN = dict(left=0.52, right=0.06, top=0.12, bottom=0.42)
LEGEND_ROW = 0.17                                       # height per legend row (in)


def new_panel(legend_rows: int = 0):
    """Figure with one axes of fixed size; legend_rows > 0 reserves room for a legend below the x-axis label."""
    legend_h = legend_rows * LEGEND_ROW + (0.06 if legend_rows else 0.0)
    height = MARGIN["top"] + AX_HEIGHT + MARGIN["bottom"] + legend_h
    fig = plt.figure(figsize=(FIG_WIDTH, height))
    ax = fig.add_axes([MARGIN["left"] / FIG_WIDTH, (MARGIN["bottom"] + legend_h) / height,
                       (FIG_WIDTH - MARGIN["left"] - MARGIN["right"]) / FIG_WIDTH, AX_HEIGHT / height])
    return fig, ax


def show_legend(i: int, n: int, mode: str) -> bool:
    """--legend last: only in the last file (bottom of the stack); all: in every file; none: nowhere."""
    return mode == "all" or (mode == "last" and i == n - 1)


def save_panel(fig, out_dir: Path, stem: str, suffix: str):
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}_{suffix}.{ext}", dpi=300)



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


def make_graph(df: pd.DataFrame, out_path: str = "out/", legend: str = "last", show: bool = False):
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    datasets = sorted(df["dataset"].unique())
    aggregators = sorted(df["model_name"].unique())
    styles = aggregator_styles(aggregators)
    handles = [Line2D([], [], color=styles[a][0], marker=styles[a][1], mfc="white", mew=1.1, ms=4, ls="none", label=a)
               for a in aggregators]
    handles.append(Line2D([], [], color="black", lw=1.6, label="mean"))
    handles.append(Line2D([], [], color="black", lw=1.3, ls=(0, (3, 2)), label="median"))
    n_legend_cols = 3
    legend_rows = -(-len(handles) // n_legend_cols)

    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables, figs = [], []
    for k_reg, (metric, title, suffix) in enumerate(REGIMES):
        with_legend = show_legend(k_reg, len(REGIMES), legend)
        fig, ax = new_panel(legend_rows=legend_rows if with_legend else 0)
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
        ax.set_xticklabels(datasets, fontsize=6.5)
        ax.set_xlim(-0.6, len(datasets) - 0.4)
        ax.set_ylabel("slope (pp AUC per decade of $p$)")
        ax.grid(True, axis="y", color="0.9", lw=0.6)
        if with_legend:
            fig.legend(handles=handles, loc="lower center", ncol=n_legend_cols, frameon=False,
                       bbox_to_anchor=(0.5, 0.0), fontsize=6.5, handlelength=1.6, columnspacing=1.2,
                       handletextpad=0.4)
        figs.append((fig, ax, suffix))

    # same y-range in both files (as the former shared y-axis)
    lo = min(ax.get_ylim()[0] for _, ax, _ in figs)
    hi = max(ax.get_ylim()[1] for _, ax, _ in figs)
    for fig, ax, suffix in figs:
        ax.set_ylim(lo, hi)
        save_panel(fig, out_dir, "config_slopes", suffix)
        if show:
            plt.show()
        plt.close(fig)
    pd.concat(tables).round(3).to_csv(out_dir / "config_slopes.csv", index=False)  # every plotted slope


def load_result_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=False, default="../data/train_results.csv")
    ap.add_argument("--fig-save-dir", required=False, default="out/")
    ap.add_argument("--legend", choices=["last", "all", "none"], default="last",
                    help="legend only in the training + inference file (default, bottom of the stack), "
                         "in both files, or in none")
    args = ap.parse_args()

    df = load_result_df(args.results)
    make_graph(df, out_path=args.fig_save_dir, legend=args.legend)


if __name__ == '__main__':
    main()
