"""Figure 2 of the paper draft: mean paired difference in macro-AUC to full sampling (p = 1.0).

Two regimes, each saved as its own file (no panel titles, to be stacked as sub-figures in LaTeX):
  *_train_only.{pdf,png}       subsampling at training only, i.e. the trained model is tested on all patches
                               (column 100_test_auc_macro)
  *_train_inference.{pdf,png}  subsampling at training and inference (column test_auc_macro)
Both files have the same width (one text column, 3.4 in) and the same plot area; by default only the second
file carries the legend (--legend last|all|none). The numbers of both regimes go into one CSV.
One line per dataset; each point is the mean over all encoder x aggregator configurations and folds of
AUC(p) - AUC(1.0), paired within (configuration, fold).

Error bars (--bars):
  range  (default) minimum and maximum of the five per-fold means, where each fold mean averages the
         paired differences over all encoder x aggregator configurations. Purely descriptive: shows the
         best and the worst patient split. Does not show differences between configurations.
  mixed  95 % CI from the crossed random-effects model  delta ~ 1 + (1|configuration) + (1|fold),
         solved in closed form for the balanced configuration x fold table (two-way random-effects ANOVA),
         with Satterthwaite degrees of freedom. Same model as lme4/lmerTest. Configurations with missing
         folds at a ratio are dropped for that ratio (a warning is printed).
  naive  1.99 x SD / sqrt(n), treating all (configuration, fold) pairs as independent. This is what the
         first paper draft used; it is too narrow because runs of the same configuration and of the same
         fold are correlated. Kept only to reproduce the old figure.

Plot style (--style):
  lines  one point per ratio and dataset (mean), connected across ratios, with --bars as error bars.
  box    (default) one box-whisker plot per ratio and dataset, drawn over all paired differences (every configuration
         x fold), boxes of different datasets offset horizontally. Box = interquartile range, line = median,
         whiskers = the most extreme values within 1.5 x IQR of the box, dots = values beyond the whiskers.
         --bars is ignored. Output files: delta_vs_full_sampling_box_*.
         Each panel has its own y-range (--ylim-train-only, default -15 10; --ylim-train-inference,
         default -30 10); values beyond it are not dropped from the statistics but drawn as a triangle at
         the edge of the axis with the number of such values.
         The mean and median of every box are printed to the console (dataset x ratio table per regime);
         the CSV additionally has n, quartiles, min/max and the out-of-range counts.

    python make_delta_graph.py --results ../data/train_results.csv --fig-save-dir out/ [--style box|lines] [--bars range|mixed|naive]
"""
import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REGIMES = [  # column, description, file name suffix
    ("100_test_auc_macro", "Subsampling at training only", "train_only"),
    ("test_auc_macro", "Subsampling at training and inference", "train_inference"),
]
ID_COLS = ["encoder", "model_name", "current_fold"]

# fixed colours/markers for the four main datasets; anything else gets the fallback palette
DATASET_STYLE = {
    "CAMELYON16": ("#D55E00", "o"),
    "CAMELYON17": ("#E69F00", "^"),
    "TCGA-NSCLC": ("#0072B2", "s"),
    "TCGA-RCC": ("#56B4E9", "D"),
}
FALLBACK_COLORS = ["#009E73", "#CC79A7", "#999999", "#000000"]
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

FALLBACK_MARKERS = ["v", "P", "X", "*"]


def paired_deltas(df: pd.DataFrame, metric: str, dataset: str, ratio: float) -> pd.DataFrame:
    """Configuration x fold table of AUC(ratio) - AUC(1.0) for one dataset."""
    d = df[df["dataset"] == dataset]
    piv = d.pivot_table(index=ID_COLS, columns="patch_sampling_ratio", values=metric)
    delta = (piv[ratio] - piv[1.0]).rename("delta").reset_index()
    delta["configuration"] = delta["encoder"] + ":" + delta["model_name"]
    return delta.pivot(index="configuration", columns="current_fold", values="delta")


def mixed_ci(table: pd.DataFrame, level: float = 0.95):
    """Mean and CI half-width from the crossed random-effects model on a complete configuration x fold table."""
    incomplete = table.index[table.isna().any(axis=1)]
    if len(incomplete):
        warnings.warn(f"dropping {len(incomplete)} configuration(s) with missing folds: {list(incomplete)}")
        table = table.drop(index=incomplete)
    y = table.to_numpy(dtype=float)
    n_c, n_f = y.shape
    gm, rm, cm = y.mean(), y.mean(axis=1), y.mean(axis=0)
    ms_c = n_f * ((rm - gm) ** 2).sum() / (n_c - 1)
    ms_f = n_c * ((cm - gm) ** 2).sum() / (n_f - 1)
    ms_e = ((y - rm[:, None] - cm[None, :] + gm) ** 2).sum() / ((n_c - 1) * (n_f - 1))
    s2_c, s2_f = (ms_c - ms_e) / n_f, (ms_f - ms_e) / n_c

    # Var(grand mean) = s2_c / n_c + s2_f / n_f + s2_e / (n_c n_f), written in mean squares; a variance
    # component estimated below zero is set to zero (as REML does) and its term drops out.
    if s2_c > 0 and s2_f > 0:
        terms = [(ms_c, n_c - 1), (ms_f, n_f - 1), (-ms_e, (n_c - 1) * (n_f - 1))]
    elif s2_c > 0:
        terms = [(ms_c, n_c - 1)]
    elif s2_f > 0:
        terms = [(ms_f, n_f - 1)]
    else:  # no between-configuration or between-fold variance: all cells exchangeable
        terms = [(y.var(ddof=1), n_c * n_f - 1)]
    num = sum(t for t, _ in terms)
    var = num / (n_c * n_f)
    dof = num ** 2 / sum(t ** 2 / k for t, k in terms)   # Satterthwaite
    half = stats.t.ppf(0.5 + level / 2, dof) * np.sqrt(var)
    return gm, half


def fold_range(table: pd.DataFrame):
    """Mean over all (configuration, fold) pairs, and the min / max of the per-fold means."""
    fold_means = table.mean(axis=0, skipna=True)          # one value per fold, averaged over configurations
    m = float(np.nanmean(table.to_numpy(dtype=float)))
    return m, m - float(fold_means.min()), float(fold_means.max()) - m


def naive_ci(table: pd.DataFrame):
    x = table.to_numpy(dtype=float).ravel()
    x = x[~np.isnan(x)]
    return x.mean(), 1.99 * x.std(ddof=1) / np.sqrt(len(x))


def print_box_summary(summary: pd.DataFrame):
    """Print, per regime, dataset x ratio tables of the mean and the median of each box (pp)."""
    titles = {m: t for m, t, _ in REGIMES}
    pd.set_option("display.width", 200)
    for metric, g in summary.groupby("regime", sort=False):
        print(f"\n{titles.get(metric, metric)} ({metric}): mean paired difference to p = 1 (pp), "
              f"over all configuration x fold pairs")
        for stat in ("mean", "median"):
            t = g.pivot(index="dataset", columns="ratio", values=stat)
            t.columns = [f"p={r:g}" for r in t.columns]
            print(f"\n  {stat}\n" + t.round(2).to_string().replace("\n", "\n  ").join(["  ", ""]))


def make_box_graph(df: pd.DataFrame, out_path: str = "out/", ylims: dict | None = None, legend: str = "last",
                   show: bool = False):
    """Box-whisker version: one box per (ratio, dataset) over all (configuration, fold) paired differences."""
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    datasets = sorted(df["dataset"].unique())
    ratios = sorted(r for r in df["patch_sampling_ratio"].unique() if r != 1.0)
    styles, k = {}, 0
    for ds in datasets:
        if ds in DATASET_STYLE:
            styles[ds] = DATASET_STYLE[ds]
        else:
            styles[ds] = (FALLBACK_COLORS[k % len(FALLBACK_COLORS)], FALLBACK_MARKERS[k % len(FALLBACK_MARKERS)])
            k += 1
    n = len(datasets)
    group_width = 0.8                                  # share of the space between two ratios used by one group
    width = group_width / n * 0.6                      # width of a single box (gaps between neighbouring boxes)
    offsets = (np.arange(n) - (n - 1) / 2) * group_width / n

    ylims = ylims or {}
    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=styles[ds][0], alpha=0.35, edgecolor=styles[ds][0], label=ds) for ds in datasets]
    rows = []
    for k_reg, (metric, title, suffix) in enumerate(REGIMES):
        with_legend = show_legend(k_reg, len(REGIMES), legend)
        fig, ax = new_panel(legend_rows=1 if with_legend else 0)
        y_lo, y_hi = ylims.get(metric, (-30.0, 30.0))      # visible y-range of this panel
        for j, ds in enumerate(datasets):
            color, marker = styles[ds]
            data, pos = [], []
            for i, r in enumerate(ratios):
                x = paired_deltas(df, metric, ds, r).to_numpy(dtype=float).ravel()
                x = x[~np.isnan(x)]
                data.append(x)
                pos.append(i + offsets[j])
                q1, med, q3 = np.percentile(x, [25, 50, 75])
                rows.append(dict(regime=metric, dataset=ds, ratio=r, n=len(x), mean=x.mean(), median=med, q1=q1, q3=q3,
                                 min=x.min(), max=x.max(), n_below_ylim=int((x < y_lo).sum()),
                                 n_above_ylim=int((x > y_hi).sum())))
            bp = ax.boxplot(data, positions=pos, widths=width, patch_artist=True, manage_ticks=False,
                       boxprops=dict(facecolor=color, alpha=0.35, edgecolor=color, lw=1.0),
                       medianprops=dict(color=color, lw=1.6),
                       whiskerprops=dict(color=color, lw=1.0), capprops=dict(color=color, lw=1.0),
                       flierprops=dict(marker=marker, markersize=2.5, markerfacecolor="white",
                                       markeredgecolor=color, markeredgewidth=0.7, alpha=0.9))
            # hide fliers outside the visible range (they are counted at the edge instead)
            for fl in bp["fliers"]:
                fx, fy = fl.get_xdata(), fl.get_ydata()
                keep = (fy >= y_lo) & (fy <= y_hi)
                fl.set_data(fx[keep], fy[keep])
            # values outside the visible range: triangle at the axis edge plus their count
            for x, xpos in zip(data, pos):
                for n_out, edge, tri, va, dy in (((x < y_lo).sum(), y_lo, "v", "top", -3),
                                                 ((x > y_hi).sum(), y_hi, "^", "bottom", 3)):
                    if n_out:
                        ax.plot(xpos, edge, marker=tri, color=color, ms=3.5, clip_on=False, zorder=5)
                        ax.annotate(str(n_out), (xpos, edge), xytext=(0, dy), textcoords="offset points",
                                    ha="center", va=va, fontsize=6, color=color, annotation_clip=False)
        span = y_hi - y_lo                                  # room for the out-of-range markers and counts;
        ax.set_ylim(y_lo - 0.13 * span, y_hi + 0.09 * span)  # the count sits below the lower triangle
        ax.axhline(0, color="0.3", lw=0.8, ls="--", zorder=0)
        ax.set_xticks(range(len(ratios)))
        ax.set_xticklabels([f"{r:g}" for r in ratios])
        ax.set_xlim(-0.6, len(ratios) - 0.4)
        ax.set_xlabel("patch sampling ratio $p$")
        ax.set_ylabel("Δ AUC vs. $p$ = 1 (pp)")
        ax.grid(True, axis="y", color="0.9", lw=0.6)
        if with_legend:
            fig.legend(handles=handles, loc="lower center", ncol=len(datasets), frameon=False,
                       bbox_to_anchor=(0.5, 0.0), fontsize=6.5, handlelength=1.2, columnspacing=0.9,
                       handletextpad=0.4)
        save_panel(fig, out_dir, "delta_vs_full_sampling_box", suffix)
        if show:
            plt.show()
        plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.round(3).to_csv(out_dir / "delta_vs_full_sampling_box.csv", index=False)  # summary statistics per box
    print_box_summary(summary)


def make_graph(df: pd.DataFrame, out_path: str = "out/", bars: str = "range", legend: str = "last",
               show: bool = False):
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    datasets = sorted(df["dataset"].unique())
    ratios = sorted(r for r in df["patch_sampling_ratio"].unique() if r != 1.0)
    styles, k = {}, 0
    for ds in datasets:
        if ds in DATASET_STYLE:
            styles[ds] = DATASET_STYLE[ds]
        else:
            styles[ds] = (FALLBACK_COLORS[k % len(FALLBACK_COLORS)], FALLBACK_MARKERS[k % len(FALLBACK_MARKERS)])
            k += 1

    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, axes_list, figs = [], [], []
    for k_reg, (metric, title, suffix) in enumerate(REGIMES):
        with_legend = show_legend(k_reg, len(REGIMES), legend)
        fig, ax = new_panel(legend_rows=1 if with_legend else 0)
        for ds in datasets:
            means, lower, upper = [], [], []
            for r in ratios:
                table = paired_deltas(df, metric, ds, r)
                if bars == "range":
                    m, lo, hi = fold_range(table)
                else:
                    m, h = mixed_ci(table) if bars == "mixed" else naive_ci(table)
                    lo = hi = h
                means.append(m), lower.append(lo), upper.append(hi)
                rows.append(dict(regime=metric, dataset=ds, ratio=r, mean_delta=m, bar_low=m - lo, bar_high=m + hi))
            color, marker = styles[ds]
            ax.errorbar(ratios + [1.0], means + [0.0], yerr=[lower + [0.0], upper + [0.0]], color=color, marker=marker, ms=4,
                        mfc="white", mew=1.1, lw=1.3, capsize=2, label=ds)
        ax.axhline(0, color="0.3", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xticks(ratios + [1.0])
        ax.set_xticklabels([f"{r:g}" for r in ratios + [1.0]])
        ax.minorticks_off()
        ax.set_xlabel("patch sampling ratio $p$")
        ax.set_ylabel("Δ AUC vs. $p$ = 1 (pp)")
        ax.grid(True, axis="y", color="0.9", lw=0.6)
        if with_legend:
            h, l = ax.get_legend_handles_labels()
            fig.legend(h, l, loc="lower center", ncol=len(datasets), frameon=False, bbox_to_anchor=(0.5, 0.0),
                       fontsize=6.5, handlelength=1.6, columnspacing=0.9, handletextpad=0.4)
        axes_list.append(ax), figs.append((fig, suffix))

    # same y-range in both files (as the former shared y-axis)
    lo = min(a.get_ylim()[0] for a in axes_list)
    hi = max(a.get_ylim()[1] for a in axes_list)
    for (fig, suffix), ax in zip(figs, axes_list):
        ax.set_ylim(lo, hi)
        save_panel(fig, out_dir, "delta_vs_full_sampling", suffix)
        if show:
            plt.show()
        plt.close(fig)
    pd.DataFrame(rows).round(3).to_csv(out_dir / "delta_vs_full_sampling.csv", index=False)  # the plotted numbers


def load_result_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=False, default="../data/train_results.csv")
    ap.add_argument("--fig-save-dir", required=False, default="out/")
    ap.add_argument("--bars", choices=["range", "mixed", "naive"], default="range",
                    help="error bars: min-max of the per-fold means (default), mixed-model 95 %% CI, "
                         "or the old naive 1.99 SD/sqrt(n)")
    ap.add_argument("--style", choices=["lines", "box"], default="box",
                    help="box-whisker plots per ratio (default) or connected means with error bars")
    ap.add_argument("--ylim-train-only", type=float, nargs=2, default=[-15.0, 10.0], metavar=("LOW", "HIGH"),
                    help="box style only: visible y-range (pp) of the training-only panel; values beyond are counted at the edge")
    ap.add_argument("--ylim-train-inference", type=float, nargs=2, default=[-30.0, 10.0], metavar=("LOW", "HIGH"),
                    help="box style only: visible y-range (pp) of the training + inference panel")
    ap.add_argument("--legend", choices=["last", "all", "none"], default="last",
                    help="legend only in the training + inference file (default, bottom of the stack), "
                         "in both files, or in none")
    args = ap.parse_args()

    df = load_result_df(args.results)
    if args.style == "box":
        make_box_graph(df, out_path=args.fig_save_dir,
                       ylims={"100_test_auc_macro": tuple(args.ylim_train_only),
                              "test_auc_macro": tuple(args.ylim_train_inference)},
                       legend=args.legend)
    else:
        make_graph(df, out_path=args.fig_save_dir, bars=args.bars, legend=args.legend)


if __name__ == '__main__':
    main()
