"""MACRO vs. MICRO comparison on CAMELYON17.

Grid: rows = encoders, columns = aggregators. In every panel, macro-AUC (or accuracy) vs. patch sampling ratio
for the MACRO task (normal vs. macrometastasis) and the MICRO task (normal vs. micrometastasis/ITC),
in both regimes: solid = subsampling at training only (test on all patches),
dashed = subsampling at training and inference.
Points are means over folds, shaded bands +- 1 SD over folds (training-only regime only, to keep panels readable).
Missing runs are simply skipped; points with fewer than five folds are labelled with their number of folds.

Outputs in --fig-save-dir: macro_micro.{pdf,png} and macro_micro.csv (the plotted means and SDs).
A short numeric overview and a list of incomplete cells are printed to the console.

    python make_macro_micro_graph.py --results macro_micro_cam17.csv --fig-save-dir out/ [--metric auc|accuracy]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

TASK_COLOR = {"MACRO": "#0072B2", "MICRO": "#D55E00"}
REGIMES = [  # column name pattern, label, line style, marker
    ("100_test_{m}", "Subsampling at training only", "-", "o"),
    ("test_{m}", "Subsampling at training and inference", "--", "s"),
]
N_FOLDS = 5


def task_of(name: str) -> str:
    """'MACRO-CAMELYON17' / 'CAMELYON17-MICRO' -> 'MACRO' / 'MICRO'."""
    if "MACRO" in name.upper():
        return "MACRO"
    if "MICRO" in name.upper():
        return "MICRO"
    raise ValueError(f"cannot tell MACRO/MICRO from dataset name {name!r}")


def make_graph(df: pd.DataFrame, out_path: str = "out/", metric: str = "auc", show: bool = False):
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    col_metric = "auc_macro" if metric == "auc" else "accuracy"
    y_name = "AUC" if metric == "auc" else "accuracy"

    encoders = sorted(df["encoder"].unique())
    aggregators = sorted(df["model_name"].unique())
    ratios = sorted(df["patch_sampling_ratio"].unique())

    fig, axes = plt.subplots(len(encoders), len(aggregators), figsize=(1.8 * len(aggregators), 1.6 * len(encoders)),
                             sharex=True, sharey=True, squeeze=False)
    rows = []
    for i, enc in enumerate(encoders):
        for j, agg in enumerate(aggregators):
            ax = axes[i, j]
            cell = df[(df["encoder"] == enc) & (df["model_name"] == agg)]
            for task, color in TASK_COLOR.items():
                sub = cell[cell["task"] == task]
                if sub.empty:
                    ax.text(0.03, 0.04 if task == "MICRO" else 0.12, f"{task}: no runs yet",
                            transform=ax.transAxes, color=color, fontsize=6, style="italic")
                    continue
                for pattern, _, ls, marker in REGIMES:
                    col = pattern.format(m=col_metric)
                    g = sub.groupby("patch_sampling_ratio")[col]
                    m, s, n = g.mean(), g.std().fillna(0.0), g.count()
                    rows += [dict(task=task, encoder=enc, aggregator=agg, regime=col, ratio=r, mean=m[r], sd=s[r],
                                  n_folds=n[r]) for r in m.index]
                    ax.plot(m.index, m.values, ls, color=color, marker=marker, ms=3.5, lw=1.3, mfc="white", mew=1.1)
                    if ls == "-":
                        ax.fill_between(m.index, m - s, m + s, color=color, alpha=0.12, lw=0)
                        for r, k in n.items():  # flag points with fewer than five folds
                            if k < N_FOLDS:
                                ax.annotate(f"n={k}", (r, m[r]), textcoords="offset points", xytext=(0, 6),
                                            ha="center", fontsize=6, color=color)
            if metric == "auc":
                ax.axhline(50, color="0.6", lw=0.7, ls=":", zorder=0)
            ax.set_xscale("log")
            ax.set_xticks(ratios)
            ax.set_xticklabels([f"{r:g}" for r in ratios])
            ax.minorticks_off()
            ax.grid(True, axis="y", color="0.9", lw=0.6)
            if i == 0:
                ax.set_title(agg)
            if j == 0:
                ax.set_ylabel(f"{enc}\n{y_name} (%)")
            if i == len(encoders) - 1:
                ax.set_xlabel("patch sampling ratio $p$")

    handles = [Line2D([], [], color=c, lw=1.3, label=t) for t, c in TASK_COLOR.items()]
    handles += [Line2D([], [], color="0.3", ls=ls, marker=mk, mfc="white", mew=1.1, ms=4, lw=1.3, label=lab)
                for _, lab, ls, mk in REGIMES]
    if metric == "auc":
        handles.append(Line2D([], [], color="0.6", ls=":", lw=0.7, label="chance (AUC 50 %)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "macro_micro"
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    pd.DataFrame(rows).round(3).to_csv(out.with_suffix(".csv"), index=False)  # the plotted numbers
    if show:
        plt.show()
    plt.close(fig)


def print_overview(df: pd.DataFrame, metric: str = "auc"):
    """Mean over configurations and folds per task, regime and ratio, and the cells with missing folds."""
    col_metric = "auc_macro" if metric == "auc" else "accuracy"
    print("\nmean over configurations and folds (only configurations present for the task):")
    for pattern, label, _, _ in REGIMES:
        col = pattern.format(m=col_metric)
        t = df.groupby(["task", "patch_sampling_ratio"])[col].mean().unstack().round(1)
        print(f"\n{label}\n{t.to_string()}")

    encoders = sorted(df["encoder"].unique())
    aggregators = sorted(df["model_name"].unique())
    ratios = sorted(df["patch_sampling_ratio"].unique())
    counts = (df.groupby(["task", "encoder", "model_name", "patch_sampling_ratio"]).size()
              .reindex(pd.MultiIndex.from_product([list(TASK_COLOR), encoders, aggregators, ratios]), fill_value=0))
    missing = counts[counts < N_FOLDS]
    print(f"\ncells (task, encoder, aggregator, ratio) with fewer than {N_FOLDS} folds: {len(missing)}")
    for (task, enc), g in missing.groupby(level=[0, 1]):
        if (g == 0).all() and len(g) == len(aggregators) * len(ratios):
            print(f"  {task} / {enc}: no runs at all")
        else:
            for (_, _, agg, r), k in g.items():
                print(f"  {task} / {enc} / {agg} / p={r:g}: {k} of {N_FOLDS} folds")


def load_result_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["task"] = df["dataset"].map(task_of)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=False, default="macro_micro_cam17.csv")
    ap.add_argument("--fig-save-dir", required=False, default="out/")
    ap.add_argument("--metric", choices=["auc", "accuracy"], default="auc",
                    help="macro-AUC (default) or accuracy")
    args = ap.parse_args()

    df = load_result_df(args.results)
    make_graph(df, out_path=args.fig_save_dir, metric=args.metric)
    print_overview(df, metric=args.metric)


if __name__ == '__main__':
    main()
