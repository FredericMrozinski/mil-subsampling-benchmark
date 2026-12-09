"""Bar plot of the mean training time per patch sampling ratio.

One bar per ratio p: the mean of --column over all runs with that ratio, i.e. over every dataset, encoder,
aggregator and fold in the CSV. The value is written on top of each bar, together with the speed-up relative
to full sampling (p = 1). The plotted numbers are also printed and saved as CSV.

Input: the combined runtime CSV (all *-details_runtime.csv files of extract_details_runtime.py concatenated).
Columns that can be plotted:
  train_s      (default) time until the last training epoch finished, incl. per-epoch validation
  duration_s   whole run incl. test evaluation and model upload
  s_per_epoch  mean time per epoch (independent of how many epochs early stopping allowed)

Outputs in --fig-save-dir: runtime_per_ratio_{column}.{pdf,png,csv}

    python make_runtime_graph.py --results runtime/combined_runtimes.csv --fig-save-dir out/ [--column train_s]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

LABELS = {
    "train_s": "mean training time",
    "duration_s": "mean run time",
    "s_per_epoch": "mean time per epoch",
}


def make_graph(df: pd.DataFrame, column: str = "train_s", out_path: str = "out/", show: bool = False):
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    d = df.dropna(subset=[column])
    g = d.groupby("patch_sampling_ratio")[column]
    summary = pd.DataFrame({"mean_s": g.mean(), "n_runs": g.count()}).sort_index()

    # seconds for short times, minutes for longer ones
    use_min = summary["mean_s"].max() >= 300
    unit, factor = ("min", 60.0) if use_min else ("s", 1.0)
    summary[f"mean_{unit}"] = summary["mean_s"] / factor
    full = summary["mean_s"].get(1.0)
    summary["speedup_vs_p1"] = full / summary["mean_s"] if full else float("nan")

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = range(len(summary))
    values = summary[f"mean_{unit}"].to_numpy()
    ax.bar(x, values, width=0.6, color="#0072B2", alpha=0.8, edgecolor="#0072B2", lw=0.8)
    for xi, (r, row) in zip(x, summary.iterrows()):
        label = f"{row[f'mean_{unit}']:.1f}"
        if full and r != 1.0:
            label += f"\n({row['speedup_vs_p1']:.1f}×)"
        ax.annotate(label, (xi, row[f"mean_{unit}"]), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{r:g}" for r in summary.index])
    ax.set_xlabel("patch sampling ratio $p$")
    ax.set_ylabel(f"{LABELS.get(column, column)} ({unit})")
    ax.set_ylim(0, values.max() * 1.25)                     # room for the labels
    ax.grid(True, axis="y", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()

    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"runtime_per_ratio_{column}"
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    summary.round(3).to_csv(out.with_suffix(".csv"))
    if show:
        plt.show()
    plt.close(fig)

    print(f"\n{LABELS.get(column, column)} per patch sampling ratio "
          f"(mean over all datasets, encoders, aggregators and folds):")
    print(summary[[f"mean_{unit}", "speedup_vs_p1", "n_runs"]].round(2).to_string())
    if summary["n_runs"].nunique() > 1:
        print("warning: the ratios have different numbers of runs; their means average over different settings")


def load_result_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=False, default="runtime/combined_runtimes.csv")
    ap.add_argument("--fig-save-dir", required=False, default="out/")
    ap.add_argument("--column", choices=list(LABELS), default="train_s",
                    help="which time to plot (default: train_s)")
    args = ap.parse_args()

    df = load_result_df(args.results)
    make_graph(df, column=args.column, out_path=args.fig_save_dir)


if __name__ == '__main__':
    main()
