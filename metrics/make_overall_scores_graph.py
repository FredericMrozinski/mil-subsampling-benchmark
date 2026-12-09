import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

METRIC = "100_test_auc_macro"

# (dataset name prefix) -> (lower y-limit, tick/grid step)
Y_SETTINGS = {
    "CAMELYON": (56, 10),
    "TCGA": (83, 5),
}


def compute_mean_and_std(df: pd.DataFrame):
    grouped = df.groupby(["encoder", "model_name", "patch_sampling_ratio", "dataset"])
    grouped_mean = grouped.mean()
    grouped_std = grouped.std()
    return grouped_mean, grouped_std


def y_settings_for(dataset: str):
    for prefix, settings in Y_SETTINGS.items():
        if dataset.startswith(prefix):
            return settings
    return None


def make_graph(df: pd.DataFrame, out_path: str = "auc_grid", show: bool = False):
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    mean_df, std_df = compute_mean_and_std(df)
    mean_s = mean_df[METRIC]
    std_s = std_df[METRIC].fillna(0.0)

    encoders = sorted(df["encoder"].unique())
    model_names = sorted(df["model_name"].unique())
    datasets = sorted(df["dataset"].unique())
    ratios = sorted(df["patch_sampling_ratio"].unique())

    palette = ["#0072B2", "#D55E00", "#999999", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#999999"]
    markers = ["o", "^", "D", "s", "v", "P", "X"]
    COL = {m: ("#999999" if m == "MeanPool" else palette[i % len(palette)])
           for i, m in enumerate(model_names)}
    MRK = {m: markers[i % len(markers)] for i, m in enumerate(model_names)}

    fig, axes = plt.subplots(
        len(datasets), len(encoders),
        figsize=(1.8 * len(encoders), 1.85 * 0.75 * len(datasets)),  # 75 % of the original row height
        sharex=True, squeeze=False,
    )

    for i, dataset in enumerate(datasets):
        settings = y_settings_for(dataset)
        for j, encoder in enumerate(encoders):
            ax = axes[i, j]
            for model_name in model_names:
                key = (encoder, model_name)
                try:
                    m = mean_s.xs(key, level=("encoder", "model_name")).xs(dataset, level="dataset").sort_index()
                    s = std_s.xs(key, level=("encoder", "model_name")).xs(dataset, level="dataset").reindex(m.index).fillna(0.0)
                except KeyError:
                    continue  # combination not present in the data

                ax.fill_between(m.index, m - s, m + s, color=COL[model_name], alpha=0.12, lw=0)
                ax.plot(m.index, m.values, "-", color=COL[model_name], marker=MRK[model_name],
                        ms=3.5, lw=1.3, mfc="white", mew=1.1)

            ax.set_xscale("log")
            ax.set_xticks(ratios)
            ax.set_xticklabels([f"{r:g}" for r in ratios])
            ax.minorticks_off()

            # Fixed lower limit and tick/grid step per dataset family
            if settings is not None:
                bottom, step = settings
                ax.set_ylim(bottom=bottom)
                ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.grid(True, axis="y", color="0.9", lw=0.6)

            if i == 0:
                ax.set_title(encoder)
            if j == 0:
                ax.set_ylabel(f"{dataset}\nAUC (%)")
            if i == len(datasets) - 1:
                ax.set_xlabel("patch sampling ratio $p$")

    handles = [Line2D([], [], color=COL[m], marker=MRK[m], mfc="white", mew=1.1, ms=4, lw=1.3, label=m)
               for m in model_names]
    fig.legend(handles=handles, loc="lower center", ncol=len(model_names),
               frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.04, 1, 1))  # slightly more room for the legend in the shorter figure

    out = Path(out_path) / Path("overall_scores")
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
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