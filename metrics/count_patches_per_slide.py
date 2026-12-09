"""Number of (non-background) patches per slide for every dataset, read from the patch embeddings.

CLAM's create_patches_fp.py already removes background, so every row in a feature file
data/<dataset>/features/<encoder>/<slide_id>.h5 is one tissue patch (512 x 512 px at level 0). Only the shape of
the 'features' array is read, not the data itself, so this is fast even for large datasets.

As in training (filter_data in src/models/MIL/mil_dataset.py), only slides listed in the label CSV of the run
script AND having a feature file are counted. The patch count does not depend on the encoder; the first encoder
in ENCODERS that has a feature directory is used.

Besides mean / median / min / max patches per slide, the script reports the mean number of patches the model
actually sees per slide at every sampling ratio, n = max(10, floor(p * N)) as in MILDataset.

Outputs (in OUT_DIR): patch_counts_per_slide.csv (one row per slide) and patch_counts_summary.csv.
Paths are relative to the repository root, so the script can be run from anywhere:
    python metrics/count_patches_per_slide.py
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# ---- configuration (taken from runscripts/train/*.sh) --------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = {  # name -> (feature root, label CSV)
    "CAMELYON16": ("data/CAMELYON16/features", "data/labels/CAMELYON16/training_labels.csv"),
    "CAMELYON17": ("data/CAMELYON17/features", "data/labels/CAMELYON17/training_labels.csv"),
    "CAMELYON17-MACRO": ("data/CAMELYON17/features", "data/labels/CAMELYON17/macro_tumors.csv"),
    "CAMELYON17-MICRO": ("data/CAMELYON17/features", "data/labels/CAMELYON17/micro_tumors.csv"),
    "TCGA-NSCLC": ("data/TCGA-NSCLC/features", "data/labels/TCGA-NSCLC/training_labels.csv"),
    "TCGA-RCC": ("data/TCGA-RCC/features", "data/labels/TCGA-RCC/training_labels.csv"),
}
ENCODERS = ["UNI", "CONCH", "PLIP", "ResNet50"]   # any one is enough, the patch count is the same
RATIOS = [0.01, 0.03, 0.1, 0.3, 1.0]
MIN_PATCHES = 10                                   # floor used by MILDataset when subsampling
OUT_DIR = REPO_ROOT / "metrics"
# ---------------------------------------------------------------------------------------------------------------


def n_patches(h5_path: Path) -> int:
    """Number of patches in a feature file; handles (N, d), (1, N, d) and (d,) as MILDataset does."""
    with h5py.File(h5_path, "r") as f:
        shape = f["features"].shape
    if len(shape) == 3 and shape[0] == 1:
        return int(shape[1])
    if len(shape) == 1:
        return 1
    return int(shape[0])


def find_feature_dir(feature_root: Path):
    for enc in ENCODERS:
        d = feature_root / enc
        if d.is_dir():
            return enc, d
    return None, None


def main():
    per_slide, summary = [], []
    for name, (feature_root, label_csv) in DATASETS.items():
        label_path = REPO_ROOT / label_csv
        encoder, feature_dir = find_feature_dir(REPO_ROOT / feature_root)
        if not label_path.exists() or feature_dir is None:
            print(f"{name}: skipped (label CSV or feature directory not found)")
            continue

        labels = pd.read_csv(label_path)
        counts, missing = [], 0
        for _, row in labels.iterrows():
            h5 = feature_dir / f"{row['slide_id']}.h5"
            if not h5.exists():
                missing += 1
                continue
            n = n_patches(h5)
            counts.append(n)
            per_slide.append(dict(dataset=name, encoder=encoder, slide_id=row["slide_id"], label=row["label"],
                                  n_patches=n))
        if not counts:
            print(f"{name}: no feature files found in {feature_dir}")
            continue

        c = np.array(counts)
        s = dict(dataset=name, encoder=encoder, n_slides=len(c), n_missing=missing,
                 mean=c.mean(), median=np.median(c), q1=np.percentile(c, 25), q3=np.percentile(c, 75),
                 min=c.min(), max=c.max())
        for p in RATIOS:  # patches per slide seen by the model at ratio p
            seen = c if p >= 1.0 else np.minimum(c, np.maximum(MIN_PATCHES, np.floor(c * p)))
            s[f"mean_seen_p{p:g}"] = seen.mean()
        summary.append(s)

        print(f"\n{name} ({encoder} features, {len(c)} slides"
              + (f", {missing} listed slides without feature file" if missing else "") + ")")
        print(f"  patches per slide: mean {c.mean():.0f}, median {np.median(c):.0f}, "
              f"IQR {np.percentile(c, 25):.0f}-{np.percentile(c, 75):.0f}, min {c.min()}, max {c.max()}")
        print("  mean patches seen per slide: "
              + ", ".join(f"p={p:g}: {s[f'mean_seen_p{p:g}']:.0f}" for p in RATIOS))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_slide).to_csv(OUT_DIR / "patch_counts_per_slide.csv", index=False)
    pd.DataFrame(summary).round(1).to_csv(OUT_DIR / "patch_counts_summary.csv", index=False)
    print(f"\nsaved {OUT_DIR / 'patch_counts_per_slide.csv'} and {OUT_DIR / 'patch_counts_summary.csv'}")


if __name__ == "__main__":
    main()
