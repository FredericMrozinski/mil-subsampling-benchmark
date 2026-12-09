#!/bin/bash


# Downloading
MANIFEST_FILE="experiments/TCGA-RCC/manifest_KICH_KIRC_KIRP.txt"
START_INDEX=0
END_INDEX=-1
DATA_DIR="data/TCGA-RCC"

# 1. Download slides for this batch
echo "[MAIN] DOWNLOADING SLIDES $start_idx-$end_idx..."
python src/dataset_preparation/download_tcga_from_manifest.py \
    -m "$MANIFEST_FILE" \
    -s "$START_INDEX" \
    -e "$END_INDEX" \
    -D "$DATA_DIR/slides"
echo "[MAIN] Download completed."