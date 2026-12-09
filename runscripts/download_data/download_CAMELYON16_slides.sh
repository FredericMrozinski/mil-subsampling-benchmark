#!/bin/bash

# Downloading
LABELS_DIR="data/labels/CAMELYON16"
START_INDEX=0
END_INDEX=-1
DATA_DIR="data/slides/CAMELYON16"

# 1. Download slides for this batch
echo "[MAIN] DOWNLOADING CAMELYON16 SLIDES $start_idx-$end_idx..."
python src/dataset_preparation/download_camelyon16.py \
    -d "$LABELS_DIR" \
    -s "$START_INDEX" \
    -e "$END_INDEX" \
    -D "$DATA_DIR/slides"
echo "[MAIN] Download completed."