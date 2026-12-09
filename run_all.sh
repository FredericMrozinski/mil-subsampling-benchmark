#!/bin/bash

# Check if Comet key is set
if [[ -z "${COMET_API_KEY}" ]]; then
    echo "COMET_API_KEY is not set. Please create a Comet-ML account and run this script by 'COMET_API_KEY=<my key> source run_all.sh'"
    return 1 2>/dev/null || exit 1
else
  export COMET_API_KEY="${COMET_API_KEY}"
fi

# Download data
source runscripts/download_data/download_CAMELYON16_slides.sh
source runscripts/download_data/download_CAMELYON17_slides.sh
source runscripts/download_data/download_TCGA_NSCLC_slides.sh
source runscripts/download_data/download_TCGA_RCC_slides.sh

# Prepare data
source runscripts/prepare_data/create_patches.sh
source runscripts/prepare_data/extract_features.sh

# train
source runscripts/train/CAMELYON16_CONCH.sh
source runscripts/train/CAMELYON16_PLIP.sh
source runscripts/train/CAMELYON16_ResNet50.sh
source runscripts/train/CAMELYON16_UNI.sh

source runscripts/train/CAMELYON17_CONCH.sh
source runscripts/train/CAMELYON17_PLIP.sh
source runscripts/train/CAMELYON17_ResNet50.sh
source runscripts/train/CAMELYON17_UNI.sh

source runscripts/train/NSCLC_CONCH.sh
source runscripts/train/NSCLC_PLIP.sh
source runscripts/train/NSCLC_ResNet50.sh
source runscripts/train/NSCLC_UNI.sh

source runscripts/train/RCC_CONCH.sh
source runscripts/train/RCC_PLIP.sh
source runscripts/train/RCC_ResNet50.sh
source runscripts/train/RCC_UNI.sh

source runscripts/train/CAMELYON17_MACRO_CONCH.sh
source runscripts/train/CAMELYON17_MACRO_PLIP.sh
source runscripts/train/CAMELYON17_MACRO_ResNet50.sh
source runscripts/train/CAMELYON17_MACRO_UNI.sh

source runscripts/train/CAMELYON17_MICRO_CONCH.sh
source runscripts/train/CAMELYON17_MICRO_PLIP.sh
source runscripts/train/CAMELYON17_MICRO_ResNet50.sh
source runscripts/train/CAMELYON17_MICRO_UNI.sh