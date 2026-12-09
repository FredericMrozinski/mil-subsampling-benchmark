import os
import boto3
from botocore import UNSIGNED
from botocore.client import Config
import pandas as pd
from loguru import logger
import argparse
from typing import List
from tqdm import tqdm

BUCKET_NAME = "camelyon-dataset"

s3 = boto3.client(
    "s3",
    config=Config(signature_version=UNSIGNED)
)

def download_camelyon17_labels(
        label_directory: str
) -> None:
    """
    Downloads the labels from the Camelyon17 dataset through the AWS repository.

    Args:
        label_directory: The directory where the labels will be downloaded.

    Returns:
    """

    os.makedirs(label_directory, exist_ok=True)

    labels_remote_file = "CAMELYON17/stages.csv"
    labels_local_file = os.path.join(label_directory, "stages.csv")

    logger.info(f"Downloading {labels_remote_file}...")

    s3.download_file(BUCKET_NAME, labels_remote_file, labels_local_file)

    logger.info(f"Downloaded {labels_remote_file} to {labels_local_file}")


def format_camelyon17_labels(
        label_directory: str
) -> None:
    """
    Converts the labels (stages.csv) as provided by the Camelyon17 dataset into
    the format of training_labels.csv as required by the trainer. If stages.csv
    is not present, it will be downloaded.

    Args:
        label_directory: The directory where the labels are downloaded.

    Returns:
    """

    # Check if stages.csv is downloaded and if not, download.
    if not os.path.exists(os.path.join(label_directory, "stages.csv")):
        download_camelyon17_labels(label_directory)

    # Read stages.csv into dataframe
    labels_df = pd.read_csv(os.path.join(label_directory, "stages.csv"))

    # The labels consist of patient level labels (pN stage) and node level labels
    # (negative, ITC, micro, macro). We aim at classifying node level labels
    # instead of patient level labels and therefore filter out patient level labels.
    labels_df = labels_df[~labels_df['patient'].str.endswith('.zip')]

    # Now, we change the dataframe to have the required format by the trainer
    labels_df.rename(columns={'patient': 'id'}, inplace=True)
    labels_df["id"] = labels_df["id"].str[:-4] # we need to remove the .tif extension
    labels_df["slide_id"] = labels_df["id"]
    labels_df["project"] = "CAMELYON17"
    labels_df.rename(columns={'stage': 'label'}, inplace=True)
    labels_df["case_id"] = labels_df["id"].str[:len("patient_000")]
    labels_df = labels_df.drop('center', axis=1)
    column_order = ["id", "slide_id", "project", "label", "case_id"]
    labels_df = labels_df[column_order]

    # We turn the labels into numbers as that's required for the training loop
    labels_df.loc[labels_df['label'] == 'negative', 'label'] = '0'
    labels_df.loc[labels_df['label'] == 'itc', 'label'] = '1'
    labels_df.loc[labels_df['label'] == 'micro', 'label'] = '2'
    labels_df.loc[labels_df['label'] == 'macro', 'label'] = '3'

    # Write data to disk
    labels_df.to_csv(os.path.join(label_directory, "training_labels.csv"), index=False)

def get_camelyon17_slide_names_with_labels(
        label_directory: str
) -> List[str]:
    """
    Returns the list of labelled slide-filenames in the CAMELYON17 dataset.

    Args:
        label_directory: The directory where the labels are downloaded.

    Returns: The list of slide-filenames from CAMELYON17 with labels.
    """

    # Check if stages.csv is downloaded and if not, download.
    if not os.path.exists(os.path.join(label_directory, "stages.csv")):
        download_camelyon17_labels(label_directory)

    # Read stages.csv into dataframe
    labels_df = pd.read_csv(os.path.join(label_directory, "stages.csv"))

    # The labels consist of patient level labels (pN stage) and node level labels
    # (negative, ITC, micro, macro). We aim at classifying node level labels
    # instead of patient level labels and therefore filter out patient level labels.
    labels_df = labels_df[~labels_df['patient'].str.endswith('.zip')]

    return labels_df["patient"].tolist()


def download_camelyon17_slides(
        label_directory: str,
        slide_directory: str,
        start_idx: int,
        end_idx: int,
) -> None:
    """
    Downloads selected slides from the CAMELYON17 dataset.

    Args:
        label_directory: The directory where the labels are downloaded.
        slide_directory: The directory where the slides will be downloaded.
        start_idx: The start index of the slides to download.
        end_idx: The inclusive end index of the slides to download. -1 for all.

    Returns:
    """
    os.makedirs(slide_directory, exist_ok=True)

    # turn inclusive to exclusive end index
    if end_idx >= 0:
        end_idx += 1

    slides_to_download = get_camelyon17_slide_names_with_labels(label_directory)
    slides_to_download = slides_to_download[start_idx:end_idx]

    logger.info(f"Beginning CAMELYON17 slide download from index {start_idx} to {end_idx}...")

    for slide in tqdm(slides_to_download):

        logger.info(f"Downloading {slide}...")

        if os.path.exists(os.path.join(slide_directory, slide)):
            logger.info(f"Skipping {slide}, already exists.")
            continue

        s3.download_file(BUCKET_NAME,
                         f"CAMELYON17/images/{slide}",
                         os.path.join(slide_directory, slide))

    logger.info(f"Ended CAMELYON17 slide download from index {start_idx} to {end_idx}.")


def list_files() -> None:
    """
    This function lists all the files within the Camelyon17 dataset folder in the console.

    Returns:
    """

    paginator = s3.get_paginator('list_objects_v2')

    for page in paginator.paginate(Bucket=BUCKET_NAME):
        for obj in page.get('Contents', []):
            print(obj['Key'])


def generate_tumor_size_split_labels(
        unsplit_label_directory: str,
        split_label_directory: str,
        equalize_split_sizes: bool = True,
        random_seed: int = 42,
):
    df = pd.read_csv(os.path.join(unsplit_label_directory, "training_labels.csv"))
    print(df.head())
    # First, we reduce to only the tumors of interest
    micro_tumors = df[df["label"].isin([1, 2])]
    macro_tumors = df[df["label"] == 3]

    if equalize_split_sizes:
        num_tumors_to_keep = min(len(micro_tumors), len(macro_tumors))
        micro_tumors = micro_tumors.sample(num_tumors_to_keep, random_state=random_seed)
        macro_tumors = macro_tumors.sample(num_tumors_to_keep, random_state=random_seed)
        logger.warning("Creating equalized datasets for micro- and macro-tumors. This may lead to discarding "
                       "certain positive cases and is random! Likely that's what you want though...But just saying! "
                       "Be warned fellow stranger!")

    # Now we turn the whole problem into a binary classification task
    micro_tumors["label"] = 1
    macro_tumors["label"] = 1

    # Now we add the negative-class cases
    micro_tumors = pd.concat([micro_tumors, df[df["label"] == 0]])
    macro_tumors = pd.concat([macro_tumors, df[df["label"] == 0]])

    os.makedirs(split_label_directory, exist_ok=True)
    micro_tumors.to_csv(os.path.join(split_label_directory, "micro_tumors.csv"))
    macro_tumors.to_csv(os.path.join(split_label_directory, "macro_tumors.csv"))


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Download labels from the Camelyon17 dataset through the AWS repository."
    )
    parser.add_argument(
        "-d",
        "--directory",
        type=str,
        help="Path to the desired directory in which to download the slide labels.",
    )
    parser.add_argument(
        "-s",
        "--start_index",
        type=int,
        default=0,
        help="Index of the first TIFF file to download.",
    )
    parser.add_argument(
        "-e",
        "--end_index",
        type=int,
        default=-1,
        help="Index of the last TIFF file to download.",
    )
    parser.add_argument(
        "-D",
        "--destination_dir",
        type=str,
        help="Directory where successfully downloaded .TIFF files will be stored.",
    )
    parser.add_argument(
        "-ls",
        "--list_files",
        action="store_true",
        help="Lists all available files in the CAMELYON-AWS bucket.",
    )

    args = parser.parse_args()
    return args

def main():
    args = parse_arguments()

    if args.list_files:
        list_files()
    else:
        download_camelyon17_labels(args.directory)
        format_camelyon17_labels(args.directory)
        generate_tumor_size_split_labels(args.directory, args.directory)
        download_camelyon17_slides(args.directory, args.destination_dir, args.start_index, args.end_index)

if __name__ == "__main__":
    main()