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

def write_camelyon16_labels(
        label_directory: str
) -> None:
    """
    This function writes the labels in required format.
    Args:
        label_directory: The directory where the labels are to be written.

    Returns:
    """
    labels_df = pd.DataFrame(columns=["id", "slide_id", "project", "label", "case_id"])

    paginator = s3.get_paginator('list_objects_v2')
    df_idx = 0

    for page in paginator.paginate(Bucket=BUCKET_NAME):
        for obj in page.get('Contents', []):
            file_path = obj['Key']
            file_path = os.path.normpath(file_path)
            split_path = file_path.split("/")
            if len(split_path) == 3 and split_path[0] == "CAMELYON16" and split_path[1] == "images":
                image_name = split_path[2]
                if image_name.startswith("normal"):
                    labels_df.loc[df_idx] = [image_name, image_name, "CAMELYON16", 0, image_name]
                    df_idx += 1
                elif image_name.startswith("tumor"):
                    labels_df.loc[df_idx] = [image_name, image_name, "CAMELYON16", 1, image_name]
                    df_idx += 1

    os.makedirs(os.path.join(label_directory), exist_ok=True)
    labels_df.to_csv(os.path.join(os.path.abspath(label_directory), "training_labels.csv"), index=False)


def download_camelyon16_slides(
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

    df = pd.read_csv(os.path.join(label_directory, "training_labels.csv"))
    slides_to_download = df["slide_id"].tolist()

    slides_to_download = slides_to_download[start_idx:end_idx]

    logger.info(f"Beginning CAMELYON16 slide download from index {start_idx} to {end_idx}...")

    for slide in tqdm(slides_to_download):

        logger.info(f"Downloading {slide}...")

        s3.download_file(BUCKET_NAME,
                         f"CAMELYON16/images/{slide}",
                         os.path.join(slide_directory, slide))

    logger.info(f"Ended CAMELYON16 slide download from index {start_idx} to {end_idx}.")


def list_files() -> None:
    """
    This function lists all the files within the Camelyon17 dataset folder in the console.

    Returns:
    """

    paginator = s3.get_paginator('list_objects_v2')

    for page in paginator.paginate(Bucket=BUCKET_NAME):
        for obj in page.get('Contents', []):
            print(obj['Key'])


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
        write_camelyon16_labels(args.directory)
        download_camelyon16_slides(args.directory, args.destination_dir, args.start_index, args.end_index)

if __name__ == "__main__":
    main()