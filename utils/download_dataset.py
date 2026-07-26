"""
download_dataset.py

Download, clean, split and save the Tatoeba
English-French dataset.
"""

from __future__ import annotations

import logging

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from configs.config import (
    DATASET_NAME,
    DATASET_CONFIG,
    TRAIN_SPLIT,
    VALID_SPLIT,
    TEST_SPLIT,
    TRAIN_FILE,
    VALID_FILE,
    TEST_FILE,
    PROCESSED_DATA_DIR,
    SEED,
    MAX_LENGTH,
)

from utils.preprocessing import (
    normalize_text,
    is_valid_pair,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def load_parallel_dataset() -> pd.DataFrame:
    """
    Download and clean the parallel dataset.
    """

    logger.info("Downloading dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        lang1="en",
        lang2="fr",
        trust_remote_code=True,
    )

    records = []

    for sample in dataset["train"]:

        source = normalize_text(
            sample["translation"]["en"]
        )

        target = normalize_text(
            sample["translation"]["fr"]
        )

        if is_valid_pair(
            source,
            target,
            MAX_LENGTH,
        ):
            records.append(
                {
                    "source": source,
                    "target": target,
                }
            )

    if len(records) == 0:
        raise RuntimeError(
            "No valid sentence pairs were found."
        )

    df = pd.DataFrame(records)

    df.dropna(inplace=True)

    df.drop_duplicates(inplace=True)

    df.reset_index(drop=True, inplace=True)

    logger.info(
        "Valid sentence pairs: %d",
        len(df),
    )

    return df


def split_dataset(
    df: pd.DataFrame,
):
    """
    Split into train, validation and test sets.
    """

    train_df, temp_df = train_test_split(
        df,
        test_size=(1 - TRAIN_SPLIT),
        shuffle=True,
        random_state=SEED,
    )

    valid_ratio = VALID_SPLIT / (
        VALID_SPLIT + TEST_SPLIT
    )

    valid_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - valid_ratio),
        shuffle=True,
        random_state=SEED,
    )

    return train_df, valid_df, test_df


def save_dataset(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    """
    Save processed datasets.
    """

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_df.to_csv(
        TRAIN_FILE,
        index=False,
    )

    valid_df.to_csv(
        VALID_FILE,
        index=False,
    )

    test_df.to_csv(
        TEST_FILE,
        index=False,
    )

    logger.info("Datasets saved successfully.")

    logger.info(
        "Train Samples      : %d",
        len(train_df),
    )

    logger.info(
        "Validation Samples : %d",
        len(valid_df),
    )

    logger.info(
        "Test Samples       : %d",
        len(test_df),
    )

    logger.info(
        "Total Samples      : %d",
        len(train_df) + len(valid_df) + len(test_df),
    )


def main():

    logger.info("=" * 60)

    df = load_parallel_dataset()

    train_df, valid_df, test_df = split_dataset(df)

    save_dataset(
        train_df,
        valid_df,
        test_df,
    )

    logger.info("Dataset preparation completed.")

    logger.info("=" * 60)


if __name__ == "__main__":
    main()