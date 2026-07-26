"""
dataset.py

PyTorch Dataset for Seq2Seq Machine Translation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from configs.config import (
    MAX_LENGTH,
    SOURCE_TOKENIZER_PREFIX,
    TARGET_TOKENIZER_PREFIX,
)

from utils.vocabulary import SentencePieceTokenizer


class TranslationDataset(Dataset):
    """
    PyTorch Dataset for English-French machine translation.
    """

    def __init__(self, csv_file: Path):

        self.data = pd.read_csv(csv_file)

        required_columns = {"source", "target"}

        if not required_columns.issubset(self.data.columns):
            raise ValueError(
                f"Dataset must contain columns: {required_columns}"
            )

        self.source_tokenizer = SentencePieceTokenizer(
            SOURCE_TOKENIZER_PREFIX
        )

        self.target_tokenizer = SentencePieceTokenizer(
            TARGET_TOKENIZER_PREFIX
        )

        self.source_tokenizer.load()
        self.target_tokenizer.load()

    def __len__(self) -> int:

        return len(self.data)

    def __getitem__(
        self,
        idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        row = self.data.loc[idx]

        source = str(row["source"])
        target = str(row["target"])

        source_tokens = self.source_tokenizer.encode(source)
        target_tokens = self.target_tokenizer.encode(target)

        # Reserve space for BOS and EOS
        source_tokens = source_tokens[: MAX_LENGTH - 2]
        target_tokens = target_tokens[: MAX_LENGTH - 2]

        source_ids = (
            [self.source_tokenizer.bos_id]
            + source_tokens
            + [self.source_tokenizer.eos_id]
        )

        target_ids = (
            [self.target_tokenizer.bos_id]
            + target_tokens
            + [self.target_tokenizer.eos_id]
        )

        source_tensor = torch.tensor(
            source_ids,
            dtype=torch.long,
        )

        target_tensor = torch.tensor(
            target_ids,
            dtype=torch.long,
        )

        return source_tensor, target_tensor