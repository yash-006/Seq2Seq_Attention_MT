"""
dataloader.py

Creates PyTorch DataLoaders for
training, validation and testing.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from configs.config import (
    TRAIN_FILE,
    VALID_FILE,
    TEST_FILE,
    BATCH_SIZE,
    SOURCE_TOKENIZER_PREFIX,
)

from utils.dataset import TranslationDataset
from utils.vocabulary import SentencePieceTokenizer


# Load tokenizer once to obtain the correct padding token ID
_tokenizer = SentencePieceTokenizer(SOURCE_TOKENIZER_PREFIX)
_tokenizer.load()

PAD_ID = _tokenizer.pad_id


def collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]]
):
    """
    Pads variable-length sequences in a batch.
    """

    source_batch, target_batch = zip(*batch)

    source_batch = pad_sequence(
        source_batch,
        batch_first=True,
        padding_value=PAD_ID,
    )

    target_batch = pad_sequence(
        target_batch,
        batch_first=True,
        padding_value=PAD_ID,
    )

    return source_batch, target_batch


def get_dataloaders():
    """
    Create train, validation and test DataLoaders.
    """

    train_dataset = TranslationDataset(TRAIN_FILE)
    valid_dataset = TranslationDataset(VALID_FILE)
    test_dataset = TranslationDataset(TEST_FILE)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=pin_memory,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=pin_memory,
    )

    return train_loader, valid_loader, test_loader