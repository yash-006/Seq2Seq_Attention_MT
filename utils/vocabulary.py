"""
vocabulary.py

SentencePiece tokenizer manager for Seq2Seq Machine Translation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import pandas as pd
import sentencepiece as spm

from configs.config import (
    TRAIN_FILE,
    TOKENIZER_DIR,
    SOURCE_TOKENIZER_PREFIX,
    TARGET_TOKENIZER_PREFIX,
    VOCAB_SIZE,
    CHARACTER_COVERAGE,
    MODEL_TYPE,
)

logger = logging.getLogger(__name__)


class SentencePieceTokenizer:
    """
    Wrapper around SentencePiece tokenizer.
    """

    def __init__(self, model_prefix: Path):

        self.model_prefix = str(model_prefix)

        self.model_file = f"{self.model_prefix}.model"

        self.vocab_file = f"{self.model_prefix}.vocab"

        self.processor = spm.SentencePieceProcessor()

    # ============================================================
    # Training
    # ============================================================

    def train(self, input_file: str) -> None:
        """
        Train SentencePiece tokenizer.
        """

        spm.SentencePieceTrainer.train(
            input=input_file,
            model_prefix=self.model_prefix,
            vocab_size=VOCAB_SIZE,
            character_coverage=CHARACTER_COVERAGE,
            model_type=MODEL_TYPE,
            shuffle_input_sentence=True,
            max_sentence_length=2048,
            train_extremely_large_corpus=False,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="<pad>",
            unk_piece="<unk>",
            bos_piece="<s>",
            eos_piece="</s>",
        )

    # ============================================================
    # Loading
    # ============================================================

    def load(self) -> None:
        """
        Load trained tokenizer.
        """

        if not Path(self.model_file).exists():
            raise FileNotFoundError(
                f"Tokenizer model not found: {self.model_file}"
            )

        success = self.processor.load(
            self.model_file
        )

        if not success:
            raise RuntimeError(
                f"Failed to load tokenizer: {self.model_file}"
            )

    # ============================================================
    # Encoding / Decoding
    # ============================================================

    def encode(
        self,
        sentence: str,
    ) -> List[int]:
        """
        Convert text into token ids.
        """

        return self.processor.encode(
            sentence,
            out_type=int,
        )

    def decode(
        self,
        token_ids: List[int],
    ) -> str:
        """
        Convert token ids into text.
        """

        return self.processor.decode(
            token_ids
        )

    # ============================================================
    # Tokenizer Properties
    # ============================================================

    @property
    def vocab_size(self) -> int:
        return self.processor.get_piece_size()

    @property
    def pad_id(self) -> int:
        return self.processor.pad_id()

    @property
    def bos_id(self) -> int:
        return self.processor.bos_id()

    @property
    def eos_id(self) -> int:
        return self.processor.eos_id()

    @property
    def unk_id(self) -> int:
        return self.processor.unk_id()

    @property
    def id_to_piece(self) -> List[str]:
        """
        Return the complete vocabulary.
        """

        return [
            self.processor.id_to_piece(i)
            for i in range(self.vocab_size)
        ]


# ============================================================
# Create SentencePiece Training Files
# ============================================================

def create_training_files():
    """
    Create plain text corpus files for SentencePiece training.
    """

    TOKENIZER_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(TRAIN_FILE)

    source_file = TOKENIZER_DIR / "source.txt"
    target_file = TOKENIZER_DIR / "target.txt"

    df["source"].to_csv(
        source_file,
        index=False,
        header=False,
        encoding="utf-8",
    )

    df["target"].to_csv(
        target_file,
        index=False,
        header=False,
        encoding="utf-8",
    )

    return source_file, target_file


# ============================================================
# Train Tokenizers
# ============================================================

def train_tokenizers() -> None:
    """
    Train English and French SentencePiece tokenizers.
    """

    logger.info(
        "Preparing tokenizer corpus..."
    )

    source_file, target_file = create_training_files()

    logger.info(
        "Training English tokenizer..."
    )

    source_tokenizer = SentencePieceTokenizer(
        SOURCE_TOKENIZER_PREFIX
    )

    source_tokenizer.train(
        str(source_file)
    )

    logger.info(
        "Training French tokenizer..."
    )

    target_tokenizer = SentencePieceTokenizer(
        TARGET_TOKENIZER_PREFIX
    )

    target_tokenizer.train(
        str(target_file)
    )

    logger.info(
        "SentencePiece tokenizers created successfully."
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    train_tokenizers()