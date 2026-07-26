"""
preprocessing.py

Text preprocessing utilities for Seq2Seq Machine Translation.
"""

from __future__ import annotations

import logging
import re
import unicodedata

logger = logging.getLogger(__name__)


def unicode_to_ascii(text: str) -> str:
    """
    Convert Unicode string to ASCII.
    """

    return "".join(
        c
        for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )


def normalize_text(text: str) -> str:
    """
    Normalize a sentence.

    Steps
    -----
    1. Lowercase
    2. Unicode normalization
    3. Separate punctuation
    4. Remove unwanted characters
    5. Collapse multiple spaces
    """

    text = unicode_to_ascii(text.lower().strip())

    # Separate punctuation
    text = re.sub(r"([.!?])", r" \1 ", text)

    # Keep letters, apostrophes, hyphens and punctuation
    text = re.sub(r"[^a-zA-Z.!?'\-]+", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def is_valid_pair(
    source: str,
    target: str,
    max_length: int = 30,
    min_length: int = 2,
) -> bool:
    """
    Validate a sentence pair.

    Conditions
    ----------
    - Non-empty
    - Minimum length
    - Maximum length
    """

    if not source or not target:
        return False

    source_len = len(source.split())
    target_len = len(target.split())

    if source_len < min_length or target_len < min_length:
        return False

    if source_len > max_length or target_len > max_length:
        return False

    return True