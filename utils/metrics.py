"""
metrics.py

Evaluation metrics for Seq2Seq Machine Translation.
"""

from __future__ import annotations

import math

from nltk.translate.bleu_score import (
    corpus_bleu,
    SmoothingFunction,
)

from rouge_score import rouge_scorer


# ============================================================
# BLEU Score
# ============================================================

def calculate_bleu(
    references: list[list[list[str]]],
    hypotheses: list[list[str]],
) -> float:
    """
    Calculate corpus BLEU score.

    Args:
        references: List of reference sentences.
        hypotheses: List of predicted sentences.

    Returns:
        BLEU score.
    """

    smoothie = SmoothingFunction().method4

    bleu = corpus_bleu(
        references,
        hypotheses,
        smoothing_function=smoothie,
    )

    return bleu


# ============================================================
# ROUGE Score
# ============================================================

def calculate_rouge(
    references: list[str],
    hypotheses: list[str],
) -> dict[str, float]:
    """
    Calculate average ROUGE scores.

    Returns:
        Dictionary containing ROUGE-1,
        ROUGE-2 and ROUGE-L F1 scores.
    """

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    rouge1 = 0.0
    rouge2 = 0.0
    rougel = 0.0

    total = len(references)

    for reference, hypothesis in zip(
        references,
        hypotheses,
    ):

        scores = scorer.score(
            reference,
            hypothesis,
        )

        rouge1 += scores["rouge1"].fmeasure
        rouge2 += scores["rouge2"].fmeasure
        rougel += scores["rougeL"].fmeasure

    return {
        "ROUGE-1": rouge1 / max(total, 1),
        "ROUGE-2": rouge2 / max(total, 1),
        "ROUGE-L": rougel / max(total, 1),
    }


# ============================================================
# Perplexity
# ============================================================

def calculate_perplexity(
    loss: float,
) -> float:
    """
    Calculate perplexity from cross entropy loss.
    """

    return math.exp(loss)


# ============================================================
# Overall Metrics
# ============================================================

def evaluate_metrics(
    references_tokens: list[list[list[str]]],
    hypotheses_tokens: list[list[str]],
    references_text: list[str],
    hypotheses_text: list[str],
    loss: float,
) -> dict:
    """
    Compute all evaluation metrics.
    """

    bleu = calculate_bleu(
        references_tokens,
        hypotheses_tokens,
    )

    rouge = calculate_rouge(
        references_text,
        hypotheses_text,
    )

    perplexity = calculate_perplexity(
        loss,
    )

    return {
        "BLEU": bleu,
        "ROUGE-1": rouge["ROUGE-1"],
        "ROUGE-2": rouge["ROUGE-2"],
        "ROUGE-L": rouge["ROUGE-L"],
        "Perplexity": perplexity,
    }