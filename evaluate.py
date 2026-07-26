"""
evaluate.py

Evaluate the trained Seq2Seq Machine Translation model.
Computes:
- Test Loss
- Perplexity
- BLEU
- ROUGE
Saves:
results/evaluation_metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tqdm import tqdm

from configs.config import DEVICE
from train import (
    model,
    criterion,
    evaluate,
    test_loader,
)
from inference import (
    translate_sentence,
    source_tokenizer,
    target_tokenizer,
)
from utils.metrics import evaluate_metrics


# ============================================================
# Helper Functions
# ============================================================

def clean_ids(ids, tokenizer):
    """
    Remove BOS, EOS and PAD tokens.
    """
    ignore = {
        tokenizer.pad_id,
        tokenizer.bos_id,
        tokenizer.eos_id,
    }

    return [i for i in ids if i not in ignore]


def decode_source(source_tensor):
    ids = clean_ids(
        source_tensor.cpu().tolist(),
        source_tokenizer,
    )

    return source_tokenizer.decode(ids)


def decode_target(target_tensor):
    ids = clean_ids(
        target_tensor.cpu().tolist(),
        target_tokenizer,
    )

    return target_tokenizer.decode(ids)


def save_metrics(metrics: dict):

    results_dir = Path("results")
    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {
        "Model": "Seq2Seq + Bahdanau Attention",
        "Source Language": "English",
        "Target Language": "French",
        "Evaluation": {
            "BLEU": round(metrics["BLEU"], 4),
            "ROUGE-1": round(metrics["ROUGE-1"], 4),
            "ROUGE-2": round(metrics["ROUGE-2"], 4),
            "ROUGE-L": round(metrics["ROUGE-L"], 4),
            "Test Loss": round(metrics["Test Loss"], 4),
            "Perplexity": round(metrics["Perplexity"], 4),
        },
        "Inference": {
            "Decoder": "Beam Search",
            "Attention": "Bahdanau Additive Attention",
        },
    }

    with open(
        results_dir / "evaluation_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            output,
            f,
            indent=4,
        )


print("=" * 60)
print("Seq2Seq Evaluation")
print("=" * 60)
print(f"Device : {DEVICE}")
print("=" * 60)

# ============================================================
# Evaluation Loop
# ============================================================

def run_evaluation():

    print("\nRunning evaluation on test dataset...\n")

    # ----------------------------------------
    # Test Loss & Perplexity
    # ----------------------------------------

    test_loss, test_perplexity = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=DEVICE,
    )

    references_text = []
    hypotheses_text = []

    references_tokens = []
    hypotheses_tokens = []

    model.eval()

    with torch.no_grad():

        progress = tqdm(
            test_loader,
            desc="Generating Translations",
        )

        for source, target in progress:

            batch_size = source.size(0)

            for i in range(batch_size):

                english = decode_source(
                    source[i]
                )

                reference = decode_target(
                    target[i]
                )

                prediction = translate_sentence(
                    english
                )

                references_text.append(
                    reference
                )

                hypotheses_text.append(
                    prediction
                )

                references_tokens.append(
                    [reference.split()]
                )

                hypotheses_tokens.append(
                    prediction.split()
                )

    metrics = evaluate_metrics(
        references_tokens=references_tokens,
        hypotheses_tokens=hypotheses_tokens,
        references_text=references_text,
        hypotheses_text=hypotheses_text,
        loss=test_loss,
    )

    metrics["Test Loss"] = test_loss
    metrics["Perplexity"] = test_perplexity

    save_metrics(metrics)

    return metrics

# ============================================================
# Main
# ============================================================

def print_results(metrics):

    print("\n")
    print("=" * 60)
    print("Evaluation Results")
    print("=" * 60)

    print(f"BLEU Score   : {metrics['BLEU']:.4f}")
    print(f"ROUGE-1      : {metrics['ROUGE-1']:.4f}")
    print(f"ROUGE-2      : {metrics['ROUGE-2']:.4f}")
    print(f"ROUGE-L      : {metrics['ROUGE-L']:.4f}")
    print(f"Test Loss    : {metrics['Test Loss']:.4f}")
    print(f"Perplexity   : {metrics['Perplexity']:.4f}")

    print("=" * 60)
    print("evaluation_metrics.json saved successfully.")
    print("=" * 60)


def main():

    metrics = run_evaluation()

    print_results(metrics)


if __name__ == "__main__":

    main()