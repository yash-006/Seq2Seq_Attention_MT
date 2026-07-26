"""
visualization.py

Visualization utilities for Seq2Seq Machine Translation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from configs.config import (
    HISTORY_PATH,
    RESULT_DIR,
)


# ============================================================
# Load Training History
# ============================================================

def load_history() -> dict:
    """
    Load training history from JSON file.
    """

    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            f"History file not found: {HISTORY_PATH}"
        )

    with open(
        HISTORY_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        history = json.load(file)

    return history


# ============================================================
# Plot Loss Curves
# ============================================================

def plot_loss(
    history: dict,
) -> None:
    """
    Plot training and validation loss.
    """

    epochs = range(
        1,
        len(history["train_loss"]) + 1,
    )

    plt.figure(
        figsize=(8, 5),
    )

    plt.plot(
        epochs,
        history["train_loss"],
        label="Training Loss",
        linewidth=2,
    )

    plt.plot(
        epochs,
        history["valid_loss"],
        label="Validation Loss",
        linewidth=2,
    )

    plt.title(
        "Training and Validation Loss"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    output_path = RESULT_DIR / "loss_curve.png"

    plt.savefig(
        output_path,
        dpi=300,
    )

    plt.close()

    print(
        f"Loss curve saved to: {output_path}"
    )

# ============================================================
# Plot Perplexity Curve
# ============================================================

def plot_perplexity(
    history: dict,
) -> None:
    """
    Plot validation perplexity.
    """

    epochs = range(
        1,
        len(history["perplexity"]) + 1,
    )

    plt.figure(
        figsize=(8, 5),
    )

    plt.plot(
        epochs,
        history["perplexity"],
        label="Validation Perplexity",
        linewidth=2,
    )

    plt.title(
        "Validation Perplexity"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Perplexity")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    output_path = RESULT_DIR / "perplexity_curve.png"

    plt.savefig(
        output_path,
        dpi=300,
    )

    plt.close()

    print(
        f"Perplexity curve saved to: {output_path}"
    )


# ============================================================
# Generate All Visualizations
# ============================================================

def visualize_training() -> None:
    """
    Generate all training visualizations.
    """

    history = load_history()

    plot_loss(history)

    plot_perplexity(history)

    print("\nVisualization completed successfully.")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    visualize_training()