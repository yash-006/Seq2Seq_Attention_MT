"""
train.py

Training script for Seq2Seq Machine Translation
with Bahdanau Attention.
"""

from __future__ import annotations

import random
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from configs.config import (
    DEVICE,
    SEED,
    NUM_EPOCHS,
    LEARNING_RATE,
    CLIP,
    TEACHER_FORCING_RATIO,
    EMBEDDING_DIM,
    ENCODER_HIDDEN_DIM,
    DECODER_HIDDEN_DIM,
    NUM_LAYERS,
    DROPOUT,
    BEST_MODEL_PATH,
    LAST_CHECKPOINT_PATH,
    HISTORY_PATH,
    SOURCE_TOKENIZER_PREFIX,
    TARGET_TOKENIZER_PREFIX,
)

from utils.dataloader import get_dataloaders
from utils.vocabulary import SentencePieceTokenizer

from models.encoder import Encoder
from models.attention import BahdanauAttention
from models.decoder import Decoder
from models.seq2seq import Seq2Seq


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# Seed must be set BEFORE model initialization
set_seed(SEED)


# ============================================================
# Utility Functions
# ============================================================

def epoch_time(start_time, end_time) -> tuple[int, int]:
    """
    Calculate epoch training time.
    """

    elapsed = int(end_time - start_time)

    minutes = elapsed // 60

    seconds = elapsed % 60

    return minutes, seconds


def count_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters.
    """

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# Load Tokenizers
# ============================================================

source_tokenizer = SentencePieceTokenizer(
    SOURCE_TOKENIZER_PREFIX
)

target_tokenizer = SentencePieceTokenizer(
    TARGET_TOKENIZER_PREFIX
)

source_tokenizer.load()

target_tokenizer.load()


# ============================================================
# Vocabulary Information
# ============================================================

INPUT_DIM = source_tokenizer.vocab_size

OUTPUT_DIM = target_tokenizer.vocab_size

SOURCE_PAD_IDX = source_tokenizer.pad_id

TARGET_PAD_IDX = target_tokenizer.pad_id


# ============================================================
# DataLoaders
# ============================================================

train_loader, valid_loader, test_loader = get_dataloaders()


# ============================================================
# Build Model
# ============================================================

attention = BahdanauAttention(
    ENCODER_HIDDEN_DIM,
    DECODER_HIDDEN_DIM,
)

encoder = Encoder(
    input_dim=INPUT_DIM,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=ENCODER_HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
)

decoder = Decoder(
    output_dim=OUTPUT_DIM,
    embedding_dim=EMBEDDING_DIM,
    encoder_hidden_dim=ENCODER_HIDDEN_DIM,
    decoder_hidden_dim=DECODER_HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
    attention=attention,
    pad_idx=TARGET_PAD_IDX,
)

model = Seq2Seq(
    encoder=encoder,
    decoder=decoder,
    device=DEVICE,
    pad_idx=SOURCE_PAD_IDX,
).to(DEVICE)


# ============================================================
# Optimizer & Loss
# ============================================================

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

criterion = nn.CrossEntropyLoss(
    ignore_index=TARGET_PAD_IDX,
)


# ============================================================
# Model Summary
# ============================================================

print("=" * 60)
print("Seq2Seq Machine Translation")
print("=" * 60)
print(f"Device               : {DEVICE}")
print(f"Input Vocabulary     : {INPUT_DIM:,}")
print(f"Output Vocabulary    : {OUTPUT_DIM:,}")
print(f"Source PAD Token ID  : {SOURCE_PAD_IDX}")
print(f"Target PAD Token ID  : {TARGET_PAD_IDX}")
print(f"Trainable Parameters : {count_parameters(model):,}")
print("=" * 60)

# ============================================================
# Training Function
# ============================================================

def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    criterion,
    clip: float,
    device,
    teacher_forcing_ratio: float,
) -> float:
    """
    Train the model for one epoch.
    """

    model.train()

    epoch_loss = 0.0

    progress_bar = tqdm(
        dataloader,
        desc="Training",
        leave=False,
    )

    for source, target in progress_bar:

        source = source.to(device)

        target = target.to(device)

        optimizer.zero_grad()

        output = model(
            source,
            target,
            teacher_forcing_ratio=teacher_forcing_ratio,
        )

        output_dim = output.shape[-1]

        output = output[:, 1:].contiguous().view(
            -1,
            output_dim,
        )

        target = target[:, 1:].contiguous().view(-1)

        loss = criterion(
            output,
            target,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            clip,
        )

        optimizer.step()

        epoch_loss += loss.item()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
        )

    return epoch_loss / max(len(dataloader), 1)


# ============================================================
# Validation Function
# ============================================================

def evaluate(
    model: nn.Module,
    dataloader,
    criterion,
    device,
) -> tuple[float, float]:
    """
    Evaluate the model on validation or test data.

    Returns:
        Average loss and perplexity.
    """

    model.eval()

    epoch_loss = 0.0

    with torch.no_grad():

        progress_bar = tqdm(
            dataloader,
            desc="Validation",
            leave=False,
        )

        for source, target in progress_bar:

            source = source.to(device)

            target = target.to(device)

            output = model(
                source,
                target,
                teacher_forcing_ratio=0.0,
            )

            output_dim = output.shape[-1]

            output = output[:, 1:].contiguous().view(
                -1,
                output_dim,
            )

            target = target[:, 1:].contiguous().view(-1)

            loss = criterion(
                output,
                target,
            )

            epoch_loss += loss.item()

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
            )

    average_loss = epoch_loss / max(len(dataloader), 1)

    perplexity = torch.exp(
        torch.tensor(
            average_loss,
            device=device,
        )
    ).item()

    return average_loss, perplexity

# ============================================================
# Main Training Loop
# ============================================================

def main():

    start_epoch = 0
    best_valid_loss = float("inf")

    history = {
        "train_loss": [],
        "valid_loss": [],
        "perplexity": [],
    }

    # ============================================================
    # Resume from checkpoint if available
    # ============================================================

    if LAST_CHECKPOINT_PATH.exists():

        print("\nFound checkpoint. Resuming training...\n")

        checkpoint = torch.load(
            LAST_CHECKPOINT_PATH,
            map_location=DEVICE,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"]

        best_valid_loss = checkpoint["valid_loss"]

        print(
            f"Resuming from Epoch {start_epoch + 1}"
        )

        print(
            f"Previous Validation Loss : {best_valid_loss:.4f}"
        )

        print()

    else:

        print("\nNo checkpoint found.")

        print("Starting fresh training.\n")

    # ============================================================
    # Load history if available
    # ============================================================

    if HISTORY_PATH.exists():

        try:

            with open(
                HISTORY_PATH,
                "r",
                encoding="utf-8",
            ) as f:

                history = json.load(f)

        except Exception:

            pass

    print("Starting Training...\n")

    # ============================================================
    # Training Loop
    # ============================================================

    for epoch in range(start_epoch, NUM_EPOCHS):

        start_time = time.time()

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            clip=CLIP,
            device=DEVICE,
            teacher_forcing_ratio=TEACHER_FORCING_RATIO,
        )

        valid_loss, perplexity = evaluate(
            model=model,
            dataloader=valid_loader,
            criterion=criterion,
            device=DEVICE,
        )

        end_time = time.time()

        epoch_mins, epoch_secs = epoch_time(
            start_time,
            end_time,
        )

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)
        history["perplexity"].append(perplexity)

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "perplexity": perplexity,
        }

        torch.save(
            checkpoint,
            LAST_CHECKPOINT_PATH,
        )

        if valid_loss < best_valid_loss:

            best_valid_loss = valid_loss

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH,
            )

        print("-" * 60)

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}]"
        )

        print(
            f"Time            : {epoch_mins}m {epoch_secs}s"
        )

        print(
            f"Train Loss      : {train_loss:.4f}"
        )

        print(
            f"Validation Loss : {valid_loss:.4f}"
        )

        print(
            f"Perplexity      : {perplexity:.4f}"
        )

        print("-" * 60)

        with open(
            HISTORY_PATH,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                history,
                f,
                indent=4,
            )

    print("\nTraining Completed.\n")

    print("Loading Best Model...\n")

    model.load_state_dict(
        torch.load(
            BEST_MODEL_PATH,
            map_location=DEVICE,
        )
    )

    test_loss, test_perplexity = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=DEVICE,
    )

    print("=" * 60)

    print("Final Test Results")

    print("=" * 60)

    print(
        f"Test Loss       : {test_loss:.4f}"
    )

    print(
        f"Test Perplexity : {test_perplexity:.4f}"
    )

    print("=" * 60)


# ============================================================
# Run Training
# ============================================================

if __name__ == "__main__":

    main()