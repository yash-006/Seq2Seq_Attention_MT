"""
inference.py

Inference script for English → French
Machine Translation using Seq2Seq + Bahdanau Attention.
"""

from __future__ import annotations

import torch

from configs.config import (
    DEVICE,
    EMBEDDING_DIM,
    ENCODER_HIDDEN_DIM,
    DECODER_HIDDEN_DIM,
    NUM_LAYERS,
    DROPOUT,
    BEST_MODEL_PATH,
    SOURCE_TOKENIZER_PREFIX,
    TARGET_TOKENIZER_PREFIX,
    MAX_LENGTH,
)

from utils.vocabulary import SentencePieceTokenizer
from models.encoder import Encoder
from models.attention import BahdanauAttention
from models.decoder import Decoder
from models.seq2seq import Seq2Seq
from utils.beam_search import beam_search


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
# Load Trained Model
# ============================================================

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE,
)

model.load_state_dict(checkpoint)

model.eval()

print("=" * 60)
print("Seq2Seq Machine Translation")
print("=" * 60)
print(f"Device : {DEVICE}")
print(f"Model  : {BEST_MODEL_PATH}")
print("=" * 60)


# ============================================================
# Helper Function
# ============================================================

def preprocess_sentence(
    sentence: str,
) -> torch.Tensor:
    """
    Convert an English sentence into a source tensor.
    """

    token_ids = source_tokenizer.encode(sentence)

    token_ids = token_ids[: MAX_LENGTH - 2]

    token_ids = (
        [source_tokenizer.bos_id]
        + token_ids
        + [source_tokenizer.eos_id]
    )

    source_tensor = torch.tensor(
        token_ids,
        dtype=torch.long,
    ).unsqueeze(0)

    return source_tensor

# ============================================================
# Translation Function
# ============================================================

def translate_sentence(
    sentence: str,
) -> str:
    """
    Translate an English sentence into French.
    """

    source_tensor = preprocess_sentence(
        sentence
    ).to(DEVICE)

    prediction = beam_search(
        model=model,
        source=source_tensor,
        source_tokenizer=source_tokenizer,
        target_tokenizer=target_tokenizer,
    )

    return prediction


# ============================================================
# Interactive Inference
# ============================================================

def main() -> None:
    """
    Interactive translation console.
    """

    print("\nEnglish → French Translator")
    print("Type 'exit' to quit.\n")

    while True:

        sentence = input(
            "English: "
        ).strip()

        if not sentence:
            print(
                "Please enter a sentence.\n"
            )
            continue

        if sentence.lower() in {
            "exit",
            "quit",
            "q",
        }:
            print(
                "\nGoodbye!"
            )
            break

        translation = translate_sentence(
            sentence
        )

        print(
            f"French : {translation}\n"
        )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":

    main()