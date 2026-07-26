"""
visualize_attention.py

Generate Attention Heatmap
for Seq2Seq + Bahdanau Attention.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch

from inference import (
    model,
    DEVICE,
    preprocess_sentence,
    source_tokenizer,
    target_tokenizer,
)

from configs.config import MAX_LENGTH


def translate_with_attention(sentence: str):

    model.eval()

    source = preprocess_sentence(sentence).to(DEVICE)

    with torch.no_grad():

        encoder_outputs, hidden, cell = model.encoder(source)

        mask = model.create_mask(source)

        input_token = torch.tensor(
            [target_tokenizer.bos_id],
            device=DEVICE,
        )

        output_tokens = []
        attentions = []

        for _ in range(MAX_LENGTH):

            prediction, hidden, cell, attention = model.decoder(
                input_token,
                hidden,
                cell,
                encoder_outputs,
                mask,
            )

            pred_token = prediction.argmax(1)

            token_id = pred_token.item()

            if token_id == target_tokenizer.eos_id:
                break

            output_tokens.append(token_id)

            attentions.append(
                attention.squeeze(0).cpu().numpy()
            )

            input_token = pred_token

    src_tokens = source.squeeze(0).cpu().tolist()

    src_words = source_tokenizer.decode(src_tokens).split()

    tgt_words = target_tokenizer.decode(output_tokens).split()

    return src_words, tgt_words, attentions


def plot_attention(sentence):

    src_words, tgt_words, attentions = translate_with_attention(sentence)

    attention_matrix = torch.tensor(attentions)

    plt.figure(figsize=(10, 8))

    plt.imshow(
        attention_matrix,
        cmap="viridis",
        aspect="auto",
    )

    plt.xticks(
        range(len(src_words)),
        src_words,
        rotation=45,
    )

    plt.yticks(
        range(len(tgt_words)),
        tgt_words,
    )

    plt.xlabel("Source Sentence")

    plt.ylabel("Generated Translation")

    plt.title("Bahdanau Attention Heatmap")

    plt.colorbar()

    plt.tight_layout()

    plt.savefig(
        "results/attention_heatmap.png",
        dpi=300,
    )

    plt.show()


if __name__ == "__main__":

    sentence = input("English Sentence : ")

    plot_attention(sentence)