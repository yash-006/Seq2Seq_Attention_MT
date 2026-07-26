"""
beam_search.py

Improved Beam Search decoding for Seq2Seq Machine Translation.
"""

from __future__ import annotations

import torch

from configs.config import MAX_LENGTH, BEAM_SIZE


# ---------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------

LENGTH_PENALTY_ALPHA = 0.7
REPETITION_PENALTY = 1.5


# =========================================================
# Beam Search
# =========================================================

def beam_search(
    model,
    source,
    source_tokenizer,
    target_tokenizer,
    beam_size: int = BEAM_SIZE,
    max_length: int = MAX_LENGTH,
) -> str:

    model.eval()

    device = model.device

    source = source.to(device)

    with torch.no_grad():

        encoder_outputs, hidden, cell = model.encoder(source)

        mask = model.create_mask(source)

        bos_id = target_tokenizer.bos_id
        eos_id = target_tokenizer.eos_id
        pad_id = target_tokenizer.pad_id

        beams = [
            (
                [bos_id],     # generated tokens
                hidden,
                cell,
                0.0,          # accumulated log probability
            )
        ]

        completed = []

        for _ in range(max_length):

            candidates = []

            for tokens, hidden, cell, score in beams:

                last_token = tokens[-1]

                if last_token == eos_id:

                    completed.append(
                        (
                            tokens,
                            score,
                        )
                    )

                    continue

                decoder_input = torch.tensor(
                    [last_token],
                    dtype=torch.long,
                    device=device,
                )

                prediction, new_hidden, new_cell, _ = model.decoder(
                    decoder_input,
                    hidden,
                    cell,
                    encoder_outputs,
                    mask,
                )

                log_probs = torch.log_softmax(
                    prediction,
                    dim=1,
                )

                values, indices = torch.topk(
                    log_probs,
                    beam_size,
                )

                for value, index in zip(
                    values.squeeze(0),
                    indices.squeeze(0),
                ):

                    next_token = index.item()

                    new_score = score + value.item()

                    # -------------------------------
                    # Repetition Penalty
                    # -------------------------------

                    if len(tokens) >= 1:

                        if next_token == tokens[-1]:
                            new_score -= REPETITION_PENALTY

                    # -------------------------------
                    # Length Normalization
                    # -------------------------------

                    length = len(tokens) + 1

                    normalized_score = (
                        new_score /
                        (length ** LENGTH_PENALTY_ALPHA)
                    )

                    candidates.append(
                        (
                            tokens + [next_token],
                            new_hidden,
                            new_cell,
                            new_score,
                            normalized_score,
                        )
                    )

            if not candidates:
                break

            candidates.sort(
                key=lambda x: x[4],
                reverse=True,
            )

            beams = [
                (
                    tokens,
                    hidden,
                    cell,
                    score,
                )
                for tokens, hidden, cell, score, _
                in candidates[:beam_size]
            ]

        if completed:

            completed.sort(
                key=lambda x: x[1] / (len(x[0]) ** LENGTH_PENALTY_ALPHA),
                reverse=True,
            )

            best_tokens = completed[0][0]

        else:

            best_tokens = beams[0][0]

        filtered_tokens = [
            token
            for token in best_tokens
            if token not in (
                bos_id,
                eos_id,
                pad_id,
            )
        ]

        return target_tokenizer.decode(filtered_tokens)