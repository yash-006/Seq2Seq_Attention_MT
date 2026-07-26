"""
attention.py

Bahdanau Additive Attention
with padding mask support.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):

    def __init__(
        self,
        encoder_hidden_dim: int,
        decoder_hidden_dim: int,
    ):
        super().__init__()

        self.energy = nn.Linear(
            encoder_hidden_dim * 2 + decoder_hidden_dim,
            decoder_hidden_dim,
        )

        self.score = nn.Linear(
            decoder_hidden_dim,
            1,
            bias=False,
        )

        self.tanh = nn.Tanh()

    def forward(
        self,
        hidden,
        encoder_outputs,
        mask,
    ):
        """
        hidden:
            (batch, hidden)

        encoder_outputs:
            (batch, src_len, hidden*2)

        mask:
            (batch, src_len)
        """

        src_len = encoder_outputs.size(1)

        hidden = hidden.unsqueeze(1).repeat(
            1,
            src_len,
            1,
        )

        energy = self.tanh(
            self.energy(
                torch.cat(
                    (hidden, encoder_outputs),
                    dim=2,
                )
            )
        )

        attention = self.score(
            energy
        ).squeeze(2)

        attention = attention.masked_fill(
            mask == 0,
            -1e10,
        )

        return torch.softmax(
            attention,
            dim=1,
        )