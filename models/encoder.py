"""
encoder.py

Bidirectional LSTM Encoder
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(
            input_dim,
            embedding_dim,
            padding_idx=0,
        )

        self.dropout = nn.Dropout(dropout)

        self.rnn = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )

    def combine_directions(self, state: torch.Tensor) -> torch.Tensor:
        """
        Convert:
        (num_layers*2, batch, hidden)

        into

        (num_layers, batch, hidden)

        by summing forward and backward states.
        """

        state = state.view(
            self.num_layers,
            2,
            state.size(1),
            self.hidden_dim,
        )

        state = state[:, 0] + state[:, 1]

        return state

    def forward(self, source):

        embedded = self.dropout(
            self.embedding(source)
        )

        outputs, (hidden, cell) = self.rnn(embedded)

        hidden = self.combine_directions(hidden)
        cell = self.combine_directions(cell)

        return outputs, hidden, cell