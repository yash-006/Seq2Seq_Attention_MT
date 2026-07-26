"""
decoder.py

Attention-based LSTM Decoder
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Decoder(nn.Module):

    def __init__(
        self,
        output_dim,
        embedding_dim,
        encoder_hidden_dim,
        decoder_hidden_dim,
        num_layers,
        dropout,
        attention,
        pad_idx,
    ):
        super().__init__()

        self.output_dim = output_dim
        self.attention = attention

        self.embedding = nn.Embedding(
            output_dim,
            embedding_dim,
            padding_idx=pad_idx,
        )

        self.dropout = nn.Dropout(dropout)

        self.rnn = nn.LSTM(
            embedding_dim + encoder_hidden_dim * 2,
            decoder_hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.fc_out = nn.Linear(
            decoder_hidden_dim
            + encoder_hidden_dim * 2
            + embedding_dim,
            output_dim,
        )

    def forward(
        self,
        input_token,
        hidden,
        cell,
        encoder_outputs,
        mask,
    ):

        input_token = input_token.unsqueeze(1)

        embedded = self.dropout(
            self.embedding(input_token)
        )

        attention = self.attention(
            hidden[-1],
            encoder_outputs,
            mask,
        )

        context = torch.bmm(
            attention.unsqueeze(1),
            encoder_outputs,
        )

        rnn_input = torch.cat(
            (
                embedded,
                context,
            ),
            dim=2,
        )

        output, (hidden, cell) = self.rnn(
            rnn_input,
            (hidden, cell),
        )

        prediction = self.fc_out(
            torch.cat(
                (
                    output.squeeze(1),
                    context.squeeze(1),
                    embedded.squeeze(1),
                ),
                dim=1,
            )
        )

        return (
            prediction,
            hidden,
            cell,
            attention,
        )