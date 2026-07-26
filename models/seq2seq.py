"""
seq2seq.py

Complete Seq2Seq Model
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn


class Seq2Seq(nn.Module):

    def __init__(
        self,
        encoder,
        decoder,
        device,
        pad_idx,
    ):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.pad_idx = pad_idx

    def create_mask(
        self,
        source,
    ):
        """
        Create encoder padding mask.

        Returns:
            (batch, src_len)
        """
        return source != self.pad_idx

    def forward(
        self,
        source,
        target,
        teacher_forcing_ratio=0.5,
    ):

        batch_size = source.size(0)
        target_len = target.size(1)
        vocab_size = self.decoder.output_dim

        outputs = torch.zeros(
            batch_size,
            target_len,
            vocab_size,
            device=self.device,
        )

        encoder_outputs, hidden, cell = self.encoder(source)

        mask = self.create_mask(source)

        input_token = target[:, 0]

        for t in range(1, target_len):

            prediction, hidden, cell, _ = self.decoder(
                input_token,
                hidden,
                cell,
                encoder_outputs,
                mask,
            )

            outputs[:, t] = prediction

            teacher_force = (
                random.random()
                < teacher_forcing_ratio
            )

            top1 = prediction.argmax(1)

            input_token = (
                target[:, t]
                if teacher_force
                else top1
            )

        return outputs