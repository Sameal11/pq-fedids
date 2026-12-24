"""
cnn1d.py - 1D convolutional classifier for tabular flow features (guide
Section 6: "1D-CNN: local patterns across features").

The 65 processed features are read as a 1-channel sequence of length 65:

    (batch, 65) -> (batch, 1, 65)
    -> [Conv1d(k, "same" padding) -> ReLU -> Dropout -> (MaxPool1d)] x 2-3 blocks
    -> global pooling over positions (average and/or max)
    -> Linear -> ReLU -> Dropout -> Linear -> num_classes logits

Like the MLP it always outputs `num_classes` raw logits (2 for binary), so the
same losses, evaluate() and Flower weight format apply.

Design notes
  * No BatchNorm, for the same reason as the MLP (running statistics average
    badly under FedAvg with non-IID clients). No normalisation layer at all:
    inputs are already standardised / one-hot (Phase 3).
  * MaxPool1d(2) after the first two blocks halves the sequence twice
    (65 -> 32 -> 16): about half the CPU time, with the same parameter count.
  * Default size (channels 32/64/96, kernels 5/5/3, head 144) is 57,106
    parameters for binary and 58,266 for multiclass - within 2% of the MLP
    (58,178 / 58,698), so update size and PQ overhead stay comparable.
  * Limitation: "neighbouring" features are neighbours only in the processed
    column order (numeric features, then one-hot proto/service/state), not by
    any real locality. The convolution can still learn useful combinations,
    but the order is arbitrary.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

GLOBAL_POOLS = ("avg", "max", "avgmax")


class CNN1D(nn.Module):
    """1D-CNN over the feature vector.

    Args:
        input_dim:    number of input features (sequence length), 65 for UNSW-NB15.
        num_classes:  number of output logits (>= 2).
        channels:     output channels of each conv block; 2 or 3 blocks.
        kernel_sizes: odd kernel size per block ("same" padding keeps the length).
        pool_sizes:   MaxPool1d size after each block (1 = no pooling).
        head_dim:     width of the hidden dense layer of the head.
        dropout:      dropout probability after every ReLU.
        global_pool:  "avg", "max" or "avgmax" (both, concatenated).
    """

    def __init__(self, input_dim: int, num_classes: int, channels: Sequence[int] = (32, 64, 96),
                 kernel_sizes: Sequence[int] = (5, 5, 3), pool_sizes: Sequence[int] = (2, 2, 1),
                 head_dim: int = 144, dropout: float = 0.2, global_pool: str = "avgmax") -> None:
        super().__init__()
        channels, kernel_sizes, pool_sizes = ([int(v) for v in x] for x in (channels, kernel_sizes, pool_sizes))
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2 (use 2 logits for binary), got {num_classes}")
        if not 2 <= len(channels) <= 3:
            raise ValueError(f"channels must have 2 or 3 entries (conv blocks), got {channels}")
        if not len(kernel_sizes) == len(pool_sizes) == len(channels):
            raise ValueError(f"channels, kernel_sizes and pool_sizes need the same length, got "
                             f"{channels}, {kernel_sizes}, {pool_sizes}")
        if any(c < 1 for c in channels) or head_dim < 1:
            raise ValueError("channels and head_dim must be positive")
        if any(k < 1 or k % 2 == 0 for k in kernel_sizes):
            raise ValueError(f"kernel sizes must be odd and positive (same padding), got {kernel_sizes}")
        if any(p < 1 for p in pool_sizes):
            raise ValueError(f"pool sizes must be >= 1, got {pool_sizes}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if global_pool not in GLOBAL_POOLS:
            raise ValueError(f"global_pool must be one of {GLOBAL_POOLS}, got {global_pool!r}")
        length = int(input_dim)
        for p in pool_sizes:
            length //= p
        if length < 1:
            raise ValueError(f"pool_sizes {pool_sizes} shrink a length-{input_dim} input to nothing")

        self.input_dim, self.num_classes = int(input_dim), int(num_classes)
        self.channels, self.kernel_sizes, self.pool_sizes = channels, kernel_sizes, pool_sizes
        self.head_dim, self.dropout, self.global_pool = int(head_dim), float(dropout), global_pool
        self.out_length = length

        blocks: list[nn.Module] = []
        prev = 1
        for c, k, p in zip(channels, kernel_sizes, pool_sizes):
            blocks += [nn.Conv1d(prev, c, kernel_size=k, padding=k // 2), nn.ReLU()]
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            if p > 1:
                blocks.append(nn.MaxPool1d(p))
            prev = c
        self.features = nn.Sequential(*blocks)
        pooled = prev * (2 if global_pool == "avgmax" else 1)
        head: list[nn.Module] = [nn.Linear(pooled, self.head_dim), nn.ReLU()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(self.head_dim, self.num_classes))   # logits, no softmax
        self.head = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"CNN1D expects input of shape (batch, {self.input_dim}), got {tuple(x.shape)}")
        z = self.features(x.unsqueeze(1))                 # (batch, channels[-1], out_length)
        if self.global_pool == "avg":
            pooled = z.mean(dim=2)
        elif self.global_pool == "max":
            pooled = z.amax(dim=2)
        else:
            pooled = torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1)
        return self.head(pooled)

    @property
    def n_conv_blocks(self) -> int:
        return len(self.channels)
