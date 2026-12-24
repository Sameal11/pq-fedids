"""
mlp.py - multilayer perceptron for tabular flow features (guide Section 6:
"MLP (3 to 4 dense layers): tabular flow features; first baseline").

    input_dim -> [Linear -> (LayerNorm) -> ReLU -> Dropout] x len(hidden_dims) -> Linear -> logits

Output: always `num_classes` raw logits (2 for binary, 10 for UNSW-NB15
multiclass), so the same cross-entropy loss and the same evaluate() work for
both tasks; softmax is applied by the loss / at evaluation, not here.

Normalisation - why there is no BatchNorm:
  BatchNorm keeps running mean/variance BUFFERS estimated from each client's
  batches. Under FedAvg with non-IID clients those statistics describe
  different distributions, and averaging them gives values that match no real
  data, so the global model is miscalibrated at evaluation time (the reason
  FedBN and similar methods exist). We therefore use:
    norm="none"       (default) inputs are already standardised / one-hot
                      (Phase 3), the network is shallow, and it has the fewest
                      parameters, i.e. the smallest encrypted update;
    norm="layernorm"  optional ablation: normalises each sample on its own,
                      has no running statistics, so it is safe under FedAvg.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

NORMS = ("none", "layernorm")


class MLP(nn.Module):
    """Fully connected classifier with ReLU and dropout.

    Args:
        input_dim:    number of input features (65 for processed UNSW-NB15).
        num_classes:  number of output logits (>= 2).
        hidden_dims:  sizes of the hidden layers; 2 or 3 of them, so that with
                      the output layer the network has 3 or 4 dense layers.
        dropout:      dropout probability after each hidden activation.
        norm:         "none" or "layernorm" (see module docstring).
    """

    def __init__(self, input_dim: int, num_classes: int, hidden_dims: Sequence[int] = (256, 128, 64),
                 dropout: float = 0.2, norm: str = "none") -> None:
        super().__init__()
        hidden_dims = [int(h) for h in hidden_dims]
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2 (use 2 logits for binary), got {num_classes}")
        if not 2 <= len(hidden_dims) <= 3:
            raise ValueError(f"hidden_dims must have 2 or 3 entries (3-4 dense layers in total), "
                             f"got {hidden_dims}")
        if any(h < 1 for h in hidden_dims):
            raise ValueError(f"hidden sizes must be positive, got {hidden_dims}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if norm not in NORMS:
            raise ValueError(f"norm must be one of {NORMS} (BatchNorm is deliberately not offered), got {norm!r}")

        self.input_dim, self.num_classes = int(input_dim), int(num_classes)
        self.hidden_dims, self.dropout, self.norm = hidden_dims, float(dropout), norm

        layers: list[nn.Module] = []
        prev = self.input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if norm == "layernorm":
                layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(prev, self.num_classes)   # logits, no softmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"MLP expects input of shape (batch, {self.input_dim}), got {tuple(x.shape)}")
        return self.head(self.features(x))

    @property
    def n_dense_layers(self) -> int:
        return len(self.hidden_dims) + 1
