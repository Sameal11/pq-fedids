"""
weights.py - move model weights in Flower's format, and measure their size.

Flower exchanges a model as a list of NumPy arrays. The order is the model's
state_dict() order, which is fixed by the order layers are defined in, so
the server, every client and every model built by build_model(cfg) agree.

    weights = get_weights(model)        # list[np.ndarray], independent copies
    set_weights(other_model, weights)   # checks count and shapes first

On the wire Flower serialises each array with np.save(..., allow_pickle=False)
(flwr.common.ndarray_to_bytes); model_size_report() counts exactly those bytes,
which is the plaintext update Person C's PQ envelope encrypts and signs.
"""

from __future__ import annotations

import io
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn


def get_weights(model: nn.Module) -> list[np.ndarray]:
    """All state_dict entries as NumPy arrays, in state_dict order.

    Returns COPIES: tensor.numpy() shares memory with the model on CPU, so
    without copying, further training would silently change arrays that were
    already handed to the server.
    """
    return [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]


def set_weights(model: nn.Module, weights: Sequence[np.ndarray]) -> None:
    """Load a list from get_weights() into `model` (same architecture).

    Raises ValueError if the number of arrays or any shape does not match,
    naming the offending parameter.
    """
    state = model.state_dict()
    if len(weights) != len(state):
        raise ValueError(f"Expected {len(state)} arrays (keys: {list(state)}), got {len(weights)}")
    new_state = OrderedDict()
    for (name, current), array in zip(state.items(), weights):
        array = np.asarray(array)
        if tuple(array.shape) != tuple(current.shape):
            raise ValueError(f"Shape mismatch for {name}: model {tuple(current.shape)}, "
                             f"received {tuple(array.shape)}")
        new_state[name] = torch.as_tensor(array.copy(), dtype=current.dtype, device=current.device)
    model.load_state_dict(new_state, strict=True)


def _npy_bytes(array: np.ndarray) -> int:
    """Size of one array serialised the way Flower does (np.save, no pickle)."""
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getbuffer().nbytes


def model_size_report(model: nn.Module) -> dict[str, Any]:
    """Parameter count and update size of one model update.

    raw_bytes:     sum of array data sizes (float32: 4 bytes per value)
    flower_bytes:  bytes Flower actually sends (np.save headers included)
    """
    weights = get_weights(model)
    names = list(model.state_dict().keys())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    layers = [{"name": n, "shape": list(w.shape), "dtype": str(w.dtype), "values": int(w.size),
               "raw_bytes": int(w.nbytes), "flower_bytes": _npy_bytes(w)} for n, w in zip(names, weights)]
    return {
        "n_arrays": len(weights),
        "n_parameters": sum(int(w.size) for w in weights),
        "n_trainable_parameters": int(trainable),
        "n_buffers": sum(1 for _ in model.buffers()),
        "raw_bytes": sum(layer["raw_bytes"] for layer in layers),
        "flower_bytes": sum(layer["flower_bytes"] for layer in layers),
        "layers": layers,
    }
