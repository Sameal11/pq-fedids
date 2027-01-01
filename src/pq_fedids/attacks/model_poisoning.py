"""Model poisoning attack, simulated for evaluation (Person B).

A malicious client scales its update by a large factor before sending it, to
outweigh the honest clients in the average.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def scale_update(global_weights: Sequence[np.ndarray], local_weights: Sequence[np.ndarray],
                 factor: float) -> list[np.ndarray]:
    """w_global + factor * (w_local - w_global).

    factor 1 is honest. 10 makes the client count about ten times as much.
    A negative factor pushes the global model away from what was learned.
    """
    if factor == 1:
        return list(local_weights)
    return [(g + factor * (w - g)).astype(w.dtype) for g, w in zip(global_weights, local_weights, strict=True)]
