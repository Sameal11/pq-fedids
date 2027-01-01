"""Label flipping attack, simulated for evaluation (Person B).

A malicious client trains on wrong labels, so its update weakens the detector.
Only its training labels change. Its validation labels stay correct, so the
validation scores we follow keep their meaning.
"""

from __future__ import annotations

import numpy as np

MODES = ("none", "to_normal", "swap")


def flip_labels(y: np.ndarray, mode: str, normal: int, num_classes: int) -> np.ndarray:
    """New labels; the input is not changed.

    to_normal  every attack is labelled as normal traffic, to blind the detector
    swap       class c becomes class C-1-c (binary: normal and attack change places)
    """
    if mode == "none":
        return y
    if mode == "to_normal":
        return np.full_like(y, normal)
    if mode == "swap":
        return (num_classes - 1 - y).astype(y.dtype)
    raise ValueError(f"attack.labels={mode!r} is unknown, choose from {MODES}")
