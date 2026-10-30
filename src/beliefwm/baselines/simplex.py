"""Shares on the simplex and additive log-ratio coordinates, with class 0 as reference."""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

# Shares are clipped away from zero before a log is taken.
EPSILON: Final = 1e-9


def softmax(coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map ``(..., C - 1)`` log-ratio coordinates to ``(..., C)`` shares."""
    padded = np.concatenate((np.zeros((*coordinates.shape[:-1], 1)), coordinates), axis=-1)
    shifted = np.exp(padded - padded.max(axis=-1, keepdims=True))
    return np.asarray(shifted / shifted.sum(axis=-1, keepdims=True), dtype=np.float64)


def inverse_softmax(shares: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map ``(..., C)`` shares to their ``(..., C - 1)`` log-ratio coordinates."""
    safe = np.clip(shares, EPSILON, None)
    return np.asarray(np.log(safe[..., 1:] / safe[..., :1]), dtype=np.float64)
