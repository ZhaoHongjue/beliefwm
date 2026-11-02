"""Expanding-window folds and the starting windows of free runs.

The first half of the steps is the first training block; the rest is split into
five test blocks, and each fold trains on everything before its block. Time order
is never broken, so no forecaster is scored on a window that shaped its own
parameters.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

DEFAULT_TRAIN_FRACTION: Final = 0.5
DEFAULT_FOLDS: Final = 5
# Free runs per fold. One origin per fold would measure the calendar rather than
# the forecaster; this many spread the runs over the test block.
DEFAULT_MAX_ORIGINS: Final = 40


def fold_bounds(
    total: int, folds: int = DEFAULT_FOLDS, train_fraction: float = DEFAULT_TRAIN_FRACTION
) -> list[tuple[int, int]]:
    """Cut ``total`` ordered steps into expanding train/test blocks.

    Args:
        total: Number of steps.
        folds: Number of test blocks.
        train_fraction: Fraction of the steps in the first training block.

    Returns:
        ``(train_end, test_end)`` positions; fold ``k`` trains on steps
        ``[0, train_end)`` and is tested on ``[train_end, test_end)``.

    Raises:
        ValueError: If there are too few steps to hold anything out.
    """
    first = int(total * train_fraction)
    if total < 4 or first < 2 or first >= total:
        raise ValueError(f"need more steps to evaluate out of sample (have {total})")
    edges = np.unique(np.linspace(first, total, folds + 1).astype(int))
    return [(int(edges[i]), int(edges[i + 1])) for i in range(edges.size - 1)]


def rollout_origins(
    steps: NDArray[np.int64], train_end: int, test_end: int, max_origins: int
) -> NDArray[np.int64]:
    """The windows a fold's free runs start from: at most ``max_origins``, evenly spread.

    Every origin is a test step, so every simulated window is held out; the origin
    itself is observed history, which a forecast may condition on.
    """
    candidates = steps[train_end:test_end]
    stride = max(1, int(np.ceil(candidates.size / max_origins)))
    return np.asarray(candidates[::stride], dtype=np.int64)


def contiguous_run(steps: NDArray[np.int64], start: int, horizon: int) -> int:
    """How many windows can be simulated from ``start`` before the series has a gap."""
    usable = {int(step) for step in steps}
    length = 0
    while length < horizon and (start + length) in usable:
        length += 1
    return length
