"""Pooling several LLMs' stance scores and placing the three-class cut points.

Every scoring model has its own calibration: on texasgun Qwen's median score is
+0.34 against Llama-3.1's -0.03. Two steps remove that from the population series:

1. :func:`ensemble_scores` keeps only the order each model put the posts in
   (rank normalisation) and averages the orders, which also cancels the
   independent part of each model's labelling error.
2. :func:`calibrate_thresholds` cuts the pooled scores where the corpus split
   matches the hand-labelled gold set (:func:`gold_target_shares`), and
   :func:`snap_thresholds` moves the cuts onto histogram bin edges so the three
   classes are exact unions of bins.

The population's *level* is then anchored to hand labels, and only its movement
over time comes from the models.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.labeling.agreement import rank_normalize
from beliefwm.labeling.gold import GoldItem

CLASS_NAMES: Final[tuple[str, str, str]] = ("opposes", "neutral", "supports")
# Rating 3 on the 1..5 rubric is "no side".
_NEUTRAL_RATING: Final = 3


def ensemble_scores(columns: Sequence[NDArray[np.floating[Any]]]) -> NDArray[np.float64]:
    """The mean rank-normalised score of several models, in ``[-1, 1]``.

    Args:
        columns: One score array per model, all covering the same posts.

    Raises:
        ValueError: If no columns are given or their lengths differ.
    """
    if not columns:
        raise ValueError("ensemble_scores needs at least one score array")
    size = columns[0].size
    if any(column.size != size for column in columns):
        raise ValueError("every score array must cover the same rows")
    total = np.zeros(size, dtype=np.float64)
    for column in columns:
        total += rank_normalize(column)
    return total / len(columns)


def gold_target_shares(
    items: Sequence[GoldItem], *, random_only: bool = True
) -> tuple[float, float, float]:
    """The corpus shares of opposes / neutral / supports estimated from gold.

    Only the uniformly drawn ``random`` stratum is unbiased; the ``hard`` stratum
    oversamples posts the models disagree on.

    Args:
        items: Gold items; unlabelled ones are ignored.
        random_only: Use the ``random`` stratum alone.

    Raises:
        ValueError: If no labelled item is left.
    """
    ratings = np.asarray(
        [
            item.rating
            for item in items
            if item.labelled and (item.stratum == "random" or not random_only)
        ],
        dtype=np.int64,
    )
    if ratings.size == 0:
        raise ValueError("no labelled gold item to estimate the corpus shares from")
    total = float(ratings.size)
    return (
        float(np.count_nonzero(ratings < _NEUTRAL_RATING)) / total,
        float(np.count_nonzero(ratings == _NEUTRAL_RATING)) / total,
        float(np.count_nonzero(ratings > _NEUTRAL_RATING)) / total,
    )


def calibrate_thresholds(
    values: NDArray[np.floating[Any]], target: tuple[float, float, float]
) -> tuple[float, float]:
    """The two cut points that split ``values`` into the ``target`` shares.

    Args:
        values: What will be classified (one mean score per author and window).
        target: Desired opposes / neutral / supports shares.

    Raises:
        ValueError: If ``values`` is empty or ``target`` is not three
            non-negative shares with a positive sum.
    """
    if values.size == 0:
        raise ValueError("calibrate_thresholds needs at least one value")
    if any(share < 0 for share in target) or sum(target) <= 0:
        raise ValueError(f"target must be three non-negative shares, got {target!r}")
    total = float(sum(target))
    levels = [target[0] / total, (target[0] + target[1]) / total]
    cuts = np.quantile(np.asarray(values, dtype=np.float64), levels)
    return (float(cuts[0]), float(cuts[1]))


def snap_thresholds(
    thresholds: tuple[float, float], edges: NDArray[np.float64]
) -> tuple[float, float]:
    """Move both cut points to the nearest interior bin edges, keeping them distinct.

    A cut through the middle of a bin would make the three classes disagree with
    the histogram summed by class; on texasgun by about a point on average and
    twelve in the worst window, as large as the gaps between the models compared.

    Raises:
        ValueError: If there are fewer than three bins.
    """
    interior = edges[1:-1]
    if interior.size < 2:
        raise ValueError(f"need at least 3 bins to place two cut points, got {edges.size - 1}")
    lower = int(np.argmin(np.abs(interior - thresholds[0])))
    upper = int(np.argmin(np.abs(interior - thresholds[1])))
    if upper <= lower:  # an empty neutral class would make the split two-way
        lower = min(lower, interior.size - 2)
        upper = lower + 1
    return (float(interior[lower]), float(interior[upper]))


def bin_class_assignment(
    edges: NDArray[np.float64], thresholds: tuple[float, float]
) -> NDArray[np.int64]:
    """``(B,)`` the class of every bin (0 opposes, 1 neutral, 2 supports)."""
    centers = (edges[:-1] + edges[1:]) / 2.0
    lower, upper = thresholds
    return np.asarray(
        np.where(centers <= lower, 0, np.where(centers < upper, 1, 2)), dtype=np.int64
    )
