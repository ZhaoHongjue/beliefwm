"""The population series: one opinion composition and one stance histogram per window.

Posts are cut into fixed-width windows counted from the earliest post (or a given
origin). Inside a window each author's posts are averaged first, so every active
author is one observation however much they post. The author means then give

* ``counts`` / ``shares`` -- authors per class (opposes, neutral, supports);
* ``bin_counts`` / ``density`` -- a 41-bin histogram of stance on ``[-1, 1]``.

The class cut points sit on bin edges, so summing the histogram by class gives the
composition exactly: a three-class forecast and a histogram forecast are scored
against one common truth. Windows with fewer than 30 authors are dropped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.population.calibration import (
    CLASS_NAMES,
    bin_class_assignment,
    calibrate_thresholds,
    snap_thresholds,
)

logger = logging.getLogger(__name__)

DEFAULT_BINS: Final = 41
DEFAULT_MIN_USERS: Final = 30


@dataclass(frozen=True, slots=True)
class PopulationSeries:
    """The population's opinion, one row per retained window, oldest first.

    Attributes:
        starts: ``(K,)`` window starts, epoch seconds.
        window_seconds: Window width.
        posts: ``(K,)`` posts per window.
        users: ``(K,)`` distinct authors per window.
        mean: ``(K,)`` mean of the author means.
        variance: ``(K,)`` variance of the author means.
        counts: ``(K, 3)`` authors per class, in :data:`CLASS_NAMES` order.
        shares: ``(K, 3)`` class shares; rows sum to one.
        bin_counts: ``(K, B)`` authors per stance bin.
        edges: ``(B + 1,)`` bin edges spanning ``[-1, 1]``.
        thresholds: The two class cut points, on bin edges.
    """

    starts: NDArray[np.int64]
    window_seconds: int
    posts: NDArray[np.int64]
    users: NDArray[np.int64]
    mean: NDArray[np.float64]
    variance: NDArray[np.float64]
    counts: NDArray[np.int64]
    shares: NDArray[np.float64]
    bin_counts: NDArray[np.int64]
    edges: NDArray[np.float64]
    thresholds: tuple[float, float]

    @property
    def length(self) -> int:
        """Number of retained windows."""
        return int(self.starts.size)

    @property
    def density(self) -> NDArray[np.float64]:
        """``(K, B)`` the stance histogram normalised per window."""
        counts = self.bin_counts.astype(np.float64)
        return np.asarray(counts / counts.sum(axis=1, keepdims=True), dtype=np.float64)

    @property
    def bin_classes(self) -> NDArray[np.int64]:
        """``(B,)`` the class of every bin."""
        return bin_class_assignment(self.edges, self.thresholds)

    def collapse(self, density: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sum a ``(..., B)`` histogram onto the three classes, ``(..., 3)``."""
        classes = self.bin_classes
        return np.stack(
            [density[..., classes == index].sum(axis=-1) for index in range(len(CLASS_NAMES))],
            axis=-1,
        )

    def contiguous(self) -> NDArray[np.bool_]:
        """``(K - 1,)`` whether window ``t + 1`` directly follows window ``t``."""
        return np.asarray(np.diff(self.starts) == self.window_seconds, dtype=np.bool_)

    def steps(self) -> NDArray[np.int64]:
        """The source windows of every one-window transition (gaps are skipped)."""
        return np.flatnonzero(self.contiguous()).astype(np.int64)

    def summary(self) -> dict[str, Any]:
        """A JSON-serialisable description."""
        corpus = zip(CLASS_NAMES, self.counts.sum(axis=0) / self.counts.sum(), strict=True)
        return {
            "windows": self.length,
            "window_seconds": self.window_seconds,
            "posts": int(self.posts.sum()),
            "users": int(self.users.sum()),
            "median_users_per_window": int(np.median(self.users)),
            "steps": int(self.steps().size),
            "thresholds": [round(value, 4) for value in self.thresholds],
            "corpus_shares": {name: round(float(share), 4) for name, share in corpus},
        }


def user_window_means(
    window: NDArray[np.int64], users: NDArray[np.int64], scores: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """One mean score per (window, author) pair, sorted by window then author.

    Returns:
        The window of each pair and its mean score.
    """
    order = np.lexsort((users, window))
    sorted_windows, sorted_users = window[order], users[order]
    boundary = np.empty(order.size, dtype=np.bool_)
    boundary[0] = True
    boundary[1:] = (sorted_windows[1:] != sorted_windows[:-1]) | (
        sorted_users[1:] != sorted_users[:-1]
    )
    firsts = np.flatnonzero(boundary)
    sums = np.add.reduceat(scores[order], firsts)
    sizes = np.diff(np.append(firsts, order.size))
    return sorted_windows[firsts], sums / sizes


def build_series(
    times: NDArray[np.int64],
    users: NDArray[np.int64],
    scores: NDArray[np.floating[Any]],
    window_seconds: int,
    *,
    target_shares: tuple[float, float, float] | None = None,
    min_users: int = DEFAULT_MIN_USERS,
    bins: int = DEFAULT_BINS,
    origin: int | None = None,
) -> PopulationSeries:
    """Build the population series from per-post stance scores.

    Args:
        times: ``(N,)`` epoch seconds per post.
        users: ``(N,)`` author code per post.
        scores: ``(N,)`` stance per post, in ``[-1, 1]``.
        window_seconds: Window width.
        target_shares: Corpus class shares to match (from gold); ``None`` is an
            even three-way split.
        min_users: Drop windows with fewer authors.
        bins: Histogram bins on ``[-1, 1]``.
        origin: Start of the first window; defaults to the earliest post. Posts
            before it are dropped.

    Raises:
        ValueError: If the inputs differ in length, are empty, the width is not
            positive, or no window keeps ``min_users`` authors.
    """
    if not times.size == users.size == scores.size:
        raise ValueError("times, users and scores must cover the same posts")
    if times.size == 0 or window_seconds <= 0:
        raise ValueError("build_series needs posts and a positive window width")
    base = int(times.min()) if origin is None else origin
    inside = times >= base
    if not inside.all():
        logger.warning("Dropping %d posts before the window origin", int((~inside).sum()))
    window = ((times[inside] - base) // window_seconds).astype(np.int64)
    pair_window, pair_score = user_window_means(
        window, users[inside], np.asarray(scores, dtype=np.float64)[inside]
    )
    edges = np.linspace(-1.0, 1.0, bins + 1)
    requested = calibrate_thresholds(pair_score, target_shares or (1 / 3, 1 / 3, 1 / 3))
    thresholds = snap_thresholds(requested, edges)
    pair_bin = np.clip(np.digitize(pair_score, edges[1:-1]), 0, bins - 1)
    width = int(pair_window.max()) + 1
    users_per_window = np.bincount(pair_window, minlength=width)
    keep = np.flatnonzero(users_per_window >= min_users)
    if keep.size == 0:
        raise ValueError(f"no window reached min_users={min_users}")
    logger.info(
        "Built %d windows of %ds (%d dropped below %d users); cut points %s snapped to %s",
        keep.size,
        window_seconds,
        int(np.count_nonzero(users_per_window > 0)) - keep.size,
        min_users,
        requested,
        thresholds,
    )
    return _assemble(
        pair_window, pair_score, pair_bin, window, keep, edges, thresholds, base, window_seconds
    )


def _assemble(
    pair_window: NDArray[np.int64],
    pair_score: NDArray[np.float64],
    pair_bin: NDArray[np.int64],
    window: NDArray[np.int64],
    keep: NDArray[np.int64],
    edges: NDArray[np.float64],
    thresholds: tuple[float, float],
    base: int,
    window_seconds: int,
) -> PopulationSeries:
    width = int(pair_window.max()) + 1
    users = np.bincount(pair_window, minlength=width)
    safe = np.maximum(users, 1)
    means = np.bincount(pair_window, weights=pair_score, minlength=width) / safe
    squares = np.bincount(pair_window, weights=pair_score**2, minlength=width) / safe
    bin_counts = np.stack(
        [np.bincount(pair_window[pair_bin == b], minlength=width) for b in range(edges.size - 1)],
        axis=1,
    )[keep].astype(np.int64)
    classes = bin_class_assignment(edges, thresholds)[pair_bin]
    counts = np.stack(
        [np.bincount(pair_window[classes == c], minlength=width) for c in range(len(CLASS_NAMES))],
        axis=1,
    )[keep].astype(np.int64)
    return PopulationSeries(
        starts=(base + keep * window_seconds).astype(np.int64),
        window_seconds=window_seconds,
        posts=np.bincount(window, minlength=width)[keep].astype(np.int64),
        users=users[keep].astype(np.int64),
        mean=means[keep],
        variance=np.maximum(squares - means**2, 0.0)[keep],
        counts=counts,
        shares=counts / counts.sum(axis=1, keepdims=True),
        bin_counts=bin_counts,
        edges=edges,
        thresholds=thresholds,
    )
