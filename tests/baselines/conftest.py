"""A synthetic population series that follows a known noisy-voter process."""

from __future__ import annotations

from typing import Final

import numpy as np
import pytest
from numpy.typing import NDArray

from beliefwm.population.series import PopulationSeries

HOUR: Final = 3600
RATE: Final = 0.3
ATTRACTOR: Final = np.array([0.5, 0.3, 0.2])
USERS: Final = 2000
# Six bins on [-1, 1]; cut points -1/3 and 1/3 give each class two bins.
EDGES: Final = np.linspace(-1.0, 1.0, 7)


def make_series(shares: NDArray[np.float64], seed: int = 0) -> PopulationSeries:
    """A series whose windows are ``USERS`` draws from ``shares``, one per hour."""
    rng = np.random.default_rng(seed)
    counts = np.stack([rng.multinomial(USERS, row) for row in shares]).astype(np.int64)
    halves = rng.binomial(counts, 0.6)
    bin_counts = np.stack([halves, counts - halves], axis=2).reshape(len(shares), 6)
    length = len(shares)
    return PopulationSeries(
        starts=np.arange(length, dtype=np.int64) * HOUR,
        window_seconds=HOUR,
        posts=np.full(length, USERS, dtype=np.int64),
        users=np.full(length, USERS, dtype=np.int64),
        mean=np.zeros(length),
        variance=np.zeros(length),
        counts=counts,
        shares=counts / counts.sum(axis=1, keepdims=True),
        bin_counts=bin_counts,
        edges=EDGES,
        thresholds=(-1 / 3, 1 / 3),
    )


def reverting_path(length: int, seed: int = 0) -> NDArray[np.float64]:
    """Compositions relaxing toward ``ATTRACTOR`` with overdispersed shocks."""
    rng = np.random.default_rng(seed)
    path = np.empty((length, 3))
    path[0] = (0.2, 0.3, 0.5)
    for step in range(1, length):
        drifted = (1 - RATE) * path[step - 1] + RATE * ATTRACTOR
        path[step] = rng.dirichlet(300 * drifted)
    return path


@pytest.fixture
def series() -> PopulationSeries:
    """200 hourly windows of a noisy-voter process."""
    return make_series(reverting_path(200))
