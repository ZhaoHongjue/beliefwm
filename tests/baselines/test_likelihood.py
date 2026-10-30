"""Tests for :mod:`beliefwm.baselines.likelihood`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multinomial

from beliefwm.baselines.likelihood import (
    MAX_CONCENTRATION,
    dirichlet_multinomial_logpmf,
    fit_concentration,
    multinomial_logpmf,
)

COUNTS = np.array([[5, 3, 2], [0, 4, 6]], dtype=np.int64)
SHARES = np.array([[0.5, 0.3, 0.2], [0.1, 0.4, 0.5]])


def test_multinomial_matches_scipy() -> None:
    expected = [
        float(multinomial.logpmf(row, row.sum(), p)) for row, p in zip(COUNTS, SHARES, strict=True)
    ]
    assert multinomial_logpmf(COUNTS, SHARES) == pytest.approx(expected)


def test_large_concentration_is_the_multinomial() -> None:
    assert dirichlet_multinomial_logpmf(COUNTS, SHARES, float("inf")).tolist() == (
        multinomial_logpmf(COUNTS, SHARES).tolist()
    )
    near = dirichlet_multinomial_logpmf(COUNTS, SHARES, MAX_CONCENTRATION / 10)
    assert near == pytest.approx(multinomial_logpmf(COUNTS, SHARES), abs=1e-4)


def test_dirichlet_multinomial_sums_to_one() -> None:
    every = np.array([[a, b, 4 - a - b] for a in range(5) for b in range(5 - a)], dtype=np.int64)
    shares = np.repeat([[0.2, 0.3, 0.5]], every.shape[0], axis=0)
    total = np.exp(dirichlet_multinomial_logpmf(every, shares, 3.0)).sum()
    assert total == pytest.approx(1.0)


def test_concentration_is_recovered() -> None:
    rng = np.random.default_rng(0)
    shares = np.repeat([[0.5, 0.3, 0.2]], 400, axis=0)
    counts = np.stack([rng.multinomial(1000, rng.dirichlet(50 * row)) for row in shares])
    assert fit_concentration(counts, shares) == pytest.approx(50, rel=0.15)
