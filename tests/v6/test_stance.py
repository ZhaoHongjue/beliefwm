from __future__ import annotations

import numpy as np

from beliefwm.v6.stance import BINS, filtered, histograms, mixture, stance_bins, wasserstein


def test_bins_cover_the_scale() -> None:
    assert stance_bins(np.array([-1.0, -0.95, 0.0, 0.999, 1.0])).tolist() == [0, 0, 10, 19, 19]


def test_wasserstein_is_the_distance_the_mass_moves() -> None:
    a, b = np.zeros(BINS), np.zeros(BINS)
    a[0], b[5] = 1.0, 1.0
    assert np.isclose(wasserstein(a, b), 5 * 2 / BINS)


def test_a_large_period_replaces_the_state_and_an_empty_one_lets_it_decay() -> None:
    rng = np.random.default_rng(0)
    usual = np.full((BINS, 2), 1 / BINS)
    counts = rng.random((3, BINS, 2)) * 1e6
    counts[1] = 0.0
    state = filtered(counts, usual, decay=0.5, pseudo=1.0)
    seen = counts[0] / counts[0].sum(0)
    assert np.allclose(state[0], seen, atol=1e-5)
    assert np.allclose(state[1], usual + 0.5 * (state[0] - usual))
    assert np.allclose(state.sum(axis=1), 1.0)


def test_the_mixture_of_the_true_parts_is_the_histogram() -> None:
    rng = np.random.default_rng(1)
    counts = rng.random((4, BINS, 3))
    size = counts.sum(axis=1)
    parts = counts / size[:, None]
    share = size / size.sum(axis=1, keepdims=True)
    mixed = mixture(parts, np.zeros((BINS, 3)), share, kept=1.0)
    assert np.allclose(mixed, histograms(counts))
