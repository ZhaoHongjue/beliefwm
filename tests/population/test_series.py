"""Tests for :mod:`beliefwm.population.series`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.population.series import build_series, user_window_means

HOUR = 3600


def test_user_window_means_average_each_author_once() -> None:
    window = np.array([1, 0, 0, 0], dtype=np.int64)
    users = np.array([5, 7, 5, 7], dtype=np.int64)
    scores = np.array([0.9, 0.2, -0.4, 0.6])
    pair_window, pair_score = user_window_means(window, users, scores)
    assert pair_window.tolist() == [0, 0, 1]
    assert pair_score.tolist() == pytest.approx([-0.4, 0.4, 0.9])


def _posts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Window 0: authors 1, 2, 3 (author 1 posts twice); window 1: authors 1, 4;
    # window 3: author 5 alone.
    times = np.array([0, 10, 20, 30, HOUR, HOUR + 5, 3 * HOUR], dtype=np.int64)
    users = np.array([1, 1, 2, 3, 1, 4, 5], dtype=np.int64)
    scores = np.array([-1.0, -0.6, 0.0, 0.9, 0.2, 0.8, -0.9])
    return times, users, scores


def test_series_counts_authors_per_window() -> None:
    series = build_series(*_posts(), HOUR, min_users=1, bins=4)
    assert series.starts.tolist() == [0, HOUR, 3 * HOUR]
    assert series.posts.tolist() == [4, 2, 1]
    assert series.users.tolist() == [3, 2, 1]
    assert series.mean[0] == pytest.approx((-0.8 + 0.0 + 0.9) / 3)
    assert series.bin_counts.sum(axis=1).tolist() == [3, 2, 1]
    assert series.steps().tolist() == [0]  # window 1 -> 3 skips the empty window 2


def test_classes_are_the_histogram_summed_by_class() -> None:
    series = build_series(*_posts(), HOUR, min_users=1, bins=8)
    assert np.allclose(series.collapse(series.density), series.shares)
    assert series.counts.sum(axis=1).tolist() == series.users.tolist()


def test_thin_windows_are_dropped() -> None:
    series = build_series(*_posts(), HOUR, min_users=2, bins=4)
    assert series.starts.tolist() == [0, HOUR]
    assert series.steps().tolist() == [0]


def test_target_shares_set_the_cut_points() -> None:
    rng = np.random.default_rng(0)
    scores = rng.uniform(-1.0, 1.0, 4000)
    times = np.zeros(4000, dtype=np.int64)
    users = np.arange(4000, dtype=np.int64)
    series = build_series(times, users, scores, HOUR, target_shares=(0.5, 0.25, 0.25))
    assert series.shares[0] == pytest.approx([0.5, 0.25, 0.25], abs=0.03)


def test_origin_drops_earlier_posts() -> None:
    series = build_series(*_posts(), HOUR, min_users=1, bins=4, origin=HOUR)
    assert series.starts.tolist() == [HOUR, 3 * HOUR]


@pytest.mark.parametrize(
    ("times", "users", "scores", "width"),
    [
        (np.zeros(2, np.int64), np.zeros(1, np.int64), np.zeros(2), HOUR),
        (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), HOUR),
        (np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1), 0),
    ],
)
def test_bad_inputs_are_rejected(
    times: np.ndarray, users: np.ndarray, scores: np.ndarray, width: int
) -> None:
    with pytest.raises(ValueError):
        build_series(times, users, scores, width)


def test_no_window_reaching_min_users_is_an_error() -> None:
    with pytest.raises(ValueError, match="min_users"):
        build_series(*_posts(), HOUR, min_users=10)


def test_summary_is_json_ready() -> None:
    summary = build_series(*_posts(), HOUR, min_users=1, bins=4).summary()
    assert summary["windows"] == 3
    assert summary["steps"] == 1
    assert sum(summary["corpus_shares"].values()) == pytest.approx(1.0, abs=1e-3)
