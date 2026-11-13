from __future__ import annotations

import numpy as np
import pytest
import torch

from beliefwm.reactions.dynamics import (
    mobilisation_split,
    period_means,
    semivariogram,
    stationary_filter,
    variance_shares,
)
from beliefwm.reactions.scoring import knn_auc, knn_r2


def _crowd(
    periods: int, users: int, *, turnover: bool, shift: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed beliefs; either a different half speaks each period, or everyone shifts together."""
    rng = np.random.default_rng(seed)
    belief = np.where(np.arange(users) % 2 == 0, -1.0, 1.0)
    user, period, position = [], [], []
    for t in range(periods):
        share = 0.5 + (0.3 if t % 2 else -0.3) if turnover else 0.5
        speaks = np.where(belief > 0, rng.random(users) < share, rng.random(users) < 1 - share)
        for u in np.flatnonzero(speaks):
            user.append(u)
            period.append(t)
            position.append(belief[u] + (shift if t % 2 else 0.0))
    return np.array(user), np.array(period), np.array(position)


def test_period_means_average_per_user_and_period() -> None:
    means = period_means(
        np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1]), np.array([1.0, 3.0, 5.0, 7.0])
    )
    assert means.user.tolist() == [0, 0, 1]
    assert means.period.tolist() == [0, 1, 1]
    assert means.mean.tolist() == [2.0, 5.0, 7.0]
    assert means.count.tolist() == [2, 1, 1]


def test_turnover_of_fixed_people_is_all_selection() -> None:
    changes = mobilisation_split(period_means(*_crowd(8, 4000, turnover=True, shift=0.0)))
    selection, conversion = variance_shares(changes)
    assert all(change.conversion == pytest.approx(0.0, abs=1e-12) for change in changes)
    assert selection == pytest.approx(1.0)
    assert conversion == pytest.approx(0.0, abs=1e-12)
    assert max(abs(change.total) for change in changes) > 0.5


def test_a_common_shift_of_the_same_people_is_all_conversion() -> None:
    changes = mobilisation_split(period_means(*_crowd(8, 4000, turnover=False, shift=0.4)))
    selection, conversion = variance_shares(changes)
    assert conversion == pytest.approx(1.0, abs=0.05)
    assert selection == pytest.approx(0.0, abs=0.05)
    assert all(
        change.total == pytest.approx(change.conversion + change.selection) for change in changes
    )


def test_variance_shares_need_a_change() -> None:
    with pytest.raises(ValueError, match="no period change"):
        variance_shares([])


def test_semivariogram_is_flat_for_fixed_beliefs_and_grows_for_drifting_ones() -> None:
    rng = np.random.default_rng(0)
    users, periods = 600, 10
    user = np.repeat(np.arange(users), periods * 4)
    period = np.tile(np.repeat(np.arange(periods), 4), users)
    fixed = np.repeat(rng.standard_normal(users), periods * 4) + 0.5 * rng.standard_normal(
        user.size
    )
    walk = np.cumsum(0.3 * rng.standard_normal((users, periods)), axis=1)
    drifting = np.repeat(walk.reshape(-1), 4) + 0.5 * rng.standard_normal(user.size)
    flat = semivariogram(period_means(user, period, fixed), max_lag=6)
    rising = semivariogram(period_means(user, period, drifting), max_lag=6)
    assert [lag for lag, _, _ in flat] == [1, 2, 3, 4, 5, 6]
    assert flat[-1][2] == pytest.approx(flat[0][2], rel=0.15)
    assert flat[0][2] == pytest.approx(0.5**2 / 4, rel=0.15)  # the noise of a four-item mean
    assert rising[-1][2] > 3 * rising[0][2]


def test_stationary_filter_is_the_shrunk_running_mean() -> None:
    means = period_means(
        np.array([0, 0, 0, 1]), np.array([0, 1, 3, 2]), np.array([2.0, 4.0, 6.0, -1.0])
    )
    filtered, variance = stationary_filter(means, noise=1.0, prior_variance=1e9)
    assert filtered.tolist() == pytest.approx([2.0, 3.0, 4.0, -1.0], rel=1e-6)
    assert variance.tolist() == pytest.approx([1.0, 0.5, 1 / 3, 1.0], rel=1e-6)
    shrunk, _ = stationary_filter(means, noise=1.0, prior_variance=1.0)
    assert shrunk[0] == pytest.approx(1.0)  # half way between the prior mean 0 and the datum 2
    moving, _ = stationary_filter(means, noise=1.0, drift=100.0, prior_variance=1e9)
    assert moving.tolist() == pytest.approx(
        [2.0, 4.0, 6.0, -1.0], rel=0.02
    )  # follows the last datum


def test_knn_scores_read_labels_off_the_map() -> None:
    generator = torch.Generator().manual_seed(0)
    points = torch.randn(600, 2, generator=generator)
    assert knn_r2(points, points[:, 0] * 2.0) > 0.9
    assert knn_r2(points, torch.randn(600, generator=generator)) < 0.1
    assert knn_auc(points, points[:, 1] > 0) > 0.97
    with pytest.raises(ValueError, match="both groups"):
        knn_auc(points, torch.ones(600, dtype=torch.bool))
