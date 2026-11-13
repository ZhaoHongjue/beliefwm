from __future__ import annotations

import numpy as np
import pytest

from beliefwm.reactions.dynamics import period_means
from beliefwm.reactions.individual import compare_predictors, item_noise, main_axis


def _people(
    *, drift: float, users: int = 400, periods: int = 20, items: int = 5, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Everyone endorses ``items`` items a period; beliefs are random walks with step ``drift``."""
    rng = np.random.default_rng(seed)
    belief = rng.standard_normal(users)
    user, period, position = [], [], []
    for t in range(periods):
        belief = belief + drift * rng.standard_normal(users)
        for _ in range(items):
            user.append(np.arange(users))
            period.append(np.full(users, t))
            position.append(belief + 0.5 * rng.standard_normal(users))
    return np.concatenate(user), np.concatenate(period), np.concatenate(position)


def test_main_axis_is_standardised_along_the_widest_direction() -> None:
    rng = np.random.default_rng(0)
    users = rng.standard_normal((500, 2)) * np.array([3.0, 0.1])
    projected = main_axis(users, users)
    assert projected.std() == pytest.approx(1.0)
    assert abs(np.corrcoef(projected, users[:, 0])[0, 1]) > 0.999


def test_item_noise_recovers_the_item_variance() -> None:
    user, period, position = _people(drift=0.0)
    means = period_means(user, period, position)
    assert item_noise(user, period, position, means) == pytest.approx(0.25, rel=0.05)


def test_fixed_beliefs_favour_the_stationary_predictor() -> None:
    user, period, position = _people(drift=0.0)
    means = period_means(user, period, position)
    result = compare_predictors(means, noise=0.25)
    assert result.errors["stationary"] < 0.3 * result.errors["last period"]
    assert result.errors["stationary"] < 0.02
    assert result.errors["population mean"] > 0.5
    assert abs(result.pull) < 0.1


def test_moving_beliefs_favour_the_drifting_predictor() -> None:
    user, period, position = _people(drift=0.4)
    means = period_means(user, period, position)
    result = compare_predictors(means, noise=0.25)
    assert result.drift == 0.1
    assert result.errors["drifting"] < 0.8 * result.errors["stationary"]


def test_a_user_is_never_paired_with_the_next_user() -> None:
    # user 0 is active in the last period and user 1 in period 0: not a consecutive pair
    means = period_means(np.array([0, 0, 0, 1, 1, 1]), np.array([2, 2, 2, 0, 0, 0]), np.arange(6.0))
    with pytest.raises(ValueError, match="consecutive"):
        compare_predictors(means, noise=1.0)
