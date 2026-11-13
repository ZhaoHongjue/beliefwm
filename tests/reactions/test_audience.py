from __future__ import annotations

import numpy as np
import pytest

from beliefwm.reactions.audience import (
    audience_mean,
    author_history,
    neighbour_readout,
    user_prior,
)


def test_user_prior_needs_enough_scored_items() -> None:
    user = np.array([0, 0, 0, 1, 1, 1])
    item = np.array([0, 1, 2, 0, 1, 3])
    score = np.array([1.0, 2.0, 3.0, np.nan])
    prior = user_prior(user, item, score, 3, min_scored=3)
    assert prior[0] == pytest.approx(2.0)
    assert np.isnan(prior[1])
    assert np.isnan(prior[2])


def test_audience_mean_averages_the_known_endorsers() -> None:
    user, item = np.array([0, 1, 2, 0]), np.array([0, 0, 0, 1])
    audience = audience_mean(user, item, np.array([1.0, 3.0, np.nan]), 2, min_users=2)
    assert audience[0] == pytest.approx(2.0)
    assert np.isnan(audience[1])


def test_neighbour_readout_follows_the_local_value() -> None:
    rng = np.random.default_rng(0)
    points = rng.standard_normal((2000, 2))
    predicted = neighbour_readout(points[:1500], points[:1500, 0], points[1500:], neighbours=10)
    assert np.corrcoef(predicted, points[1500:, 0])[0, 1] > 0.95


def test_author_history_uses_only_earlier_items() -> None:
    author = np.array([0, 0, 0, 1, -1])
    audience = np.array([1.0, 3.0, 100.0, 5.0, 2.0])
    earlier = np.array([True, True, False, False, True])
    history = author_history(author, audience, earlier)
    assert history[:3].tolist() == [2.0, 2.0, 2.0]
    assert np.isnan(history[3])
    assert np.isnan(history[4])
