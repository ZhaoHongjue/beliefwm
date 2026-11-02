"""Tests for :mod:`beliefwm.evaluation.transport`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.evaluation.readout import fit_ridge
from beliefwm.evaluation.transport import (
    StanceMap,
    TransportDensity,
    UserShift,
    cloud_density,
    fit_stance_map,
    select_transport,
    user_shift,
)

EDGES = np.linspace(-1.0, 1.0, 41 + 1)


def _identity_map() -> StanceMap:
    beliefs = np.linspace(-1, 1, 50)[:, None]
    return StanceMap(fit_ridge(beliefs, beliefs, (1e-9,)))


def test_cloud_density_bins_like_the_series() -> None:
    density = cloud_density(np.array([-1.0, -0.99, 0.0, 1.0, 5.0]), EDGES)
    assert density.sum() == pytest.approx(1.0)
    assert density[0] == pytest.approx(0.4)
    assert density[-1] == pytest.approx(0.4)
    assert cloud_density(np.zeros(0), EDGES) == pytest.approx(np.full(41, 1 / 41))


def test_stance_map_is_clipped() -> None:
    stance_map = _identity_map()
    assert stance_map(np.array([[0.5], [3.0]])) == pytest.approx([0.5, 1.0], abs=1e-6)


def test_stance_map_needs_users() -> None:
    assert fit_stance_map([np.zeros((3, 2))], [np.zeros(3)]) is None
    beliefs = [np.random.default_rng(0).normal(size=(30, 2))]
    assert fit_stance_map(beliefs, [beliefs[0][:, 0]]) is not None


def test_unscored_users_keep_their_mapped_stance() -> None:
    users = user_shift(
        _identity_map(), np.array([[0.2], [0.4]]), np.array([[0.3], [0.4]]), np.array([0.9, np.nan])
    )
    assert users.stance == pytest.approx([0.9, 0.4], abs=1e-6)
    assert users.shift == pytest.approx([0.1, 0.0], abs=1e-6)


def test_selection_finds_the_true_shift() -> None:
    rng = np.random.default_rng(0)
    stances = [rng.uniform(-0.8, 0.5, 200) for _ in range(40)]
    users = [UserShift(values, np.full(values.size, 0.3)) for values in stances]
    targets = np.stack([cloud_density(values + 0.3, EDGES) for values in stances])
    counts = (targets * 200).round().astype(np.int64)
    transport = select_transport(_identity_map(), users, targets, counts, EDGES)
    assert (transport.scale, transport.renewal) == (1.0, 0.0)


def test_scale_zero_is_the_observed_histogram_renewed() -> None:
    marginal = np.full(41, 1 / 41)
    transport = TransportDensity(_identity_map(), 0.0, 0.5, marginal)
    users = UserShift(np.array([0.0, 0.0]), np.array([0.7, 0.7]))
    expected = 0.5 * cloud_density(np.zeros(2), EDGES) + 0.5 * marginal
    assert transport.forecast(users, EDGES) == pytest.approx(expected)
    assert transport.forecast(users, EDGES, blend=0.0) == pytest.approx(
        cloud_density(np.zeros(2), EDGES)
    )
