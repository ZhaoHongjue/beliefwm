"""Tests for :mod:`beliefwm.baselines.noisy_voter`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.baselines.noisy_voter import (
    NoisyVoterBaseline,
    bin_reversion,
    least_squares_reversion,
)
from beliefwm.population.series import PopulationSeries
from tests.baselines.conftest import ATTRACTOR, RATE, USERS


def test_rate_attractor_and_overdispersion_are_recovered(series: PopulationSeries) -> None:
    fitted = NoisyVoterBaseline().fit(series, series.steps())
    assert fitted.rate == pytest.approx(RATE, abs=0.08)
    assert fitted.attractor == pytest.approx(ATTRACTOR, abs=0.03)
    assert fitted.concentration < USERS  # windows scatter more than their authors allow
    assert fitted.num_params == 4
    assert set(fitted.parameters()) == {"reversion_rate", "attractor", "concentration"}


def test_least_squares_warm_start() -> None:
    sources = np.array([[0.2, 0.3, 0.5], [0.6, 0.2, 0.2], [0.4, 0.4, 0.2]])
    targets = 0.75 * sources + 0.25 * ATTRACTOR
    rate, attractor = least_squares_reversion(sources, targets)
    assert rate == pytest.approx(0.25)
    assert attractor == pytest.approx(ATTRACTOR)


def test_bin_reversion() -> None:
    sources = np.array([[1.0, 0.0], [0.0, 1.0]])
    rate, attractor = bin_reversion(sources, 0.6 * sources + 0.4 * 0.5)
    assert rate == pytest.approx(0.4)
    assert attractor.tolist() == [0.5, 0.5]
    assert bin_reversion(sources[:1], sources[:1])[0] == 0.0


def test_free_run_relaxes_to_the_attractor(series: PopulationSeries) -> None:
    fitted = NoisyVoterBaseline().fit(series, series.steps())
    run = fitted.rollout(series, 0, 60)
    assert run[-1] == pytest.approx(fitted.attractor, abs=1e-4)
    densities = fitted.rollout_density(series, 0, 60)
    assert densities.sum(axis=1) == pytest.approx(np.ones(60))
    test = series.steps()[:5]
    assert fitted.predicted_density(series, test).sum(axis=1) == pytest.approx(np.ones(5))


def test_unfitted_histogram_is_an_error(series: PopulationSeries) -> None:
    with pytest.raises(RuntimeError):
        NoisyVoterBaseline().predicted_density(series, series.steps()[:3])
