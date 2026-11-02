"""Tests for :mod:`beliefwm.evaluation.reversion`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.evaluation.reversion import (
    ReversionBaseline,
    compounded,
    fit_renewal,
    fit_reversion_base,
    renew,
    target_marginal,
)
from beliefwm.population.series import PopulationSeries
from tests.baselines.conftest import ATTRACTOR, make_series, reverting_path


@pytest.fixture
def series() -> PopulationSeries:
    return make_series(reverting_path(200))


def test_base_relaxes_toward_the_attractor(series: PopulationSeries) -> None:
    base = fit_reversion_base(series, series.steps())
    assert base.kind in {"alr", "weighted", "field"}
    assert 0.1 < base.rate < 0.6
    far = np.array([[0.1, 0.1, 0.8]])
    moved = base.forecast(far, np.log([2000.0]))
    assert np.abs(moved - ATTRACTOR).sum() < np.abs(far - ATTRACTOR).sum()


def test_short_training_falls_back_to_alr(series: PopulationSeries) -> None:
    assert fit_reversion_base(series, series.steps()[:30]).kind == "alr"


def test_renewal_helpers(series: PopulationSeries) -> None:
    assert compounded(0.1, 2) == pytest.approx(0.19)
    marginal = target_marginal(series, series.steps())
    assert marginal.sum() == pytest.approx(1.0)
    assert renew(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.25).tolist() == [0.75, 0.25]
    assert fit_renewal(series, series.steps()[:30]) == 0.0


def test_baseline(series: PopulationSeries) -> None:
    fitted = ReversionBaseline().fit(series, series.steps()[:150])
    test = series.steps()[150:]
    assert fitted.predicted_shares(series, test).sum(axis=1) == pytest.approx(np.ones(test.size))
    assert fitted.predicted_density(series, test).sum(axis=1) == pytest.approx(np.ones(test.size))
    run = fitted.rollout(series, int(test[0]), 40)
    assert run[-1] == pytest.approx(ATTRACTOR, abs=0.05)
    assert fitted.rollout_density(series, int(test[0]), 40).shape == (40, 6)
    assert np.isfinite(fitted.log_likelihoods(series, test)).all()
    assert fitted.parameters()["member"] in {"alr", "weighted", "field"}


def test_unfitted_is_an_error(series: PopulationSeries) -> None:
    with pytest.raises(RuntimeError):
        ReversionBaseline().predicted_density(series, series.steps()[:2])
