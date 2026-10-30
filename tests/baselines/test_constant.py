"""Tests for :mod:`beliefwm.baselines.constant`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.baselines.constant import ConstantBaseline
from beliefwm.population.series import PopulationSeries


def test_constant_predicts_the_pooled_training_targets(series: PopulationSeries) -> None:
    steps = series.steps()[:100]
    fitted = ConstantBaseline().fit(series, steps)
    pooled = series.counts[steps + 1].sum(axis=0) / series.counts[steps + 1].sum()
    test = series.steps()[100:110]
    assert fitted.predicted_shares(series, test) == pytest.approx(np.repeat([pooled], 10, axis=0))
    assert fitted.rollout(series, 150, 5) == pytest.approx(np.repeat([pooled], 5, axis=0))
    density = fitted.predicted_density(series, test)
    assert np.allclose(density, density[0]) and density[0].sum() == pytest.approx(1.0)
    assert fitted.rollout_density(series, 150, 5).shape == (5, 6)
    assert fitted.num_params == 3
    assert set(fitted.parameters()) == {"attractor", "concentration"}


def test_constant_needs_fitting_for_a_histogram(series: PopulationSeries) -> None:
    with pytest.raises(RuntimeError):
        ConstantBaseline().predicted_density(series, series.steps()[:2])
