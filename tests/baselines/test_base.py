"""Tests for :mod:`beliefwm.baselines.base`."""

from __future__ import annotations

import numpy as np

from beliefwm.baselines.persistence import PersistenceBaseline
from beliefwm.population.series import PopulationSeries


def test_log_likelihoods_follow_the_steps(series: PopulationSeries) -> None:
    fitted = PersistenceBaseline().fit(series, series.steps()[:100])
    assert fitted.log_likelihoods(series, series.steps()[100:104]).shape == (4,)
    assert fitted.log_likelihoods(series, np.zeros(0, dtype=np.int64)).size == 0
