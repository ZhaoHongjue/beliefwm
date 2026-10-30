"""Tests for :mod:`beliefwm.baselines.persistence`."""

from __future__ import annotations

from beliefwm.baselines.persistence import PersistenceBaseline
from beliefwm.population.series import PopulationSeries


def test_persistence_carries_the_window_forward(series: PopulationSeries) -> None:
    fitted = PersistenceBaseline().fit(series, series.steps()[:100])
    test = series.steps()[100:110]
    assert fitted.predicted_shares(series, test).tolist() == series.shares[test].tolist()
    assert fitted.predicted_density(series, test).tolist() == series.density[test].tolist()
    assert fitted.rollout(series, 120, 3).tolist() == [series.shares[120].tolist()] * 3
    assert fitted.rollout_density(series, 120, 3).tolist() == [series.density[120].tolist()] * 3
    assert fitted.concentration != PersistenceBaseline().concentration
