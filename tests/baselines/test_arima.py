"""Tests for :mod:`beliefwm.baselines.arima`."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from beliefwm.baselines.arima import ArimaBaseline, lags_available, select_order
from beliefwm.baselines.simplex import softmax
from beliefwm.population.series import PopulationSeries
from tests.baselines.conftest import HOUR, make_series


def _ar1_path(length: int, phi: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coords = np.zeros((length, 2))
    for step in range(1, length):
        coords[step] = phi * coords[step - 1] + rng.normal(0.0, 0.3, 2)
    return softmax(coords)


def test_ar1_is_selected_and_recovered() -> None:
    series = make_series(_ar1_path(400, 0.7))
    fitted = ArimaBaseline().fit(series, series.steps())
    assert fitted.order == (1, 0)
    assert fitted.coefficients[:, 1] == pytest.approx([0.7, 0.7], abs=0.1)
    assert fitted.num_params == 5
    assert fitted.parameters()["order"] == [1, 0, 0]


def test_select_order_prefers_differencing_for_a_random_walk() -> None:
    rng = np.random.default_rng(1)
    coords = np.cumsum(rng.normal(0.0, 0.3, (300, 2)), axis=0)
    order, _ = select_order(coords, np.arange(3, 298, dtype=np.int64), 3)
    assert order[1] == 1


def test_lags_stop_at_gaps(series: PopulationSeries) -> None:
    starts = series.starts.copy()
    starts[5:] += HOUR  # a dropped window between 4 and 5
    shifted = replace(series, starts=starts)
    steps = np.arange(4, 9, dtype=np.int64)
    assert lags_available(shifted, steps, 2).tolist() == [True, False, False, True, True]


def test_forecasts_are_compositions_and_histograms(series: PopulationSeries) -> None:
    fitted = ArimaBaseline().fit(series, series.steps()[:120])
    test = series.steps()[120:140]
    assert fitted.predicted_shares(series, test).sum(axis=1) == pytest.approx(np.ones(20))
    assert fitted.predicted_density(series, test).sum(axis=1) == pytest.approx(np.ones(20))
    assert fitted.rollout_density(series, 150, 6).shape == (6, 6)


def test_rollout_reads_nothing_after_the_origin(series: PopulationSeries) -> None:
    fitted = ArimaBaseline().fit(series, series.steps()[:120])
    future = series.shares.copy()
    future[151:] = future[151:][::-1]
    altered = replace(series, shares=future)
    assert fitted.rollout(altered, 150, 8) == pytest.approx(fitted.rollout(series, 150, 8))


def test_too_few_steps_fall_back_to_persistence(series: PopulationSeries) -> None:
    fitted = ArimaBaseline().fit(series, series.steps()[:6])
    test = series.steps()[10:15]
    assert fitted.predicted_shares(series, test) == pytest.approx(series.shares[test])
    assert fitted.predicted_density(series, test) == pytest.approx(series.density[test], abs=1e-3)


def test_unfitted_histogram_is_an_error(series: PopulationSeries) -> None:
    with pytest.raises(RuntimeError):
        ArimaBaseline().predicted_density(series, series.steps()[:3])
