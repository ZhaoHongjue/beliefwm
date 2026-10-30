"""The interface every baseline implements.

A baseline is fitted on a set of training transitions (source windows ``t``,
targets ``t + 1``) and then predicts, for any source window,

* the next window's composition (:meth:`Baseline.predicted_shares`) and stance
  histogram (:meth:`Baseline.predicted_density`), from the observed source window;
* a free run (:meth:`Baseline.rollout`, :meth:`Baseline.rollout_density`) that sees
  only the origin window and feeds each prediction back in as the next input;
* the log-likelihood of the observed class counts, with the baseline's fitted
  concentration (:meth:`Baseline.log_likelihoods`).

Baselines are frozen dataclasses: :meth:`Baseline.fit` returns a fitted copy.
"""

from __future__ import annotations

import abc
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from beliefwm.baselines.likelihood import dirichlet_multinomial_logpmf
from beliefwm.population.series import PopulationSeries


class Baseline(abc.ABC):
    """A one-window-ahead forecaster of the population composition."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Short name, e.g. ``"persistence"``."""

    @abc.abstractmethod
    def fit(self, series: PopulationSeries, steps: NDArray[np.int64]) -> Self:
        """A copy fitted on the transitions ``steps -> steps + 1``."""

    @abc.abstractmethod
    def advance(
        self, state: NDArray[np.float64], series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """Push compositions one window forward.

        Args:
            state: ``(K, 3)`` compositions at the source windows, observed for a
                one-step forecast and predicted during a free run.
            series: The series, for any lagged history.
            steps: ``(K,)`` source windows the states belong to.

        Returns:
            ``(K, 3)`` compositions one window later.
        """

    @abc.abstractmethod
    def predicted_density(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """``(K, B)`` the histogram of every window ``steps + 1``."""

    @abc.abstractmethod
    def rollout_density(
        self, series: PopulationSeries, start: int, horizon: int
    ) -> NDArray[np.float64]:
        """``(horizon, B)`` free-run histograms of windows ``start + 1`` onward."""

    @property
    @abc.abstractmethod
    def concentration(self) -> float:
        """The fitted Dirichlet-multinomial concentration."""

    @property
    @abc.abstractmethod
    def num_params(self) -> int:
        """Free parameters of the composition forecast (histogram heads excluded)."""

    @abc.abstractmethod
    def parameters(self) -> dict[str, Any]:
        """The fitted parameters, JSON-serialisable."""

    def predicted_shares(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """``(K, 3)`` the composition of every window ``steps + 1``."""
        return self.advance(series.shares[steps], series, steps)

    def rollout(self, series: PopulationSeries, start: int, horizon: int) -> NDArray[np.float64]:
        """``(horizon, 3)`` free-run compositions of windows ``start + 1`` onward."""
        state = series.shares[start][None, :]
        simulated = np.empty((horizon, state.shape[1]), dtype=np.float64)
        for offset in range(horizon):
            state = self.advance(state, series, np.asarray([start + offset], dtype=np.int64))
            simulated[offset] = state[0]
        return simulated

    def log_likelihoods(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """``(K,)`` log-likelihood of each window ``steps + 1``'s class counts."""
        if steps.size == 0:
            return np.zeros(0, dtype=np.float64)
        return dirichlet_multinomial_logpmf(
            series.counts[steps + 1], self.predicted_shares(series, steps), self.concentration
        )
