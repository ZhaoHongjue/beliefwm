"""What the evaluation needs from a forecaster.

Every classical baseline (:class:`~beliefwm.baselines.base.Baseline`) and every
world-model forecaster satisfies this protocol: fitted on training transitions,
it forecasts the next window's composition and histogram one step ahead and in a
free run, and scores the observed class counts.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from beliefwm.population.series import PopulationSeries


class Forecaster(Protocol):
    """A forecaster of the population series."""

    @property
    def name(self) -> str:
        """Short name in reports."""
        ...

    @property
    def num_params(self) -> int:
        """Free parameters, for AIC and BIC."""
        ...

    def fit(self, series: PopulationSeries, steps: NDArray[np.int64]) -> Forecaster:
        """A copy fitted on the transitions ``steps -> steps + 1``."""
        ...

    def parameters(self) -> dict[str, Any]:
        """The fitted parameters, JSON-serialisable."""
        ...

    def predicted_shares(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """``(K, 3)`` one-step compositions of the windows ``steps + 1``."""
        ...

    def predicted_density(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """``(K, B)`` one-step histograms of the windows ``steps + 1``."""
        ...

    def rollout(self, series: PopulationSeries, start: int, horizon: int) -> NDArray[np.float64]:
        """``(horizon, 3)`` free-run compositions of the windows after ``start``."""
        ...

    def rollout_density(
        self, series: PopulationSeries, start: int, horizon: int
    ) -> NDArray[np.float64]:
        """``(horizon, B)`` free-run histograms of the windows after ``start``."""
        ...

    def log_likelihoods(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """``(K,)`` log-likelihood of the class counts of the windows ``steps + 1``."""
        ...
