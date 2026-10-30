"""Persistence: the next window looks exactly like this one.

A random walk with no drift. One step ahead it is the strongest simple baseline on
a slowly moving series; in a free run it freezes the origin window and pays for
every bit of later drift.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beliefwm.baselines.base import Baseline
from beliefwm.baselines.likelihood import fit_concentration
from beliefwm.population.series import PopulationSeries


@dataclass(frozen=True, slots=True)
class PersistenceBaseline(Baseline):
    """The source window's composition and histogram, carried forward.

    Attributes:
        dispersion: Fitted concentration, the only parameter.
    """

    dispersion: float = 1e3

    @property
    def name(self) -> str:
        """``"persistence"``."""
        return "persistence"

    def fit(self, series: PopulationSeries, steps: NDArray[np.int64]) -> PersistenceBaseline:
        """Fit the concentration; the forecast itself has no parameter."""
        return replace(
            self, dispersion=fit_concentration(series.counts[steps + 1], series.shares[steps])
        )

    def advance(
        self, state: NDArray[np.float64], series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """The composition unchanged."""
        return np.asarray(state, dtype=np.float64)

    def predicted_density(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """The source window's histogram."""
        return np.asarray(series.density[steps], dtype=np.float64)

    def rollout_density(
        self, series: PopulationSeries, start: int, horizon: int
    ) -> NDArray[np.float64]:
        """The origin histogram at every lead."""
        return np.repeat(series.density[start][None, :], horizon, axis=0)

    @property
    def concentration(self) -> float:
        """Fitted concentration."""
        return self.dispersion

    @property
    def num_params(self) -> int:
        """The concentration."""
        return 1

    def parameters(self) -> dict[str, Any]:
        """The concentration."""
        return {"concentration": round(self.dispersion, 2)}
