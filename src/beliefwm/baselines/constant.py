"""Constant: the population never moves; every window is the training average.

The floor any dynamics must beat. The composition is the training targets' pooled
class counts and the histogram their pooled bins, the same at every step and lead.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beliefwm.baselines.base import Baseline
from beliefwm.baselines.likelihood import fit_concentration
from beliefwm.population.calibration import CLASS_NAMES
from beliefwm.population.series import PopulationSeries


def even_split() -> NDArray[np.float64]:
    """An even three-way composition."""
    return np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))


def named(shares: NDArray[np.float64]) -> dict[str, float]:
    """A composition keyed by class name, rounded for reports."""
    return {name: round(float(value), 5) for name, value in zip(CLASS_NAMES, shares, strict=True)}


@dataclass(frozen=True, slots=True)
class ConstantBaseline(Baseline):
    """Always the training-period composition and histogram.

    Attributes:
        attractor: ``(3,)`` the composition predicted everywhere.
        density: ``(B,)`` the histogram predicted everywhere; ``None`` until fitted.
        dispersion: Fitted concentration.
    """

    attractor: NDArray[np.float64] = field(default_factory=even_split)
    density: NDArray[np.float64] | None = None
    dispersion: float = 1e3

    @property
    def name(self) -> str:
        """``"constant"``."""
        return "constant"

    def fit(self, series: PopulationSeries, steps: NDArray[np.int64]) -> ConstantBaseline:
        """Pool the training targets' class counts and bins."""
        targets = series.counts[steps + 1]
        attractor = targets.sum(axis=0) / targets.sum()
        bins = series.bin_counts[steps + 1].astype(np.float64)
        predicted = np.repeat(attractor[None, :], targets.shape[0], axis=0)
        return replace(
            self,
            attractor=attractor,
            density=np.asarray(bins.sum(axis=0) / bins.sum(), dtype=np.float64),
            dispersion=fit_concentration(targets, predicted),
        )

    def advance(
        self, state: NDArray[np.float64], series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """The attractor, whatever the current composition."""
        return np.repeat(self.attractor[None, :], state.shape[0], axis=0)

    def predicted_density(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """The training histogram for every step."""
        return np.repeat(self._density()[None, :], steps.size, axis=0)

    def rollout_density(
        self, series: PopulationSeries, start: int, horizon: int
    ) -> NDArray[np.float64]:
        """The training histogram at every lead."""
        return np.repeat(self._density()[None, :], horizon, axis=0)

    def _density(self) -> NDArray[np.float64]:
        if self.density is None:
            raise RuntimeError("fit the constant baseline before forecasting a histogram")
        return self.density

    @property
    def concentration(self) -> float:
        """Fitted concentration."""
        return self.dispersion

    @property
    def num_params(self) -> int:
        """Two free shares and the concentration."""
        return 3

    def parameters(self) -> dict[str, Any]:
        """Attractor and concentration."""
        return {"attractor": named(self.attractor), "concentration": round(self.dispersion, 2)}
