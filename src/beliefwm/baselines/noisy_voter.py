"""The noisy voter: mean reversion toward an attractor, with free overdispersion.

Each window closes a fixed fraction ``rate`` of the gap between the composition
and a fixed attractor::

    s_{t+1} = (1 - rate) * s_t + rate * attractor

This is the mean-field drift of the noisy voter (Kirman) model. In that model the
herding term cancels out of the drift, so imitation shows up *only* as extra
variance: the fitted concentration says the windows scatter as if drawn from
``kappa`` independent opinions rather than from their active authors. Rate,
attractor and concentration are fitted jointly by maximum likelihood.

The histogram gets the same mechanism at bin level: one least-squares rate toward
the mean training histogram.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from beliefwm.baselines.base import Baseline
from beliefwm.baselines.constant import even_split, named
from beliefwm.baselines.likelihood import (
    MAX_CONCENTRATION,
    dirichlet_multinomial_logpmf,
    fit_concentration,
)
from beliefwm.baselines.simplex import EPSILON, inverse_softmax, softmax
from beliefwm.population.series import PopulationSeries

_MAX_ITERATIONS: Final = 8000


def _logit(value: float) -> float:
    clipped = min(max(value, 1e-6), 1.0 - 1e-6)
    return float(np.log(clipped / (1.0 - clipped)))


def _expit(value: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0))))


def least_squares_reversion(
    sources: NDArray[np.float64], targets: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64]]:
    """Least-squares rate and attractor of ``target = (1 - r) source + r attractor``.

    One univariate regression per class gives a rate each; their mean is the rate,
    and the attractor it implies is projected onto the simplex. This is the warm
    start of the likelihood fit.
    """
    rates: list[float] = []
    for index in range(sources.shape[1]):
        column = sources[:, index]
        variance = float(column.var())
        if variance <= 0:
            rates.append(1.0)
            continue
        slope = float(np.cov(column, targets[:, index], bias=True)[0, 1] / variance)
        rates.append(1.0 - slope)
    rate = float(np.clip(np.mean(rates), 1e-3, 1.0))
    attractor = (targets.mean(axis=0) - (1.0 - rate) * sources.mean(axis=0)) / rate
    attractor = np.clip(attractor, EPSILON, None)
    return rate, np.asarray(attractor / attractor.sum(), dtype=np.float64)


def bin_reversion(
    sources: NDArray[np.float64], targets: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64]]:
    """Least-squares rate in ``[0, 1]`` toward the mean target histogram, and that mean."""
    attractor = np.asarray(targets.mean(axis=0), dtype=np.float64)
    pull = attractor[None, :] - sources
    scale = float((pull * pull).sum())
    if scale <= 0:
        return 0.0, attractor
    return float(np.clip(((targets - sources) * pull).sum() / scale, 0.0, 1.0)), attractor


@dataclass(frozen=True, slots=True)
class NoisyVoterBaseline(Baseline):
    """Mean reversion with a free concentration.

    Attributes:
        rate: Fraction of the gap to the attractor closed per window.
        attractor: ``(3,)`` the stationary composition.
        dispersion: Fitted concentration.
        density_rate: The same rate for the histogram.
        density_attractor: ``(B,)`` the mean training histogram; ``None`` until fitted.
    """

    rate: float = 0.5
    attractor: NDArray[np.float64] = field(default_factory=even_split)
    dispersion: float = 1e3
    density_rate: float = 0.0
    density_attractor: NDArray[np.float64] | None = None

    @property
    def name(self) -> str:
        """``"noisy-voter"``."""
        return "noisy-voter"

    def fit(self, series: PopulationSeries, steps: NDArray[np.int64]) -> NoisyVoterBaseline:
        """Maximum likelihood (Nelder-Mead) from the least-squares warm start."""
        sources, targets = series.shares[steps], series.counts[steps + 1]
        rate, attractor = least_squares_reversion(sources, series.shares[steps + 1])
        warm = replace(self, rate=rate, attractor=attractor)

        def unpack(vector: NDArray[np.float64]) -> NoisyVoterBaseline:
            return replace(
                warm,
                rate=_expit(float(vector[0])),
                attractor=softmax(vector[1:3]),
                dispersion=float(np.exp(np.clip(vector[3], -20.0, np.log(MAX_CONCENTRATION)))),
            )

        def objective(vector: NDArray[np.float64]) -> float:
            candidate = unpack(vector)
            return -float(
                dirichlet_multinomial_logpmf(
                    targets, candidate.blend(sources), candidate.dispersion
                ).sum()
            )

        start = [
            _logit(rate),
            *inverse_softmax(attractor),
            np.log(max(fit_concentration(targets, warm.blend(sources)), 1.0)),
        ]
        result = minimize(
            objective,
            np.asarray(start, dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": _MAX_ITERATIONS, "fatol": 1e-8, "xatol": 1e-8},
        )
        density_rate, density_attractor = bin_reversion(
            series.density[steps], series.density[steps + 1]
        )
        return replace(
            unpack(np.asarray(result.x, dtype=np.float64)),
            density_rate=density_rate,
            density_attractor=density_attractor,
        )

    def blend(self, shares: NDArray[np.float64]) -> NDArray[np.float64]:
        """``(K, 3)`` compositions one reversion step later."""
        return np.asarray(
            (1.0 - self.rate) * shares + self.rate * self.attractor[None, :], dtype=np.float64
        )

    def advance(
        self, state: NDArray[np.float64], series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """One reversion step."""
        return self.blend(state)

    def predicted_density(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """One bin-level reversion step from each observed histogram."""
        return self._blend_density(series.density[steps])

    def rollout_density(
        self, series: PopulationSeries, start: int, horizon: int
    ) -> NDArray[np.float64]:
        """Bin-level reversion iterated from the origin histogram."""
        density = series.density[start][None, :]
        simulated = np.empty((horizon, density.shape[1]), dtype=np.float64)
        for offset in range(horizon):
            density = self._blend_density(density)
            simulated[offset] = density[0]
        return simulated

    def _blend_density(self, densities: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.density_attractor is None:
            raise RuntimeError("fit the noisy-voter baseline before forecasting a histogram")
        blended = (1.0 - self.density_rate) * densities + self.density_rate * (
            self.density_attractor[None, :]
        )
        blended = np.clip(blended, 0.0, None)
        return np.asarray(blended / blended.sum(axis=-1, keepdims=True), dtype=np.float64)

    @property
    def concentration(self) -> float:
        """Fitted concentration."""
        return self.dispersion

    @property
    def num_params(self) -> int:
        """Rate, two free attractor shares and the concentration."""
        return 4

    def parameters(self) -> dict[str, Any]:
        """Rate, attractor and concentration."""
        return {
            "reversion_rate": round(self.rate, 5),
            "attractor": named(self.attractor),
            "concentration": round(self.dispersion, 2),
        }
