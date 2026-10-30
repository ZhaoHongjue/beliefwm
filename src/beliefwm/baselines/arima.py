"""ARIMA(p, d, 0) on the log-ratio coordinates of the composition.

The standard time-series baseline. The composition is mapped off the simplex to two
log-ratio coordinates; each gets an autoregression of order ``p`` on the series,
differenced ``d`` times; forecasts are mapped back with softmax.

* The order is chosen on the training block by AIC over ``d`` in {0, 1} and ``p``
  in 1..3 (``p + d <= 3``), with least-squares coefficients and no moving-average
  term, so the fit is exact. Residuals are always measured on the undifferenced
  coordinates, which keeps the AIC comparable across ``d``.
* A step without ``p - 1 + d`` directly preceding windows (the series start, or
  right after a dropped window) falls back to persistence.
* The histogram is forecast by the same autoregression at the same order, one
  equation per log-ratio coordinate of the bins.
* A free run feeds its own forecasts back into the lags, so it never reads an
  observed window after the origin.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.baselines.base import Baseline
from beliefwm.baselines.likelihood import fit_concentration
from beliefwm.baselines.simplex import inverse_softmax, softmax
from beliefwm.population.series import PopulationSeries

# Added to every bin before a histogram's log-ratios, so empty bins stay finite.
DENSITY_PSEUDOCOUNT: Final = 1e-4

type Order = tuple[int, int]
type Coefficients = NDArray[np.float64]


def density_coordinates(density: NDArray[np.float64]) -> NDArray[np.float64]:
    """``(..., B - 1)`` log-ratio coordinates of ``(..., B)`` histograms."""
    padded = density + DENSITY_PSEUDOCOUNT
    padded = padded / padded.sum(axis=-1, keepdims=True)
    return np.asarray(np.log(padded[..., 1:] / padded[..., :1]), dtype=np.float64)


def lags_available(
    series: PopulationSeries, steps: NDArray[np.int64], depth: int
) -> NDArray[np.bool_]:
    """Whether each step has ``depth`` directly preceding windows."""
    available = np.ones(steps.size, dtype=np.bool_)
    for lag in range(1, depth + 1):
        previous = steps - lag
        spacing = series.starts[steps] - series.starts[np.clip(previous, 0, None)]
        available &= (previous >= 0) & (spacing == lag * series.window_seconds)
    return available


def _persistence_coefficients() -> Coefficients:
    """AR(1) with a unit coefficient and no intercept on both coordinates."""
    return np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)


def _design(
    coords: NDArray[np.float64], rows: NDArray[np.int64], order: Order, coord: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Least-squares design and target of one coordinate at ``order = (p, d)``."""
    p, d = order
    values = coords[:, coord]
    target = values[rows + 1] - (values[rows] if d else 0.0)
    columns = [np.ones(rows.size, dtype=np.float64)]
    for lag in range(p):
        columns.append(values[rows - lag] - (values[rows - lag - 1] if d else 0.0))
    return np.stack(columns, axis=1), np.asarray(target, dtype=np.float64)


def _fit_order(
    coords: NDArray[np.float64], rows: NDArray[np.int64], order: Order
) -> tuple[float, Coefficients]:
    """AIC and ``(2, p + 1)`` least-squares coefficients of one order."""
    coefficients = np.zeros((coords.shape[1], order[0] + 1), dtype=np.float64)
    aic = 0.0
    for coord in range(coords.shape[1]):
        design, target = _design(coords, rows, order, coord)
        coefficients[coord] = np.linalg.lstsq(design, target, rcond=None)[0]
        variance = max(float(np.mean((target - design @ coefficients[coord]) ** 2)), 1e-12)
        aic += rows.size * float(np.log(variance)) + 2.0 * (order[0] + 1)
    return aic, coefficients


def select_order(
    coords: NDArray[np.float64], rows: NDArray[np.int64], max_lag: int
) -> tuple[Order, Coefficients]:
    """The order with the lowest AIC and its coefficients."""
    best: tuple[float, Order, Coefficients] | None = None
    for d in (0, 1):
        for p in range(1, max_lag + 2 - d):
            aic, coefficients = _fit_order(coords, rows, (p, d))
            if best is None or aic < best[0]:
                best = (aic, (p, d), coefficients)
    if best is None:
        raise ValueError(f"max_lag must be at least 1, got {max_lag}")
    return best[1], best[2]


def _lag_blocks(
    current: NDArray[np.float64],
    coords: NDArray[np.float64],
    steps: NDArray[np.int64],
    order: Order,
) -> NDArray[np.float64]:
    """``(K, p, C)`` the regressors at each step, most recent first."""
    p, d = order
    history = [current]
    for lag in range(1, p + d):
        history.append(coords[np.clip(steps - lag, 0, None)])
    stacked = np.stack(history, axis=1)
    blocks = stacked if d == 0 else stacked[:, :-1] - stacked[:, 1:]
    return np.asarray(blocks[:, :p], dtype=np.float64)


def _origin_history(
    coords: NDArray[np.float64], series: PopulationSeries, start: int, depth: int
) -> list[NDArray[np.float64]]:
    """The origin's coordinates and up to ``depth`` directly preceding ones, oldest first."""
    history = [coords[start]]
    lag = 1
    while (
        lag <= depth
        and start - lag >= 0
        and series.starts[start] - series.starts[start - lag] == lag * series.window_seconds
    ):
        history.insert(0, coords[start - lag])
        lag += 1
    return history


def _free_run(
    history: list[NDArray[np.float64]],
    horizon: int,
    order: Order,
    predict: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """``(horizon, C + 1)`` shares of a run that feeds its forecasts back as lags."""
    p, d = order
    depth = p - 1 + d
    simulated = []
    for _ in range(horizon):
        recent = history[::-1]
        if len(recent) >= depth + 1:
            stacked = np.stack(recent[: depth + 1], axis=0)
            blocks = stacked if d == 0 else stacked[:-1] - stacked[1:]
            forecast = predict(blocks[:p])
            if d:
                forecast = recent[0] + forecast
        else:
            forecast = recent[0]
        history.append(forecast)
        simulated.append(softmax(forecast))
    return np.asarray(simulated, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ArimaBaseline(Baseline):
    """ARIMA(p, d, 0) on the composition's (and histogram's) log-ratio coordinates.

    Attributes:
        max_lag: Largest ``p + d`` tried.
        order: The selected ``(p, d)``.
        coefficients: ``(2, p + 1)`` intercept and lag weights per coordinate.
        density_coefficients: ``(B - 1, p + 1)`` the same for the histogram;
            ``None`` until fitted.
        dispersion: Fitted concentration.
    """

    max_lag: int = 3
    order: Order = (1, 0)
    coefficients: Coefficients = field(default_factory=_persistence_coefficients)
    density_coefficients: Coefficients | None = None
    dispersion: float = 1e3

    @property
    def name(self) -> str:
        """``"arima"``."""
        return "arima"

    def fit(self, series: PopulationSeries, steps: NDArray[np.int64]) -> ArimaBaseline:
        """Select the order by AIC, then fit the composition and histogram heads.

        With fewer than ``4 * (max_lag + 2)`` usable steps the composition stays
        persistence, and with too few for the histogram heads so does the histogram.
        """
        usable = steps[lags_available(series, steps, self.max_lag)]
        fitted = replace(self, order=(1, 0), coefficients=_persistence_coefficients())
        if usable.size >= 4 * (self.max_lag + 2):
            order, coefficients = select_order(inverse_softmax(series.shares), usable, self.max_lag)
            fitted = replace(fitted, order=order, coefficients=coefficients)
        coords = density_coordinates(series.density)
        heads = np.zeros((coords.shape[1], fitted.order[0] + 1), dtype=np.float64)
        if usable.size > 3 * (fitted.order[0] + 1):
            for coord in range(coords.shape[1]):
                design, target = _design(coords, usable, fitted.order, coord)
                heads[coord] = np.linalg.lstsq(design, target, rcond=None)[0]
        else:  # persistence, as for the composition
            heads[:, 1] = 1.0
        fitted = replace(fitted, density_coefficients=heads)
        predicted = fitted.predicted_shares(series, steps)
        return replace(fitted, dispersion=fit_concentration(series.counts[steps + 1], predicted))

    def advance(
        self, state: NDArray[np.float64], series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """One step from ``state`` and the observed windows before it."""
        current = inverse_softmax(np.asarray(state, dtype=np.float64))
        lags = _lag_blocks(current, inverse_softmax(series.shares), steps, self.order)
        forecast = np.empty_like(current)
        for coord in range(current.shape[1]):
            design = np.concatenate([np.ones((current.shape[0], 1)), lags[..., coord]], axis=1)
            forecast[:, coord] = design @ self.coefficients[coord]
        if self.order[1]:
            forecast = current + forecast
        return softmax(self._or_persistence(series, steps, forecast, current))

    def rollout(self, series: PopulationSeries, start: int, horizon: int) -> NDArray[np.float64]:
        """A free run on the model's own forecasts."""
        history = _origin_history(
            inverse_softmax(series.shares), series, start, sum(self.order) - 1
        )

        def predict(blocks: NDArray[np.float64]) -> NDArray[np.float64]:
            forecast = np.empty(blocks.shape[1], dtype=np.float64)
            for coord in range(blocks.shape[1]):
                design = np.concatenate(([1.0], blocks[:, coord]))
                forecast[coord] = float(self.coefficients[coord] @ design)
            return forecast

        return _free_run(history, horizon, self.order, predict)

    def predicted_density(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """The histogram autoregression one step from each observed window."""
        heads = self._heads()
        coords = density_coordinates(series.density)
        blocks = _lag_blocks(coords[steps], coords, steps, self.order)
        forecast = heads[:, 0][None, :] + sum(
            blocks[:, j] * heads[:, j + 1][None, :] for j in range(self.order[0])
        )
        if self.order[1]:
            forecast = coords[steps] + forecast
        return softmax(self._or_persistence(series, steps, forecast, coords[steps]))

    def rollout_density(
        self, series: PopulationSeries, start: int, horizon: int
    ) -> NDArray[np.float64]:
        """A free run of the histogram autoregression."""
        heads = self._heads()
        coords = density_coordinates(series.density)
        history = _origin_history(coords, series, start, sum(self.order) - 1)

        def predict(blocks: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(
                heads[:, 0] + sum(blocks[j] * heads[:, j + 1] for j in range(self.order[0])),
                dtype=np.float64,
            )

        return _free_run(history, horizon, self.order, predict)

    def _or_persistence(
        self,
        series: PopulationSeries,
        steps: NDArray[np.int64],
        forecast: NDArray[np.float64],
        current: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        available = lags_available(series, steps, sum(self.order) - 1)
        return np.asarray(np.where(available[:, None], forecast, current), dtype=np.float64)

    def _heads(self) -> Coefficients:
        if self.density_coefficients is None:
            raise RuntimeError("fit the ARIMA baseline before forecasting a histogram")
        return self.density_coefficients

    @property
    def concentration(self) -> float:
        """Fitted concentration."""
        return self.dispersion

    @property
    def num_params(self) -> int:
        """Intercept and ``p`` lag weights per coordinate, plus the concentration."""
        return 2 * (self.order[0] + 1) + 1

    def parameters(self) -> dict[str, Any]:
        """Order, coefficients and concentration."""
        return {
            "order": [self.order[0], self.order[1], 0],
            "coefficients": [[round(float(v), 4) for v in row] for row in self.coefficients],
            "concentration": round(self.dispersion, 2),
        }
