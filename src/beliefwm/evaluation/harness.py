"""Fit every forecaster fold by fold and score it one step ahead and in free runs.

**One step**: each test window is forecast from the observed window before it.
This hands the forecaster the truth again at every window, which flatters
anything with inertia.

**Free run**: from each of up to 40 origins in the test block, the forecaster
sees the origin once and feeds its own forecasts back for up to 24 windows; a run
stops where the series has a gap. The error at lead ``h`` is the error of the
dynamics accumulated over ``h`` windows.

Each fold is fitted once and serves both. Pooled numbers average over every
scored window of every fold, so a fold weighs in proportion to its length; the
per-fold numbers are kept to show whether an advantage is steady. A last fit on
all steps gives the in-sample likelihood behind AIC and BIC.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from beliefwm.evaluation.folds import (
    DEFAULT_FOLDS,
    DEFAULT_MAX_ORIGINS,
    DEFAULT_TRAIN_FRACTION,
    contiguous_run,
    fold_bounds,
    rollout_origins,
)
from beliefwm.evaluation.forecaster import Forecaster
from beliefwm.evaluation.metrics import METRICS, WindowErrors, window_errors
from beliefwm.population.series import PopulationSeries

logger = logging.getLogger(__name__)

DEFAULT_HORIZON = 24


@dataclass(frozen=True, slots=True)
class OneStepScore:
    """One-step errors averaged over a set of test windows.

    Attributes:
        windows: Test windows scored.
        log_likelihood: Mean log-likelihood per window.
        class_w1: Mean composition W1.
        density_w1: Mean histogram W1.
        density_mmd: Mean histogram MMD.
        class_mse: Mean three-class squared error.
        net_mse: Mean net-stance squared error.
    """

    windows: int
    log_likelihood: float
    class_w1: float
    density_w1: float
    density_mmd: float
    class_mse: float
    net_mse: float


@dataclass(frozen=True, slots=True)
class RolloutScore:
    """Free-run errors by lead, averaged over origins.

    Attributes:
        origins: Free runs started.
        samples: ``(H,)`` runs that reached each lead (runs stop at gaps).
        class_w1: ``(H,)`` mean composition W1 at each lead; NaN where no run reached.
        density_w1: ``(H,)`` mean histogram W1.
        density_mmd: ``(H,)`` mean histogram MMD.
        class_mse: ``(H,)`` mean three-class squared error.
        net_mse: ``(H,)`` mean net-stance squared error.
    """

    origins: int
    samples: NDArray[np.int64]
    class_w1: NDArray[np.float64]
    density_w1: NDArray[np.float64]
    density_mmd: NDArray[np.float64]
    class_mse: NDArray[np.float64]
    net_mse: NDArray[np.float64]

    def mean(self, metric: str) -> float:
        """A metric averaged over the leads any run reached."""
        curve: NDArray[np.float64] = getattr(self, metric)
        return float(np.nanmean(curve)) if np.isfinite(curve).any() else float("nan")


@dataclass(frozen=True, slots=True)
class FoldScore:
    """One fold of one forecaster.

    Attributes:
        fold: Fold number, in time order.
        train_steps: Steps the fold was fitted on.
        one_step: One-step errors over the fold's test block.
        rollout: Free-run errors from the fold's origins.
    """

    fold: int
    train_steps: int
    one_step: OneStepScore
    rollout: RolloutScore


@dataclass(frozen=True, slots=True)
class ModelScore:
    """Everything the evaluation measured about one forecaster.

    Attributes:
        name: The forecaster's name.
        num_params: Free parameters of the fit on all steps.
        parameters: That fit's parameters.
        in_sample: Its total log-likelihood on its own training steps.
        aic: ``2 k - 2 in_sample``.
        bic: ``k log n - 2 in_sample``.
        one_step: One-step errors pooled over every fold.
        rollout: Free-run errors pooled over every fold.
        folds: The same, fold by fold.
    """

    name: str
    num_params: int
    parameters: dict[str, object]
    in_sample: float
    aic: float
    bic: float
    one_step: OneStepScore
    rollout: RolloutScore
    folds: tuple[FoldScore, ...]


@dataclass(slots=True)
class _RunSums:
    """Error sums and counts by lead, for one or several folds."""

    sums: dict[str, NDArray[np.float64]]
    seen: NDArray[np.int64]
    origins: int = 0

    @classmethod
    def empty(cls, horizon: int) -> _RunSums:
        return cls({name: np.zeros(horizon) for name in METRICS}, np.zeros(horizon, np.int64))

    def add(self, errors: WindowErrors) -> None:
        run = errors.class_w1.size
        for name in METRICS:
            self.sums[name][:run] += getattr(errors, name)
        self.seen[:run] += 1
        self.origins += 1

    def merge(self, other: _RunSums) -> None:
        for name in METRICS:
            self.sums[name] += other.sums[name]
        self.seen += other.seen
        self.origins += other.origins

    def score(self) -> RolloutScore:
        safe = np.where(self.seen > 0, self.seen, 1).astype(np.float64)
        curves = {name: np.where(self.seen > 0, self.sums[name] / safe, np.nan) for name in METRICS}
        return RolloutScore(origins=self.origins, samples=self.seen.copy(), **curves)


def _one_step_errors(
    fitted: Forecaster, series: PopulationSeries, test: NDArray[np.int64]
) -> tuple[NDArray[np.float64], WindowErrors]:
    errors = window_errors(
        fitted.predicted_shares(series, test),
        series.shares[test + 1],
        fitted.predicted_density(series, test),
        series.density[test + 1],
        series.edges,
    )
    return fitted.log_likelihoods(series, test), errors


def _one_step_score(blocks: Sequence[tuple[NDArray[np.float64], WindowErrors]]) -> OneStepScore:
    windows = sum(likelihood.size for likelihood, _ in blocks)
    total = sum(float(likelihood.sum()) for likelihood, _ in blocks)

    def pooled(name: str) -> float:
        values = np.concatenate([getattr(errors, name) for _, errors in blocks])
        return float(values.mean()) if values.size else float("nan")

    return OneStepScore(
        windows=windows,
        log_likelihood=total / windows if windows else float("nan"),
        class_w1=pooled("class_w1"),
        density_w1=pooled("density_w1"),
        density_mmd=pooled("density_mmd"),
        class_mse=pooled("class_mse"),
        net_mse=pooled("net_mse"),
    )


def _free_runs(
    fitted: Forecaster,
    series: PopulationSeries,
    steps: NDArray[np.int64],
    origins: NDArray[np.int64],
    horizon: int,
) -> _RunSums:
    sums = _RunSums.empty(horizon)
    for start in origins:
        run = contiguous_run(steps, int(start), horizon)
        window = slice(int(start) + 1, int(start) + 1 + run)
        sums.add(
            window_errors(
                fitted.rollout(series, int(start), run),
                series.shares[window],
                fitted.rollout_density(series, int(start), run),
                series.density[window],
                series.edges,
            )
        )
    return sums


def evaluate_model(
    model: Forecaster,
    series: PopulationSeries,
    *,
    folds: int = DEFAULT_FOLDS,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    horizon: int = DEFAULT_HORIZON,
    max_origins: int = DEFAULT_MAX_ORIGINS,
) -> ModelScore:
    """Fit ``model`` on every fold and score it.

    Args:
        model: An unfitted forecaster.
        series: The population series.
        folds: Number of test blocks.
        train_fraction: Fraction of the steps in the first training block.
        horizon: Longest free run, in windows.
        max_origins: Free runs per fold, at most.

    Raises:
        ValueError: If the series has too few steps or ``horizon`` is not positive.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be at least one window, got {horizon}")
    steps = series.steps()
    blocks: list[tuple[NDArray[np.float64], WindowErrors]] = []
    pooled_runs = _RunSums.empty(horizon)
    fold_scores: list[FoldScore] = []
    for index, (train_end, test_end) in enumerate(fold_bounds(steps.size, folds, train_fraction)):
        fitted = model.fit(series, steps[:train_end])
        block = _one_step_errors(fitted, series, steps[train_end:test_end])
        origins = rollout_origins(steps, train_end, test_end, max_origins)
        runs = _free_runs(fitted, series, steps, origins, horizon)
        blocks.append(block)
        pooled_runs.merge(runs)
        fold_scores.append(FoldScore(index, train_end, _one_step_score([block]), runs.score()))
    full = model.fit(series, steps)
    in_sample = float(full.log_likelihoods(series, steps).sum())
    penalty = float(full.num_params)
    score = ModelScore(
        name=full.name,
        num_params=full.num_params,
        parameters=full.parameters(),
        in_sample=in_sample,
        aic=2.0 * penalty - 2.0 * in_sample,
        bic=penalty * float(np.log(steps.size)) - 2.0 * in_sample,
        one_step=_one_step_score(blocks),
        rollout=pooled_runs.score(),
        folds=tuple(fold_scores),
    )
    logger.info(
        "%-16s class W1 %.4f  density W1 %.4f  MMD %.4f  LL %+.3f  | free run class W1 %.4f",
        score.name,
        score.one_step.class_w1,
        score.one_step.density_w1,
        score.one_step.density_mmd,
        score.one_step.log_likelihood,
        score.rollout.mean("class_w1"),
    )
    return score
