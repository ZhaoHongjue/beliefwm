"""Scoring who shows up: per-class counts, the quantity news acts on.

The composition forecasts of :mod:`.harness` are told how many people the next
window has and predict only how they split -- which hides the news, whose effect
is on how many people post. Here a forecast is an **unbalanced** state: the next
window's log active users and its composition, scored by the squared error of
``log(1 + n_c)`` for every class ``c`` (``n_c`` = users times share), pooled over
the same expanding folds as the composition scores.

Each forecaster runs in **arms**: ``none`` reads no news, ``reaction`` the real
news actions, ``placebo`` the same actions misaligned in time. ``reaction``
against ``none`` is what the news adds; ``placebo`` checks that it needs the
right days. In every fold of a news arm the gate of :mod:`beliefwm.news.volume`,
fitted on the training steps only, decides whether the news may act; when it
closes, the actions are replaced by their training mean -- for the world model
already **before training**, so the news cannot shape any weight.

* ``persistence`` -- next window's counts are this window's;
* ``volume-head`` -- the closed-form gated volume head times the reversion base's
  composition: news without a world model;
* ``belief-wm-v2`` -- the mass head's volume times the world model's composition.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

from beliefwm.evaluation.folds import DEFAULT_FOLDS, DEFAULT_TRAIN_FRACTION, fold_bounds
from beliefwm.evaluation.reversion import ReversionBaseline
from beliefwm.evaluation.world_model import TrainedModels, WorldModelForecaster, WorldModelRuns
from beliefwm.model.belief_wm_v2 import BeliefWMv2
from beliefwm.news.actions import quiet_actions, transition_actions
from beliefwm.news.volume import calendar, fit_gated_volume_head, volume_inputs
from beliefwm.news.windows import NewsWindows
from beliefwm.population.series import PopulationSeries

ARMS: Final = ("none", "reaction", "placebo")


@dataclass(frozen=True, slots=True)
class NewsArm:
    """One way of feeding the news.

    Attributes:
        name: ``none``, ``reaction`` or ``placebo``.
        actions: ``(K, 3)`` actions of every transition; ``None`` for no news.
        shift: The placebo's misalignment in windows (0 otherwise).
    """

    name: str
    actions: NDArray[np.float32] | None
    shift: int = 0


def news_arms(news: NewsWindows, names: tuple[str, ...], shift: int) -> list[NewsArm]:
    """The arms called ``names``; the placebo shifts the news by ``shift`` windows.

    Raises:
        ValueError: If a name is unknown or the placebo shift is 0.
    """
    arms: list[NewsArm] = []
    for name in names:
        if name == "none":
            arms.append(NewsArm(name, None))
        elif name == "reaction":
            arms.append(NewsArm(name, transition_actions(news)))
        elif name == "placebo":
            if shift == 0:
                raise ValueError("a placebo needs a nonzero shift")
            arms.append(NewsArm(name, transition_actions(news, shift=shift), shift))
        else:
            raise ValueError(f"unknown arm {name!r} (known: {ARMS})")
    return arms


@dataclass(frozen=True, slots=True)
class NewsGate:
    """The news gate of one arm, decided per set of training steps.

    Attributes:
        series: The population series.
        actions: The arm's actions; ``None`` for no news.
    """

    series: PopulationSeries = field(repr=False)
    actions: NDArray[np.float32] | None = field(repr=False)

    def is_open(self, steps: NDArray[np.int64]) -> bool:
        """Whether the news validates on the transitions out of ``steps``."""
        if self.actions is None:
            return False
        inputs = volume_inputs(self.series.users, self.series.starts, self.actions, steps)
        return fit_gated_volume_head(inputs).news_open

    def __call__(self, steps: NDArray[np.int64]) -> NDArray[np.float32] | None:
        """The actions a model trained on ``steps`` sees: real if open, else silenced."""
        if self.actions is None:
            return None
        return self.actions if self.is_open(steps) else quiet_actions(self.actions, steps)


@dataclass(frozen=True, slots=True)
class CountForecast:
    """A forecast of the unbalanced state of some windows.

    Attributes:
        log_users: ``(K,)`` predicted log active users.
        shares: ``(K, 3)`` predicted composition.
        news_open: Whether the fold's gate let the news act (``None`` without news).
    """

    log_users: NDArray[np.float64]
    shares: NDArray[np.float64]
    news_open: bool | None = None

    def log_counts(self) -> NDArray[np.float64]:
        """``(K, 3)`` ``log(1 + n_c)``, the scored quantity."""
        return np.asarray(np.log1p(np.exp(self.log_users)[:, None] * self.shares))


# Fits on training steps and forecasts the transitions out of test steps.
CountModel = Callable[[NDArray[np.int64], NDArray[np.int64]], CountForecast]


@dataclass(frozen=True, slots=True)
class FoldCounts:
    """One fold's held-out errors.

    Attributes:
        train_steps: Training transitions.
        log_count_mse: Mean squared error of ``log(1 + n_c)``.
        news_open: The gate's decision.
    """

    train_steps: int
    log_count_mse: float
    news_open: bool | None


@dataclass(frozen=True, slots=True)
class CountScore:
    """Held-out errors of one forecaster in one arm, pooled over the folds.

    Attributes:
        name: Forecaster name.
        arm: News arm.
        log_count_mse: Mean squared error of ``log(1 + n_c)`` over classes and windows.
        volume_mse: Mean squared error of the log active users.
        share_mse: Mean squared error of the composition.
        folds: Per-fold errors and gate decisions.
    """

    name: str
    arm: str
    log_count_mse: float
    volume_mse: float
    share_mse: float
    folds: list[FoldCounts]


def score_counts(
    name: str,
    arm: str,
    model: CountModel,
    series: PopulationSeries,
    *,
    folds: int = DEFAULT_FOLDS,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
) -> CountScore:
    """Fit ``model`` on every fold's training steps and score its test transitions."""
    steps = series.steps()
    counts, volumes, shares = [], [], []
    per_fold: list[FoldCounts] = []
    for train_end, test_end in fold_bounds(steps.size, folds, train_fraction):
        test = steps[train_end:test_end]
        forecast = model(steps[:train_end], test)
        observed = np.log1p(series.counts[test + 1].astype(np.float64))
        error = ((forecast.log_counts() - observed) ** 2).mean(axis=1)
        counts.append(error)
        log_users = np.log(series.users[test + 1].astype(np.float64))
        volumes.append((forecast.log_users - log_users) ** 2)
        shares.append(((forecast.shares - series.shares[test + 1]) ** 2).mean(axis=1))
        per_fold.append(FoldCounts(train_end, float(error.mean()), forecast.news_open))
    return CountScore(
        name=name,
        arm=arm,
        log_count_mse=float(np.concatenate(counts).mean()),
        volume_mse=float(np.concatenate(volumes).mean()),
        share_mse=float(np.concatenate(shares).mean()),
        folds=per_fold,
    )


def persistence_counts(
    series: PopulationSeries,
    *,
    folds: int = DEFAULT_FOLDS,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
) -> float:
    """Held-out log-count MSE of "next window's counts are this window's"."""
    steps = series.steps()
    first = fold_bounds(steps.size, folds, train_fraction)[0][0]
    test = steps[first:]
    gap = np.log1p(series.counts[test].astype(np.float64)) - np.log1p(
        series.counts[test + 1].astype(np.float64)
    )
    return float((gap**2).mean())


def volume_head_model(series: PopulationSeries, arm: NewsArm) -> CountModel:
    """The closed-form gated volume head times the reversion base's composition."""

    def forecast(train: NDArray[np.int64], test: NDArray[np.int64]) -> CountForecast:
        head = fit_gated_volume_head(volume_inputs(series.users, series.starts, arm.actions, train))
        inputs = volume_inputs(series.users, series.starts, arm.actions, test)
        shares = ReversionBaseline().fit(series, train).predicted_shares(series, test)
        return CountForecast(
            head.predict(inputs.log_users, inputs.phase, inputs.surge),
            shares,
            None if arm.actions is None else head.news_open,
        )

    return forecast


def mass_changes(
    model: BeliefWMv2,
    states: NDArray[np.float64],
    log_users: NDArray[np.float64],
    phase: NDArray[np.float64],
    actions: NDArray[np.float32] | None,
) -> NDArray[np.float64]:
    """``(K,)`` the mass head's predicted change of log active users."""
    device = next(model.parameters()).device
    with torch.no_grad():
        change = model.mass_change(
            torch.tensor(states, dtype=torch.float32, device=device),
            torch.tensor(log_users, dtype=torch.float32, device=device),
            torch.tensor(phase, dtype=torch.float32, device=device),
            None if actions is None else torch.from_numpy(actions).to(device),
        )
    return np.asarray(change.cpu().numpy(), dtype=np.float64)


def world_model_counts(runs: WorldModelRuns, source: TrainedModels, seed: int) -> CountModel:
    """BeliefWMv2's volume (mass head) times its composition (the BeliefWMv1 readout).

    The mass head reads the same actions the fold's model was trained on: the
    real ones if the gate opened, their training mean if it closed.
    """

    def forecast(train: NDArray[np.int64], test: NDArray[np.int64]) -> CountForecast:
        model = source.model_for(train)
        if not isinstance(model, BeliefWMv2):
            raise TypeError("the runs must train BeliefWMv2 models")
        series = runs.series
        shares = WorldModelForecaster(runs, seed).fit(series, train).predicted_shares(series, test)
        actions = source.actions_for(train)
        log_users = np.log(series.users[test].astype(np.float64))
        change = mass_changes(
            model,
            runs.encoded(train).states[test],
            log_users,
            calendar(series.starts[test + 1]),
            None if actions is None else actions[test],
        )
        is_open = None
        if source.actions is not None and isinstance(source.actions, NewsGate):
            is_open = source.actions.is_open(train)
        return CountForecast(log_users + change, shares, is_open)

    return forecast
