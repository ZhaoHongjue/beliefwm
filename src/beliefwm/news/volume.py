"""How many people post next window, and the gate that decides whether news may say.

The closed-form **volume head** is the participation equation on its own::

    log N_{t+1} - log N_t = k0 - a log N_t + h . c_{t+1} + g * surge_t

with ``c_{t+1}`` the target window's calendar phase (daily and weekly sine and
cosine) and ``surge_t`` the action's attention surge. Only the surge enters,
never the level: how much a topic is covered drifts with the story's phase,
while a jump in coverage against the previous window is what brings a crowd in.

The **news gate** keeps ``g`` only if it validates inside the training block:
blocked cross-validation (every contiguous fifth held out once) must find the
head with the surge better than the same head without it, *and* the fitted push
must be positive -- a surge of coverage brings people in; a negative push is a
fit to a few coincident quiet days. Blocks rather than a forward chain, because a
chain validates only the block's tail, which a quiet stretch can leave without
news to judge by. On a corpus where coverage does not move participation the
gate closes and the news can no longer hurt by overfitting.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.news.actions import SURGE

DAY: Final = 86400.0
WEEK: Final = 7 * DAY
CALENDAR_WIDTH: Final = 4
VOLUME_RIDGE: Final = 1e-3
GATE_BLOCKS: Final = 5
GATE_MIN_FIT: Final = 20


def calendar(starts: NDArray[np.int64]) -> NDArray[np.float64]:
    """``(K, 4)`` daily and weekly phase of each window start (sine, cosine)."""
    seconds = starts.astype(np.float64)
    day = 2 * np.pi * (seconds % DAY) / DAY
    week = 2 * np.pi * (seconds % WEEK) / WEEK
    return np.column_stack([np.sin(day), np.cos(day), np.sin(week), np.cos(week)])


@dataclass(frozen=True, slots=True)
class VolumeInputs:
    """What the volume of the transitions out of some source windows depends on.

    Attributes:
        log_users: ``(K,)`` log active users of the source windows.
        next_log_users: ``(K,)`` the same one window later.
        phase: ``(K, 4)`` calendar phase of the target windows.
        surge: ``(K,)`` the actions' attention surge (zero without news).
    """

    log_users: NDArray[np.float64]
    next_log_users: NDArray[np.float64]
    phase: NDArray[np.float64]
    surge: NDArray[np.float64]


def volume_inputs(
    users: NDArray[np.int64],
    starts: NDArray[np.int64],
    actions: NDArray[np.float32] | None,
    steps: NDArray[np.int64],
) -> VolumeInputs:
    """The volume inputs of the transitions out of ``steps``.

    Args:
        users: ``(K,)`` active users per window.
        starts: ``(K,)`` window starts, epoch seconds.
        actions: ``(K, 3)`` transition actions, or ``None`` for no news.
        steps: Source windows.
    """
    log_users = np.log(users.astype(np.float64))
    surge = (
        np.zeros(steps.size, dtype=np.float64)
        if actions is None
        else np.asarray(actions[steps, SURGE], dtype=np.float64)
    )
    return VolumeInputs(log_users[steps], log_users[steps + 1], calendar(starts[steps + 1]), surge)


@dataclass(frozen=True, slots=True)
class VolumeHead:
    """The closed-form volume equation.

    Attributes:
        coefficients: ``(k0, -a, h (4), g)``; ``g`` is the news's push.
    """

    coefficients: NDArray[np.float64]

    @property
    def news_open(self) -> bool:
        """Whether the news term survived (a closed gate sets ``g`` to exactly 0)."""
        return bool(self.coefficients[-1] != 0.0)

    def predict(
        self,
        log_users: NDArray[np.float64],
        phase: NDArray[np.float64],
        surge: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """``(K,)`` predicted next log users."""
        design = _design(log_users, phase, surge)
        return np.asarray(log_users + design @ self.coefficients, dtype=np.float64)


def _design(
    log_users: NDArray[np.float64], phase: NDArray[np.float64], surge: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.column_stack([np.ones(log_users.size), log_users, phase, surge])


def fit_volume_head(inputs: VolumeInputs, *, ridge: float = VOLUME_RIDGE) -> VolumeHead:
    """Ridge least squares of the log-volume change (intercept unpenalised)."""
    design = _design(inputs.log_users, inputs.phase, inputs.surge)
    penalty = ridge * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    change = inputs.next_log_users - inputs.log_users
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ change)
    return VolumeHead(np.asarray(coefficients, dtype=np.float64))


def _rows(
    inputs: VolumeInputs, rows: NDArray[np.bool_], surge: NDArray[np.float64]
) -> VolumeInputs:
    return VolumeInputs(
        inputs.log_users[rows], inputs.next_log_users[rows], inputs.phase[rows], surge[rows]
    )


def fit_gated_volume_head(inputs: VolumeInputs, *, ridge: float = VOLUME_RIDGE) -> VolumeHead:
    """The volume head, its news term kept only if it validates (see the module doc).

    A training block too short to validate keeps the news-free head.
    """
    silent = np.zeros_like(inputs.surge)
    quiet = VolumeInputs(inputs.log_users, inputs.next_log_users, inputs.phase, silent)
    count = inputs.log_users.size
    if count - count // GATE_BLOCKS < GATE_MIN_FIT:
        return fit_volume_head(quiet, ridge=ridge)
    errors = {"news": 0.0, "silent": 0.0}
    edges = np.linspace(0, count, GATE_BLOCKS + 1).astype(np.int64)
    for start, stop in itertools.pairwise(edges):
        held = np.zeros(count, dtype=bool)
        held[start:stop] = True
        for name, drive in (("news", inputs.surge), ("silent", silent)):
            head = fit_volume_head(_rows(inputs, ~held, drive), ridge=ridge)
            predicted = head.predict(inputs.log_users[held], inputs.phase[held], drive[held])
            errors[name] += float(((predicted - inputs.next_log_users[held]) ** 2).sum())
    full = fit_volume_head(inputs, ridge=ridge)
    if errors["news"] < errors["silent"] and full.coefficients[-1] > 0.0:
        return full
    return fit_volume_head(quiet, ridge=ridge)
