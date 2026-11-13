"""Forecast tomorrow's make-up of the active crowd.

Every user-day gets a class from an external score (the tercile of the mean
score of what the user endorsed that day), and a forecast is tomorrow's count
of each class. Scores follow the rest of the repository: squared error of
``log(1 + count)`` over classes (total), of the log total (volume), and of the
shares (composition).

* :func:`reversion_forecast`: the total follows a count equation (reversion to
  its level plus the weekday), the shares revert to their mean.
* :func:`cells_forecast`: each region of the map follows the count equation and
  today's users carry their region's predicted change.

Both are refitted on an expanding window every ``refit`` days.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

CLASSES: Final = 3
WEEK: Final = 7
Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class UserDays:
    """One row per user and day they were active.

    Attributes:
        user: User of every row.
        day: Day of every row.
        label: Class of the row (0..2), or -1 when no item of that day had a score.
        counts: (days, 3) number of user-days of each class.
    """

    user: NDArray[np.int64]
    day: NDArray[np.int64]
    label: NDArray[np.int64]
    counts: Array


def user_days(
    event_user: NDArray[np.int64],
    event_day: NDArray[np.int64],
    event_score: Array,
    *,
    cut_day: int,
) -> UserDays:
    """Class every user-day by the tercile of its mean score; terciles from days before the cut.

    Args:
        event_user: User of every endorsement.
        event_day: Day of every endorsement.
        event_score: Score of the endorsed item, NaN when it has none.
        cut_day: Days before it define the tercile thresholds.
    """
    num_days = int(event_day.max()) + 1
    key, inverse = np.unique(
        event_user.astype(np.int64) * num_days + event_day, return_inverse=True
    )
    scored = np.isfinite(event_score)
    count = np.bincount(inverse[scored], minlength=key.size)
    total = np.bincount(inverse[scored], weights=event_score[scored], minlength=key.size)
    mean = total / np.maximum(count, 1)
    user, day = key // num_days, key % num_days
    low, high = np.quantile(mean[(count > 0) & (day < cut_day)], [1 / 3, 2 / 3])
    label = np.where(count > 0, (mean > low).astype(np.int64) + (mean > high), -1)
    counts = np.zeros((num_days, CLASSES))
    np.add.at(counts, (day[label >= 0], label[label >= 0]), 1.0)
    return UserDays(user, day, label, counts)


def score_forecast(
    forecast: Array, counts: Array, test_days: NDArray[np.int64]
) -> dict[str, float]:
    """Errors of ``forecast[t]`` as a forecast of ``counts[t + 1]`` over the test days.

    Args:
        forecast: (days, classes) forecasts made on each day for the next.
        counts: (days, classes) actual counts.
        test_days: Days whose forecasts are scored.
    """
    made, actual = forecast[test_days], counts[test_days + 1]
    share = made / np.maximum(made.sum(axis=1, keepdims=True), 1e-9)
    actual_share = actual / np.maximum(actual.sum(axis=1, keepdims=True), 1e-9)
    return {
        "total": float(((np.log1p(made) - np.log1p(actual)) ** 2).mean()),
        "volume": float(((np.log1p(made.sum(axis=1)) - np.log1p(actual.sum(axis=1))) ** 2).mean()),
        "share": float(((share - actual_share) ** 2).mean()),
    }


def _weekdays(num_days: int) -> Array:
    return np.eye(WEEK)[np.arange(num_days + 1) % WEEK]


def count_equation(series: Array, *, first_test: int, refit: int = WEEK) -> Array:
    """Next-day forecast of every column: its log count reverts to its level, plus the weekdays.

    Args:
        series: (days, columns) counts.
        first_test: First day a forecast is made on; earlier rows stay zero.
        refit: The equation is refitted every this many days on all earlier days.
    """
    num_days, columns = series.shape
    level, weekday = np.log1p(series), _weekdays(num_days)
    forecast = np.zeros_like(series)

    def design(days: NDArray[np.int64], centre: Array) -> Array:
        own = np.broadcast_to(np.eye(columns)[None], (days.size, columns, columns))
        pull = (level[days] - centre)[..., None]
        both = np.concatenate([weekday[days], weekday[days + 1]], axis=1)[:, None, :]
        calendar = np.broadcast_to(both, (days.size, columns, 2 * WEEK))
        return np.concatenate([own, pull, calendar], axis=2).reshape(days.size * columns, -1)

    for start in range(first_test, num_days - 1, refit):
        centre = level[:start].mean(axis=0)
        past = np.arange(start - 1)
        x = design(past, centre)
        target = (level[past + 1] - level[past]).reshape(-1)
        weights = np.linalg.solve(x.T @ x + 1e-2 * np.eye(x.shape[1]), x.T @ target)
        days = np.arange(start, min(start + refit, num_days - 1))
        change = (design(days, centre) @ weights).reshape(days.size, columns)
        forecast[days] = np.clip(np.expm1(level[days] + change), 0.0, None)
    return forecast


def reversion_forecast(counts: Array, *, first_test: int, refit: int = WEEK) -> Array:
    """Total from the count equation; shares revert to their mean at the fitted rate.

    Args:
        counts: (days, classes) counts.
        first_test: First day a forecast is made on.
        refit: Refit interval in days.
    """
    total = count_equation(counts.sum(axis=1, keepdims=True), first_test=first_test, refit=refit)
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    forecast = np.zeros_like(counts)
    for start in range(first_test, counts.shape[0] - 1, refit):
        centre = share[:start].mean(axis=0)
        before, after = (share[: start - 1] - centre).ravel(), (share[1:start] - centre).ravel()
        rate = float(before @ after / (before @ before + 1e-9))
        days = np.arange(start, min(start + refit, counts.shape[0] - 1))
        expected = centre + rate * (share[days] - centre)
        forecast[days] = total[days] * expected / expected.sum(axis=1, keepdims=True)
    return forecast


def cells_forecast(
    rows: UserDays, cell: NDArray[np.int64], *, first_test: int, refit: int = WEEK
) -> Array:
    """Each cell follows the count equation; today's users carry their cell's predicted change.

    Args:
        rows: The user-days.
        cell: Cell of every user-day.
        first_test: First day a forecast is made on.
        refit: Refit interval in days.
    """
    num_days, num_cells = rows.counts.shape[0], int(cell.max()) + 1
    per_cell = np.zeros((num_days, num_cells))
    np.add.at(per_cell, (rows.day, cell), 1.0)
    following = count_equation(per_cell, first_test=first_test, refit=refit)
    growth = following / np.maximum(per_cell, 1e-9)
    labelled = rows.label >= 0
    forecast = np.zeros_like(rows.counts)
    np.add.at(
        forecast,
        (rows.day[labelled], rows.label[labelled]),
        growth[rows.day[labelled], cell[labelled]],
    )
    forecast[:first_test] = 0.0
    return forecast
