"""How beliefs move on the map: who speaks, who moved, and how to follow one person.

Three measurements, all on a scalar position per item (a coordinate of the map,
or any other score):

* :func:`mobilisation_split` cuts each period-to-period change of the active
  population's mean into *conversion* (the people active in both periods moved)
  and *selection* (the rest of the crowd differs from them, and the crowd
  changed). The two add up to the change exactly.
* :func:`semivariogram` compares one person with themselves ``k`` periods later.
  If its value does not grow with ``k``, people do not drift; its level at
  ``k = 1`` against the same-period split-half level tells movement from noise.
* :func:`stationary_filter` is the Kalman filter of a person whose belief is a
  random walk with drift ``q`` per period, seen through item noise. With
  ``q = 0`` it is the running mean of everything the person endorsed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class PeriodMeans:
    """Mean position of each user in each period they were active.

    Attributes:
        user: User of every row, sorted by user then period.
        period: Period of every row.
        mean: Mean position of the user's items in that period.
        count: Number of items behind the mean.
    """

    user: NDArray[np.int64]
    period: NDArray[np.int64]
    mean: NDArray[np.float64]
    count: NDArray[np.int64]


def period_means(
    user: NDArray[np.int64], period: NDArray[np.int64], position: NDArray[np.float64]
) -> PeriodMeans:
    """Average the events' positions per user and period.

    Args:
        user: User of every event.
        period: Period (a non-negative integer) of every event.
        position: Position of the item of every event.
    """
    span = int(period.max()) + 1
    key, inverse = np.unique(user.astype(np.int64) * span + period, return_inverse=True)
    count = np.bincount(inverse)
    mean = np.bincount(inverse, weights=position) / count
    return PeriodMeans(key // span, key % span, mean, count.astype(np.int64))


@dataclass(frozen=True, slots=True)
class PeriodChange:
    """One period-to-period change of the population mean, split in two.

    Attributes:
        period: The earlier period; the change is from it to the next one.
        users: Active users in the later period.
        stayers: Users active in both periods.
        total: Change of the mean over all active users.
        conversion: Change of the mean of the stayers.
        selection: ``total - conversion``: how the whole crowd differs from the
            stayers, after minus before.
    """

    period: int
    users: int
    stayers: int
    total: float
    conversion: float
    selection: float


def mobilisation_split(
    means: PeriodMeans, *, min_users: int = 300, min_stayers: int = 50
) -> list[PeriodChange]:
    """Split every change of the active population's mean position.

    Args:
        means: Per-user, per-period mean positions.
        min_users: Skip a pair of periods when either has fewer active users.
        min_stayers: Skip a pair with fewer users active in both.
    """
    changes: list[PeriodChange] = []
    for period in range(int(means.period.max())):
        before = np.flatnonzero(means.period == period)
        after = np.flatnonzero(means.period == period + 1)
        if min(before.size, after.size) < min_users:
            continue
        _, stay_before, stay_after = np.intersect1d(
            means.user[before], means.user[after], return_indices=True
        )
        if stay_before.size < min_stayers:
            continue
        total = float(means.mean[after].mean() - means.mean[before].mean())
        conversion = float(
            means.mean[after][stay_after].mean() - means.mean[before][stay_before].mean()
        )
        changes.append(
            PeriodChange(
                period,
                int(after.size),
                int(stay_before.size),
                total,
                conversion,
                total - conversion,
            )
        )
    return changes


def variance_shares(changes: list[PeriodChange]) -> tuple[float, float]:
    """Shares of the variance of the total change carried by selection and by conversion.

    Each share is the covariance of the part with the total over the variance of
    the total, about zero and weighted by the number of users; the two sum to one.

    Raises:
        ValueError: If ``changes`` is empty.
    """
    if not changes:
        raise ValueError("no period change to split")
    weight = np.array([change.users for change in changes], dtype=np.float64)
    total = np.array([change.total for change in changes])
    selection = np.array([change.selection for change in changes])
    conversion = np.array([change.conversion for change in changes])
    scale = float((weight * total * total).sum())
    return float((weight * total * selection).sum() / scale), float(
        (weight * total * conversion).sum() / scale
    )


def semivariogram(
    means: PeriodMeans, *, max_lag: int = 12, min_items: int = 4, min_pairs: int = 300
) -> list[tuple[int, int, float]]:
    """Half the mean squared difference of a user's position ``k`` periods apart.

    Args:
        means: Per-user, per-period mean positions.
        max_lag: Largest lag ``k``.
        min_items: Use only user-periods with at least this many items.
        min_pairs: Stop at the first lag with fewer pairs.

    Returns:
        ``(lag, pairs, semivariance)`` for every lag kept.
    """
    span = int(means.period.max()) + 1
    kept = means.count >= min_items
    key = means.user[kept] * span + means.period[kept]
    mean = means.mean[kept]
    period = means.period[kept]
    rows: list[tuple[int, int, float]] = []
    for lag in range(1, max_lag + 1):
        later = np.searchsorted(key, key + lag)
        later[later >= key.size] = 0
        paired = (key[later] == key + lag) & (period + lag < span)
        if int(paired.sum()) < min_pairs:
            break
        gap = mean[later][paired] - mean[paired]
        rows.append((lag, int(paired.sum()), float((gap**2).mean() / 2)))
    return rows


def stationary_filter(
    means: PeriodMeans, *, noise: float, drift: float = 0.0, prior_variance: float = 1.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Filtered position of every user after each period they were active.

    The user's belief starts at ``N(0, prior_variance)``, gains ``drift`` of
    variance per period, and a period's mean of ``n`` items is the belief plus
    noise of variance ``noise / n``.

    Args:
        means: Per-user, per-period mean positions (sorted by user, then period).
        noise: Variance of one item's position around the user's belief.
        drift: Variance the belief gains per period; 0 means it never moves.
        prior_variance: Variance of beliefs across users.

    Returns:
        The filtered mean and variance for every row of ``means``.
    """
    filtered = np.zeros_like(means.mean)
    variance = np.zeros_like(means.mean)
    belief, spread, last_user, last_period = 0.0, prior_variance, -1, 0
    for row in range(means.mean.size):
        user, period = int(means.user[row]), int(means.period[row])
        if user != last_user:
            belief, spread = 0.0, prior_variance
        else:
            spread += drift * (period - last_period)
        gain = spread / (spread + noise / float(means.count[row]))
        belief += gain * (float(means.mean[row]) - belief)
        spread *= 1.0 - gain
        filtered[row], variance[row] = belief, spread
        last_user, last_period = user, period
    return filtered, variance
