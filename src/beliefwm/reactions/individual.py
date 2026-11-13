"""Does a person's position next period need a model of movement?

A person's mean position in a period is their belief plus item noise, so even a
perfect predictor is left with ``noise / n`` of squared error on a period with
``n`` items. :func:`compare_predictors` reports each predictor's error above
that floor, on the periods after the ones its constants were fitted on:

* ``last period``: next period equals this period (everything is movement);
* ``stationary``: the running mean of all the person endorsed (nothing moves);
* ``drifting``: the Kalman filter with the drift fitted on the earlier periods;
* ``crowd pull``: the stationary estimate pulled toward the crowd's mean of the
  period, with the fitted strength (the DeGroot / Friedkin-Johnsen term);
* ``population mean``: one constant for everybody.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.reactions.dynamics import PeriodMeans, stationary_filter

DRIFTS: Final = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


@dataclass(frozen=True, slots=True)
class PredictorErrors:
    """Next-period squared error of each predictor, above the noise floor.

    Attributes:
        pairs: Number of scored (person, period) pairs.
        floor: Error a perfect predictor is left with.
        drift: Fitted drift variance per period of the drifting filter.
        pull: Fitted strength of the pull toward the crowd.
        errors: Predictor name to error above the floor.
    """

    pairs: int
    floor: float
    drift: float
    pull: float
    errors: dict[str, float]


def main_axis(items: NDArray[np.float64], users: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project item positions on the users' first principal axis, in user standard deviations.

    Args:
        items: (items, dim) positions on the map.
        users: (users, dim) positions of the users that define the axis.
    """
    centre = users.mean(axis=0)
    axis = np.linalg.svd(users - centre, full_matrices=False)[2][0]
    scale = float(((users - centre) @ axis).std())
    projected: NDArray[np.float64] = ((items - centre) @ axis) / scale
    return projected


def item_noise(
    user: NDArray[np.int64],
    period: NDArray[np.int64],
    position: NDArray[np.float64],
    means: PeriodMeans,
    *,
    min_items: int = 3,
) -> float:
    """Variance of one item's position around its user's mean of the same period.

    Args:
        user: User of every event.
        period: Period of every event.
        position: Position of the item of every event.
        means: ``period_means`` of the same events.
        min_items: Only user-periods with at least this many items are used.
    """
    span = int(means.period.max()) + 1
    row = np.searchsorted(means.user * span + means.period, user.astype(np.int64) * span + period)
    count = means.count[row]
    big = count >= min_items
    unbiased = count[big] / (count[big] - 1)
    return float((((position - means.mean[row])[big] ** 2) * unbiased).mean())


def _weighted(error: NDArray[np.float64], weight: NDArray[np.float64]) -> float:
    return float((weight * error).sum() / weight.sum())


def compare_predictors(
    means: PeriodMeans, *, noise: float, train_share: float = 0.6, min_items: int = 3
) -> PredictorErrors:
    """Score the predictors of a person's mean position in the next period.

    Args:
        means: Per-user, per-period mean positions (sorted by user, then period).
        noise: Variance of one item around the user's belief (see :func:`item_noise`).
        train_share: Share of the earliest pairs used to fit the drift and the pull.
        min_items: The next period must have at least this many items to be scored.

    Raises:
        ValueError: If no user is active in two consecutive periods.
    """
    span = int(means.period.max()) + 1
    key = means.user * span + means.period
    following = np.minimum(np.searchsorted(key, key + 1), key.size - 1)
    pair = (
        (means.user[following] == means.user)
        & (means.period[following] == means.period + 1)
        & (means.count[following] >= min_items)
    )
    if not pair.any():
        raise ValueError("no user is active in two consecutive periods")
    cut = int(np.quantile(means.period[pair], train_share))
    train, test = pair & (means.period < cut), pair & (means.period >= cut)
    target = means.mean[following]
    weight = means.count[following].astype(np.float64)

    def error(prediction: NDArray[np.float64], rows: NDArray[np.bool_]) -> float:
        return _weighted((prediction[rows] - target[rows]) ** 2, weight[rows])

    still = stationary_filter(means, noise=noise)[0]
    drift = min(
        DRIFTS, key=lambda q: error(stationary_filter(means, noise=noise, drift=q)[0], train)
    )
    crowd_sum = np.bincount(means.period, weights=means.mean, minlength=span)
    crowd = (crowd_sum / np.maximum(np.bincount(means.period, minlength=span), 1))[means.period]
    gap = crowd - still
    pull = float((weight * gap * (target - still))[train].sum() / (weight * gap**2)[train].sum())
    constant = np.full_like(target, _weighted(target[train], weight[train]))
    floor = _weighted(noise / weight[test], weight[test])
    predictions = {
        "last period": means.mean,
        "stationary": still,
        "drifting": stationary_filter(means, noise=noise, drift=drift)[0],
        "crowd pull": still + pull * gap,
        "population mean": constant,
    }
    errors = {name: error(value, test) - floor for name, value in predictions.items()}
    return PredictorErrors(int(test.sum()), floor, drift, pull, errors)
