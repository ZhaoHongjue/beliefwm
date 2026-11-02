"""The world model's histogram forecast: observed stances moved by the predicted drift.

Two pieces, both fitted on training windows only:

* a **stance map** -- a ridge from a user's belief vector to their mean stance score
  in that window (the very numbers the target histograms are built from);
* a **transport** -- each user of the source window keeps their observed stance and
  moves by the stance change the predictor's drift implies for their belief,
  shrunk by a factor ``scale``; the moved histogram is then blended toward the
  training histogram by ``renewal``. Both knobs are chosen on forward chains by
  histogram W1, ties going to the smaller value, so with ``scale = 0`` the
  forecast is the observed histogram, renewed -- persistence is the default
  whenever the drift buys nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.evaluation.metrics import binned_w1
from beliefwm.evaluation.readout import RIDGE_ALPHAS, RidgeReadout, fit_ridge, forward_chains
from beliefwm.evaluation.reversion import RENEWAL_RATES, renew

# Shrinkage of the drift's stance change: 0 is the observed histogram unmoved,
# 1 the full change. The map attenuates real motion (its inputs are noisy), so the
# useful factor may be small and the grid is fine near zero.
SHIFT_SCALES: Final = (0.0, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0)
_MIN_STANCE_ROWS: Final = 20


@dataclass(frozen=True, slots=True)
class StanceMap:
    """Belief vector to stance value, a ridge clipped to ``[-1, 1]``.

    Attributes:
        readout: The ridge, one output column.
    """

    readout: RidgeReadout

    def __call__(self, beliefs: NDArray[np.float64]) -> NDArray[np.float64]:
        """``(N,)`` stances of ``(N, d)`` beliefs."""
        raw = self.readout.coordinates(beliefs)[:, 0]
        return np.asarray(np.clip(raw, -1.0, 1.0), dtype=np.float64)


def fit_stance_map(
    beliefs: Sequence[NDArray[np.float64]], stances: Sequence[NDArray[np.float64]]
) -> StanceMap | None:
    """Fit the stance map on the users of some windows.

    Args:
        beliefs: Per window, ``(U, d)`` user beliefs.
        stances: Per window, ``(U,)`` the same users' mean stance (NaN when unscored).

    Returns:
        The map, or ``None`` with fewer than 20 scored users.
    """
    features = np.concatenate(
        [cloud[np.isfinite(values)] for cloud, values in zip(beliefs, stances, strict=True)]
    )
    if features.shape[0] < _MIN_STANCE_ROWS:
        return None
    targets = np.concatenate([values[np.isfinite(values)] for values in stances])
    return StanceMap(readout=fit_ridge(features, targets[:, None], RIDGE_ALPHAS))


def cloud_density(values: NDArray[np.float64], edges: NDArray[np.float64]) -> NDArray[np.float64]:
    """The normalised histogram of stance values, binned exactly as the series bins them."""
    bins = edges.size - 1
    clipped = np.clip(values, edges[0], edges[-1])
    index = np.clip(np.digitize(clipped, edges[1:-1]), 0, bins - 1)
    histogram = np.bincount(index, minlength=bins).astype(np.float64)
    total = float(histogram.sum())
    if total <= 0.0:
        return np.full(bins, 1.0 / bins, dtype=np.float64)
    return np.asarray(histogram / total, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class UserShift:
    """One window's users as the transport sees them.

    Attributes:
        stance: ``(U,)`` observed stance (the mapped one where a user is unscored).
        shift: ``(U,)`` mapped stance change the drift implies.
    """

    stance: NDArray[np.float64]
    shift: NDArray[np.float64]


def user_shift(
    stance_map: StanceMap,
    beliefs: NDArray[np.float64],
    moved: NDArray[np.float64],
    observed: NDArray[np.float64],
) -> UserShift:
    """Pair each user's observed stance with the stance change of their moved belief."""
    mapped = stance_map(beliefs)
    anchored = np.where(np.isfinite(observed), observed, mapped)
    return UserShift(stance=anchored, shift=stance_map(moved) - mapped)


@dataclass(frozen=True, slots=True)
class TransportDensity:
    """The fitted transport.

    Attributes:
        stance_map: Belief to stance.
        scale: Shrinkage of the stance change.
        renewal: Per-window blend toward ``marginal``.
        marginal: The training histogram.
    """

    stance_map: StanceMap
    scale: float
    renewal: float
    marginal: NDArray[np.float64]

    def forecast(
        self, users: UserShift, edges: NDArray[np.float64], *, blend: float | None = None
    ) -> NDArray[np.float64]:
        """One histogram: the users moved, then renewed (``blend`` overrides ``renewal``)."""
        values = np.clip(users.stance + self.scale * users.shift, -1.0, 1.0)
        rate = self.renewal if blend is None else blend
        return renew(cloud_density(values, edges), self.marginal, rate)


def select_transport(
    stance_map: StanceMap,
    users: Sequence[UserShift],
    targets: NDArray[np.float64],
    target_counts: NDArray[np.int64],
    edges: NDArray[np.float64],
) -> TransportDensity:
    """Choose ``scale`` and ``renewal`` together on forward chains.

    Args:
        stance_map: The fitted stance map.
        users: Per training transition, the source window's users.
        targets: ``(K, B)`` the observed histograms of the target windows.
        target_counts: ``(K, B)`` their author counts, pooled into the marginal.
        edges: Bin edges.
    """
    grid = [(scale, rate) for scale in SHIFT_SCALES for rate in RENEWAL_RATES]
    errors = dict.fromkeys(grid, 0.0)
    chains = forward_chains(len(users))
    for cut, stop in chains:
        pooled = target_counts[:cut].astype(np.float64).sum(axis=0)
        prefix = pooled / pooled.sum()
        for scale, rate in grid:
            candidate = TransportDensity(stance_map, scale, rate, prefix)
            predicted = np.stack([candidate.forecast(row, edges) for row in users[cut:stop]])
            errors[(scale, rate)] += float(binned_w1(predicted, targets[cut:stop], edges).sum())
    best = min(errors, key=lambda key: (errors[key], key)) if chains else (0.0, 0.0)
    pooled = target_counts.astype(np.float64).sum(axis=0)
    return TransportDensity(stance_map, best[0], best[1], pooled / pooled.sum())
