"""Ridge readouts and the forward chains that choose their strength.

A readout maps feature rows (a crowd's pooled statistics, or one belief vector) to
coordinates: the additive log-ratio (ALR) coordinates of a composition, a change
of them, or a stance value. Features are standardised, the strength comes from a
fixed grid, and nothing is ever chosen on a test window:

* :func:`fit_ridge` picks the strength by leave-one-out generalised cross-validation
  on the rows it is given;
* :func:`fit_chained_ridge` scores every strength *and no correction at all* on
  :func:`forward_chains` -- fit on a prefix of the training rows, validate on the
  slice after it -- because share changes are autocorrelated in time and
  cross-validation under-shrinks on them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.baselines.simplex import inverse_softmax

# The strength grid. It reaches far enough that the choice never sits at the top
# edge: once the reversion base explains what is predictable, what is left is
# nearly noise and wants heavy shrinkage.
RIDGE_ALPHAS: Final = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
# Forward chains inside the training rows: validate on [f, f + step) after
# fitting on [0, f), for each starting fraction f.
CHAIN_STARTS: Final = (0.50, 0.625, 0.75)
CHAIN_STEP: Final = 0.125
_MIN_PREFIX: Final = 20
_MIN_VALIDATION: Final = 5
_EPSILON: Final = 1e-6
# A feature with a spread below this carries no signal; dividing by it would let
# tiny changes along it blow up through the readout.
_SCALE_FLOOR: Final = 1e-3


def alr(shares: NDArray[np.float64]) -> NDArray[np.float64]:
    """ALR coordinates of ``(K, 3)`` compositions (class 0 as reference), kept off the edge."""
    return inverse_softmax(np.clip(shares, _EPSILON, None))


def forward_chains(count: int) -> list[tuple[int, int]]:
    """The ``(cut, stop)`` chains over ``count`` time-ordered rows that are long enough.

    Each chain fits on rows ``[0, cut)`` and validates on ``[cut, stop)``; chains
    with fewer than 20 fitting or 5 validation rows are skipped.
    """
    chains = []
    for fraction in CHAIN_STARTS:
        cut = int(fraction * count)
        stop = int((fraction + CHAIN_STEP) * count)
        if cut >= _MIN_PREFIX and stop - cut >= _MIN_VALIDATION:
            chains.append((cut, stop))
    return chains


@dataclass(frozen=True, slots=True)
class RidgeReadout:
    """A linear map from standardised features to coordinates.

    Attributes:
        weights: ``(F, C)`` coefficients on the standardised features.
        bias: ``(C,)`` intercept.
        center: ``(F,)`` feature means of the fitting rows.
        scale: ``(F,)`` feature spreads (1 where a feature barely varies).
        alpha: The chosen strength; infinite for the no-correction readout.
    """

    weights: NDArray[np.float64]
    bias: NDArray[np.float64]
    center: NDArray[np.float64]
    scale: NDArray[np.float64]
    alpha: float

    def coordinates(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """``(K, C)`` output for ``(K, F)`` feature rows."""
        standardized = (features - self.center) / self.scale
        return np.asarray(standardized @ self.weights + self.bias, dtype=np.float64)

    @property
    def num_params(self) -> int:
        """Coefficients plus intercepts."""
        return int(self.weights.size + self.bias.size)


def fit_ridge(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
) -> RidgeReadout:
    """Closed-form ridge, the strength chosen by generalised cross-validation.

    Args:
        features: ``(K, F)`` feature rows.
        targets: ``(K, C)`` targets.
        alphas: The strength grid.
    """
    center = features.mean(axis=0)
    spread = features.std(axis=0)
    scale = np.where(spread > _SCALE_FLOOR, spread, 1.0)
    standardized = (features - center) / scale
    bias = targets.mean(axis=0)
    centered = targets - bias

    left, singular, right_t = np.linalg.svd(standardized, full_matrices=False)
    projected = left.T @ centered
    count = standardized.shape[0]
    best_alpha, best_score = alphas[0], float("inf")
    for alpha in alphas:
        shrink = singular**2 / (singular**2 + alpha)
        fitted = left @ (shrink[:, None] * projected)
        residual = float(((centered - fitted) ** 2).sum())
        freedom = float(shrink.sum())
        score = residual / max(count * (1.0 - freedom / count) ** 2, _EPSILON)
        if score < best_score:
            best_alpha, best_score = alpha, score
    coefficients = singular / (singular**2 + best_alpha)
    weights = right_t.T @ (coefficients[:, None] * projected)
    return RidgeReadout(weights=weights, bias=bias, center=center, scale=scale, alpha=best_alpha)


def zero_readout(features: NDArray[np.float64], outputs: int) -> RidgeReadout:
    """The readout that always says zero: no correction."""
    return RidgeReadout(
        weights=np.zeros((features.shape[1], outputs)),
        bias=np.zeros(outputs),
        center=features.mean(axis=0),
        scale=np.ones(features.shape[1]),
        alpha=float("inf"),
    )


def fit_chained_ridge(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
) -> RidgeReadout:
    """Ridge whose strength, or no correction at all, is chosen on forward chains.

    Args:
        features: ``(K, F)`` time-ordered training rows.
        targets: ``(K, C)`` targets, typically what a base forecast leaves unexplained.
        alphas: The strength grid.

    Returns:
        The readout refitted on every row at the winning strength, or
        :func:`zero_readout` when no correction validates (or no chain is long enough).
    """
    menu: list[float | None] = [*alphas, None]
    errors = dict.fromkeys(menu, 0.0)
    chains = forward_chains(features.shape[0])
    for cut, stop in chains:
        for alpha in alphas:
            readout = fit_ridge(features[:cut], targets[:cut], (alpha,))
            gap = readout.coordinates(features[cut:stop]) - targets[cut:stop]
            errors[alpha] += float((gap**2).sum())
        errors[None] += float((targets[cut:stop] ** 2).sum())
    best = min(errors, key=lambda key: errors[key]) if chains else None
    if best is None:
        return zero_readout(features, targets.shape[1])
    return fit_ridge(features, targets, (best,))
