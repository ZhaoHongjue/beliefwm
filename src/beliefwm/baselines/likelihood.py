"""How likely the observed class counts are under a predicted composition.

The authors of a window are ``u`` draws from the predicted composition. Independent
draws give the multinomial. The Dirichlet-multinomial adds one *concentration*
``kappa``: the window behaves as if drawn from ``kappa`` independent opinions
rather than ``u``, so a small ``kappa`` means windows scatter far more than
independent sampling allows. Both keep the multinomial coefficient, so their
log-likelihoods are on one scale.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

from beliefwm.baselines.simplex import EPSILON

# A concentration this large is numerically the multinomial.
MAX_CONCENTRATION: Final = 1e7
_GOLDEN: Final = (np.sqrt(5.0) - 1.0) / 2.0
_TOLERANCE: Final = 1e-4


def _normalised(shares: NDArray[np.float64]) -> NDArray[np.float64]:
    safe = np.clip(shares, EPSILON, None)
    return np.asarray(safe / safe.sum(axis=-1, keepdims=True), dtype=np.float64)


def _log_coefficient(counts: NDArray[np.int64]) -> NDArray[np.float64]:
    totals = counts.sum(axis=-1).astype(np.float64)
    return np.asarray(
        gammaln(totals + 1.0) - gammaln(counts.astype(np.float64) + 1.0).sum(axis=-1),
        dtype=np.float64,
    )


def multinomial_logpmf(
    counts: NDArray[np.int64], shares: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``(K,)`` log-probability of ``(K, C)`` counts under independent draws."""
    return np.asarray(
        _log_coefficient(counts) + (counts * np.log(_normalised(shares))).sum(axis=-1),
        dtype=np.float64,
    )


def dirichlet_multinomial_logpmf(
    counts: NDArray[np.int64], shares: NDArray[np.float64], concentration: float
) -> NDArray[np.float64]:
    """``(K,)`` log-probability of ``(K, C)`` counts with overdispersion.

    A concentration that is infinite or at least :data:`MAX_CONCENTRATION` is the
    multinomial.
    """
    if not np.isfinite(concentration) or concentration >= MAX_CONCENTRATION:
        return multinomial_logpmf(counts, shares)
    alpha = concentration * _normalised(shares)
    totals = counts.sum(axis=-1).astype(np.float64)
    body = (gammaln(counts + alpha) - gammaln(alpha)).sum(axis=-1)
    return np.asarray(
        _log_coefficient(counts) + gammaln(concentration) - gammaln(totals + concentration) + body,
        dtype=np.float64,
    )


def fit_concentration(counts: NDArray[np.int64], shares: NDArray[np.float64]) -> float:
    """The concentration maximising the Dirichlet-multinomial likelihood.

    A golden-section search on ``log kappa`` over ``[0, log MAX_CONCENTRATION]``;
    the likelihood is unimodal in this one parameter.

    Args:
        counts: ``(K, C)`` observed counts.
        shares: ``(K, C)`` predicted compositions.
    """
    lower, upper = 0.0, float(np.log(MAX_CONCENTRATION))
    left, right = upper - _GOLDEN * (upper - lower), lower + _GOLDEN * (upper - lower)

    def value(point: float) -> float:
        return float(dirichlet_multinomial_logpmf(counts, shares, float(np.exp(point))).sum())

    left_value, right_value = value(left), value(right)
    while upper - lower > _TOLERANCE:
        if left_value < right_value:
            lower, left, left_value = left, right, right_value
            right = lower + _GOLDEN * (upper - lower)
            right_value = value(right)
        else:
            upper, right, right_value = right, left, left_value
            left = upper - _GOLDEN * (upper - lower)
            left_value = value(left)
    return float(np.exp((lower + upper) / 2.0))
