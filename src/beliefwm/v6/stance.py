"""The LLM stance of a crowd, forecast from the composition forecast: a readout on top of the model.

A crowd's stance is the histogram of its speakers' LLM stance scores over
``[-1, 1]``. It is exactly a mixture over the prototypes,

    H_t(b) = sum_k q_t(k) * f_t(k, b)

of who speaks (``q``, the composition among the scored speakers) and how each
prototype's speakers speak (``f``). The forecast keeps a state of ``f`` for
every prototype, filtered like the composition (a window is trusted by its
number of speakers and the state decays toward the prototype's usual
histogram), and mixes the states by the composition the model forecasts. The
stance scores enter here only: the encoder, the prototypes and the predictor
never see them.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

BINS = 20
DECAYS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0)
PSEUDO_COUNTS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)


def stance_bins(stance: Array) -> NDArray[np.int64]:
    """The bin of every stance score in ``[-1, 1]``."""
    bins: NDArray[np.int64] = np.clip(np.floor((stance + 1) * BINS / 2), 0, BINS - 1).astype(
        np.int64
    )
    return bins


def wasserstein(goal: Array, predicted: Array) -> Array:
    """Wasserstein-1 distance of histograms over the last axis, in stance units."""
    out: Array = np.abs(np.cumsum(goal - predicted, axis=-1)).sum(axis=-1) * 2 / BINS
    return out


def mmd(goal: Array, predicted: Array, *, width: float = 0.25) -> Array:
    """Maximum mean discrepancy of histograms over the last axis (Gaussian kernel)."""
    centre = -1 + (np.arange(BINS) + 0.5) * 2 / BINS
    kernel = np.exp(-((centre[:, None] - centre[None]) ** 2) / (2 * width**2))
    gap = goal - predicted
    out: Array = np.sqrt(np.clip(np.einsum("...b,bc,...c->...", gap, kernel, gap), 0.0, None))
    return out


def mean_error(goal: Array, predicted: Array) -> Array:
    """Squared error of the mean stance of histograms over the last axis."""
    centre = -1 + (np.arange(BINS) + 0.5) * 2 / BINS
    out: Array = ((goal - predicted) @ centre) ** 2
    return out


METRICS = {"w1": wasserstein, "mmd": mmd, "mean": mean_error}


def histograms(counts: Array) -> Array:
    """``(T, B)`` stance histogram of every period from ``(T, B, K)`` counts."""
    total = counts.sum(axis=(1, 2))
    out: Array = counts.sum(axis=2) / np.maximum(total, 1e-9)[:, None]
    return out


def filtered(counts: Array, usual: Array, decay: float, pseudo: float) -> Array:
    """The stance state of every group after every period.

        prior_t = usual + decay * (state_{t-1} - usual)
        state_t = (1 - g_t) * prior_t + g_t * seen_t,   g_t = N_t / (N_t + pseudo)

    Args:
        counts: ``(T, B, G)`` speakers of every period by stance bin and group.
        usual: ``(B, G)`` the histogram each group's state decays toward.
        decay: Share of a deviation from the usual that survives one period.
        pseudo: Speakers a period needs to count as much as the state before it.

    Returns:
        ``(T, B, G)`` states; each is a histogram over the bins.
    """
    size = counts.sum(axis=1)
    seen = counts / np.maximum(size, 1e-9)[:, None]
    out = np.zeros_like(counts, dtype=np.float64)
    state = usual.astype(np.float64).copy()
    for step in range(counts.shape[0]):
        prior = usual + decay * (state - usual)
        gain = size[step] / (size[step] + pseudo)
        state = (1 - gain) * prior + gain * seen[step]
        out[step] = state
    return out


def mixture(state: Array, usual: Array, share: Array, kept: float) -> Array:
    """Forecast histograms: the states, decayed, mixed by the forecast shares.

    Args:
        state: ``(T, B, G)`` states at the forecast origins.
        usual: ``(B, G)`` usual histograms.
        share: ``(T, G)`` forecast share of every group at the target.
        kept: Share of a state's deviation that is left at the target.
    """
    out: Array = np.einsum("tbg,tg->tb", usual + kept * (state - usual), share)
    return out


def renewed(
    histogram: Array, usual: Array, goal: Array, rows: NDArray[np.int64], weight: Array
) -> Array:
    """The baseline: each source histogram blended toward the usual one.

    The blend (one share for all rows) is the one with the lowest weighted
    Wasserstein distance on ``rows``.

    Args:
        histogram: ``(R, B)`` source histograms.
        usual: ``(B,)`` the training histogram.
        goal: ``(R, B)`` what came.
        rows: Training rows.
        weight: ``(R,)`` weight of every row.
    """

    def error(share: float) -> float:
        blend = (1 - share) * histogram[rows] + share * usual
        return float(np.average(wasserstein(goal[rows], blend), weights=weight[rows]))

    best = min(np.linspace(0, 1, 21), key=error)
    out: Array = (1 - best) * histogram + best * usual
    return out
