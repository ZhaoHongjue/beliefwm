"""How far a forecast lies from the window that came.

All distances are per window:

* :func:`composition_w1` -- 1-D Wasserstein distance between three-class
  compositions, classes one unit apart: misplacing mass into the next class costs
  half as much as misplacing it across the scale. In class widths.
* :func:`binned_w1` -- the same at the 41-bin resolution, in stance units on
  ``[-1, 1]``.
* :func:`binned_mmd` -- maximum mean discrepancy between histograms under a
  Gaussian kernel on the stance axis: blind to sub-bandwidth jitter, saturating for
  mass far apart. A forecast does well on both only by matching the histogram at
  every scale.
* class MSE and net-stance MSE (supports minus opposes), for reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

# Kernel width of the MMD in stance units: about five bins on the 41-bin grid.
MMD_BANDWIDTH: Final = 0.25


def net_stance(shares: NDArray[np.float64]) -> NDArray[np.float64]:
    """Collapse ``(..., 3)`` compositions to supports minus opposes."""
    return np.asarray(shares[..., 2] - shares[..., 0], dtype=np.float64)


def composition_w1(
    predicted: NDArray[np.float64], observed: NDArray[np.float64]
) -> NDArray[np.float64]:
    """1-D Wasserstein distance between ``(..., C)`` ordered compositions.

    With classes at unit spacing this is the sum of the absolute gaps between the
    cumulative shares at the ``C - 1`` cut points.
    """
    gaps = np.cumsum(predicted - observed, axis=-1)[..., :-1]
    return np.asarray(np.abs(gaps).sum(axis=-1), dtype=np.float64)


def binned_w1(
    predicted: NDArray[np.float64], observed: NDArray[np.float64], edges: NDArray[np.float64]
) -> NDArray[np.float64]:
    """1-D Wasserstein distance between ``(..., B)`` histograms, mass at bin centres."""
    centers = (edges[:-1] + edges[1:]) / 2.0
    spacing = np.diff(centers)
    gaps = np.cumsum(predicted - observed, axis=-1)[..., :-1]
    return np.asarray((np.abs(gaps) * spacing).sum(axis=-1), dtype=np.float64)


def binned_mmd(
    predicted: NDArray[np.float64],
    observed: NDArray[np.float64],
    edges: NDArray[np.float64],
    *,
    bandwidth: float = MMD_BANDWIDTH,
) -> NDArray[np.float64]:
    """Gaussian-kernel MMD between ``(..., B)`` histograms, ``sqrt(d^T K d)``."""
    centers = (edges[:-1] + edges[1:]) / 2.0
    kernel = np.exp(-((centers[:, None] - centers[None, :]) ** 2) / (2.0 * bandwidth**2))
    difference = predicted - observed
    squared = np.einsum("...i,ij,...j->...", difference, kernel, difference)
    return np.asarray(np.sqrt(np.clip(squared, 0.0, None)), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class WindowErrors:
    """Per-window errors of a block of forecasts, each ``(K,)``.

    Attributes:
        class_w1: :func:`composition_w1` of the compositions.
        density_w1: :func:`binned_w1` of the histograms.
        density_mmd: :func:`binned_mmd` of the histograms.
        class_mse: Mean squared error over the three shares.
        net_mse: Squared error of the net stance.
    """

    class_w1: NDArray[np.float64]
    density_w1: NDArray[np.float64]
    density_mmd: NDArray[np.float64]
    class_mse: NDArray[np.float64]
    net_mse: NDArray[np.float64]


METRICS: Final = ("class_w1", "density_w1", "density_mmd", "class_mse", "net_mse")


def window_errors(
    shares: NDArray[np.float64],
    observed_shares: NDArray[np.float64],
    density: NDArray[np.float64],
    observed_density: NDArray[np.float64],
    edges: NDArray[np.float64],
) -> WindowErrors:
    """Every metric of ``K`` forecast windows against the windows that came.

    Args:
        shares: ``(K, 3)`` forecast compositions.
        observed_shares: ``(K, 3)`` observed compositions.
        density: ``(K, B)`` forecast histograms.
        observed_density: ``(K, B)`` observed histograms.
        edges: ``(B + 1,)`` bin edges.
    """
    net = (net_stance(shares) - net_stance(observed_shares)) ** 2
    return WindowErrors(
        class_w1=composition_w1(shares, observed_shares),
        density_w1=binned_w1(density, observed_density, edges),
        density_mmd=binned_mmd(density, observed_density, edges),
        class_mse=np.asarray(((shares - observed_shares) ** 2).mean(axis=1), dtype=np.float64),
        net_mse=np.asarray(net, dtype=np.float64),
    )
