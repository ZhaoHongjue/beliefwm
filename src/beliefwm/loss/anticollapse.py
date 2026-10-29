"""The anti-collapse loss: match the encoder's output distribution to a fixed target.

A world model trained only to predict its own next state can win by encoding
every post the same way: a constant is perfectly predictable. Nothing here uses
a stop-gradient or a slowly-updated target network to prevent that. Instead,
following Rectified LpJEPA (Kuang et al.), the beliefs of all posts in a batch
are required to be distributed like a fixed, spread-out target -- a constant
encoder cannot match a spread target.

The target is the **Rectified Generalized Gaussian**: ``ReLU(X)`` with
``X ~ GN_p(mean_shift, sigma)``, its scale ``sigma`` chosen so the rectified
variable has unit variance. ``p = 1`` (Laplace) with ``mean_shift = 0`` makes
half of each coordinate exactly zero, the sparse non-negative code the encoder's
ReLU output can reach. The loss (RDMReg) is a sliced two-sample Wasserstein-2
distance: draw a fresh target sample the size of the batch, project both onto
shared random directions, sort along the batch, and average the squared gaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.special import gamma, gammainc, gammaincc
from scipy.stats import gennorm
from torch import Tensor

from beliefwm.loss.slicing import unit_directions


@dataclass(frozen=True, slots=True)
class TargetConfig:
    """The Rectified Generalized Gaussian target and how it is compared.

    Attributes:
        shape: The ``p`` of the generalized Gaussian; 1 is Laplace, 2 is Gaussian.
        mean_shift: Location before rectification; sets the share of exact zeros
            (0 gives one half, larger gives denser codes).
        num_slices: Random projection directions per evaluation.
    """

    shape: float = 1.0
    mean_shift: float = 0.0
    num_slices: int = 64


def sample_generalized_gaussian(
    size: tuple[int, ...], p: float, loc: float, scale: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Draws with density proportional to ``exp(-|x - loc|^p / (p scale^p))``.

    Laplace for ``p = 1``, Gaussian for ``p = 2``, a signed Gamma construction
    otherwise -- as in the paper's reference implementation.
    """
    if p == 1.0:
        return rng.laplace(loc=loc, scale=scale, size=size)
    if p == 2.0:
        return loc + scale * rng.standard_normal(size)
    sign = rng.integers(0, 2, size=size) * 2 - 1
    magnitudes = (p * rng.gamma(1.0 / p, 1.0, size=size)) ** (1.0 / p)
    return loc + scale * sign * magnitudes


def rectified_moments(p: float, mean_shift: float, sigma: float) -> tuple[float, float]:
    """Mean and variance of ``ReLU(X)``, ``X ~ GN_p(mean_shift, sigma)``, in closed form."""
    sign = float(np.sign(mean_shift))
    s1, s2, s3 = 1.0 / p, 2.0 / p, 3.0 / p
    t = abs(mean_shift) ** p / (p * sigma**p)
    g1 = float(gamma(s1))
    a = (g1 + sign * g1 * float(gammainc(s1, t))) / g1
    b = float(gamma(s2)) * float(gammaincc(s2, t)) / g1
    c = (float(gamma(s3)) + sign * float(gamma(s3)) * float(gammainc(s3, t))) / g1
    p1, p2 = p ** (1.0 / p), p ** (2.0 / p)
    mean = 0.5 * (mean_shift * a + p1 * sigma * b)
    second = 0.5 * (mean_shift**2 * a + 2 * mean_shift * p1 * sigma * b + p2 * sigma**2 * c)
    return mean, second - mean**2


@lru_cache(maxsize=32)
def unit_variance_scale(p: float, mean_shift: float) -> float:
    """The ``sigma`` at which ``ReLU(GN_p(mean_shift, sigma))`` has variance one.

    Found by bracketing and bisection on the closed-form variance.

    Raises:
        RuntimeError: If no bracketing interval is found.
    """

    def excess(sigma: float) -> float:
        return rectified_moments(p, mean_shift, sigma)[1] - 1.0

    low, high = 1e-8, 1.0
    value_low, value_high = excess(low), excess(high)
    for _ in range(200):
        if value_low * value_high <= 0:
            break
        high *= 2.0
        value_high = excess(high)
    if value_low * value_high > 0:
        raise RuntimeError(f"cannot bracket sigma for p={p}, mean_shift={mean_shift}")
    for _ in range(2000):
        middle = (low + high) / 2.0
        value_middle = excess(middle)
        if abs(value_middle) <= 1e-10:
            return middle
        if value_low * value_middle <= 0:
            high = middle
        else:
            low, value_low = middle, value_middle
    return (low + high) / 2.0


def expected_zero_fraction(p: float, mean_shift: float) -> float:
    """Share of exact zeros per coordinate under the target, for reports."""
    sigma = unit_variance_scale(p, mean_shift)
    # GN_p(mu, sigma) with density exp(-|x-mu|^p / (p sigma^p)) is scipy's
    # gennorm(beta=p) with scale sigma * p**(1/p).
    return float(gennorm.cdf(-mean_shift / (sigma * p ** (1.0 / p)), p))


def rdmreg(
    beliefs: Tensor,
    config: TargetConfig,
    generator: torch.Generator,
    rng: np.random.Generator,
) -> Tensor:
    """Sliced two-sample Wasserstein-2 distance from the beliefs to the target.

    Args:
        beliefs: ``(N, d)`` beliefs of every post in the batch.
        config: The target and the number of slices.
        generator: CPU generator for the projection directions.
        rng: Generator for the target sample (no gradient flows through it).

    Returns:
        The loss.
    """
    count, dims = int(beliefs.shape[0]), int(beliefs.shape[1])
    sigma = unit_variance_scale(config.shape, config.mean_shift)
    raw = sample_generalized_gaussian((count, dims), config.shape, config.mean_shift, sigma, rng)
    target = torch.as_tensor(np.maximum(raw, 0.0), dtype=beliefs.dtype, device=beliefs.device)
    directions = unit_directions(dims, config.num_slices, generator, beliefs.device)
    ordered = torch.sort(beliefs @ directions.T, dim=0).values
    ordered_target = torch.sort(target @ directions.T, dim=0).values
    return ((ordered - ordered_target) ** 2).mean()
