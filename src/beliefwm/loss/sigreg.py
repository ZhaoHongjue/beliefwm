"""SIGReg: match the encoder's output distribution to an isotropic Gaussian.

The anti-collapse term of LeJEPA and LeVJEPA (Balestriero and LeCun). The
batch is projected onto random unit directions, and along each the empirical
characteristic function is compared with that of a standard Gaussian (the
Epps-Pulley statistic), the integral over frequencies taken by trapezoidal
quadrature. Unlike :mod:`.anticollapse` the target is dense and signed.
"""

from __future__ import annotations

import torch
from torch import Tensor

from beliefwm.loss.slicing import unit_directions


def sigreg(
    beliefs: Tensor,
    generator: torch.Generator,
    *,
    num_slices: int = 256,
    knots: int = 17,
    limit: float = 3.0,
) -> Tensor:
    """Epps-Pulley distance of every projection of the batch from a standard Gaussian.

    Args:
        beliefs: ``(N, d)`` batch.
        generator: CPU generator for the projection directions.
        num_slices: Random projection directions.
        knots: Quadrature points on ``[0, limit]`` (the integrand is even).
        limit: Largest frequency.

    Returns:
        The mean statistic over the directions, times ``N`` as in the LeJEPA
        reference code (so that it does not shrink with the batch).
    """
    count, dims = int(beliefs.shape[0]), int(beliefs.shape[1])
    directions = unit_directions(dims, num_slices, generator, beliefs.device)
    frequency = torch.linspace(0.0, limit, knots, device=beliefs.device, dtype=beliefs.dtype)
    step = limit / (knots - 1)
    gaussian = torch.exp(-0.5 * frequency**2)
    # trapezoid on [0, limit], doubled for the negative half, under the Gaussian window
    weight = torch.full_like(frequency, 2.0 * step)
    weight[0] = weight[-1] = step
    weight = weight * gaussian
    angle = (beliefs @ directions.T)[:, :, None] * frequency  # (N, M, T)
    gap = (angle.cos().mean(0) - gaussian) ** 2 + angle.sin().mean(0) ** 2
    out: Tensor = (gap @ weight).mean() * count
    return out
