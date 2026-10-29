"""The prediction loss: how far a predicted crowd is from the crowd that came.

The predictor turns this window's crowd into a weighted cloud of belief points
(:class:`~beliefwm.module.measure.Measure`); the next window's crowd is a cloud
of user points, each weighing the same. The loss is their squared **sliced
Wasserstein-2** distance: project both onto random unit directions and compare
the two clouds' quantile functions along each. No mean, variance or histogram of
the clouds enters the objective -- the whole distribution is compared.
"""

from __future__ import annotations

import torch
from torch import Tensor

from beliefwm.module.measure import Measure


def sliced_wasserstein(predicted: Measure, observed: Tensor, directions: Tensor) -> Tensor:
    """Exact squared sliced Wasserstein-2 distance between a weighted and a uniform cloud.

    In one dimension ``W2^2 = integral_0^1 (F^-1(u) - G^-1(u))^2 du``. Both
    quantile functions are step functions, so cutting ``[0, 1]`` at the union of
    the two clouds' cumulative-weight breakpoints makes the integral an exact sum:
    on each piece both quantiles are constant. This works for clouds of different
    sizes, with no binning.

    Computing it this way keeps the **weights differentiable**: they reach the
    loss through the lengths of the pieces, which move continuously with them.
    Evaluating on a fixed grid of levels would pass them only through
    ``searchsorted``, whose integer output carries no gradient, and the
    predictor's turnover fraction would silently never train.

    Args:
        predicted: The predicted crowd, ``N`` weighted points in ``d`` dimensions.
        observed: ``(M, d)`` the observed crowd's points, equally weighted.
        directions: ``(K, d)`` unit projection directions.

    Returns:
        The squared distance, averaged over directions.
    """
    values, weights = predicted.points, predicted.weights
    count, slices, size = values.shape[0], directions.shape[0], observed.shape[0]
    projected = values @ directions.T
    projected_observed = observed @ directions.T

    order = torch.argsort(projected, dim=0)
    ordered = torch.gather(projected, 0, order)
    cumulative = torch.cumsum(
        torch.gather(weights.unsqueeze(1).expand(count, slices), 0, order), dim=0
    )
    ordered_observed = torch.sort(projected_observed, dim=0).values
    levels = torch.arange(1, size + 1, device=values.device, dtype=values.dtype) / size
    cumulative_observed = levels.unsqueeze(1).expand(size, slices)

    # Every breakpoint of either quantile function, and the length of each piece.
    breaks = torch.sort(torch.cat([cumulative, cumulative_observed], dim=0), dim=0).values
    previous = torch.cat([breaks.new_zeros((1, slices)), breaks[:-1]], dim=0)
    lengths = (breaks - previous).clamp(min=0.0)

    # The quantile of each cloud on each piece.
    cuts = breaks.transpose(0, 1).contiguous()
    left = torch.searchsorted(cumulative.transpose(0, 1).contiguous(), cuts)
    right = torch.searchsorted(cumulative_observed.transpose(0, 1).contiguous(), cuts)
    quantiles = torch.gather(ordered.transpose(0, 1), 1, left.clamp(max=count - 1))
    quantiles_observed = torch.gather(
        ordered_observed.transpose(0, 1), 1, right.clamp(max=size - 1)
    )
    gaps = (quantiles - quantiles_observed) ** 2
    return (lengths.transpose(0, 1) * gaps).sum(dim=1).mean()
