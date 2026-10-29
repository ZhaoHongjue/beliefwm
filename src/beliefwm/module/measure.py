"""A population as a weighted cloud of belief points.

A window's crowd is one point per active user, each weighing the same. A
predicted crowd is a weighted cloud: the predictor's turnover mixes the pushed
users with draws from a learned reservoir, and the mixture lives in the weights.
Keeping the weights, rather than resampling, is what lets the turnover fraction
receive a gradient during training.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class Measure:
    """Weighted particles.

    Attributes:
        points: ``(N, d)`` particle positions.
        weights: ``(N,)`` non-negative weights summing to one.
    """

    points: Tensor
    weights: Tensor

    @classmethod
    def uniform(cls, points: Tensor) -> Measure:
        """Every particle weighs ``1 / N``.

        Raises:
            ValueError: If there are no particles.
        """
        count = points.shape[0]
        if count == 0:
            raise ValueError("a measure needs at least one particle")
        return cls(points, points.new_full((count,), 1.0 / count))

    @property
    def size(self) -> int:
        """Number of particles."""
        return int(self.points.shape[0])

    def mean(self) -> Tensor:
        """The weighted mean position, ``(d,)``."""
        return (self.weights.unsqueeze(1) * self.points).sum(dim=0)

    def resample(self, count: int, generator: torch.Generator) -> Measure:
        """``count`` particles drawn with replacement in proportion to the weights.

        For free-running rollouts only: drawing cuts the gradient to the weights.
        The draw happens on the CPU so ``generator`` may be a CPU generator
        whatever device the particles are on.
        """
        index = torch.multinomial(
            self.weights.detach().cpu(), count, replacement=True, generator=generator
        )
        return Measure.uniform(self.points[index.to(self.points.device)])
