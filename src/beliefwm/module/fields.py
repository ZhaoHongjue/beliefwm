"""Velocity fields: where each belief point drifts over one window.

A field gives every particle of a crowd a velocity, and may depend on the crowd
itself (that dependence is how people influence each other at population level).
Every field starts at zero velocity, so an untrained predictor is persistence --
the strongest simple baseline on this data -- and departs from it only when the
data pays for the move.

:class:`LinearField` is the field the world model uses. A new field is a
subclass of :class:`VelocityField`.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from beliefwm.module.measure import Measure


class VelocityField(nn.Module):
    """Gives each particle of a crowd a velocity."""

    def forward(self, crowd: Measure) -> Tensor:
        """``(N, d)`` velocity of each of the crowd's particles."""
        raise NotImplementedError


class LinearField(VelocityField):
    """``v(b) = A ((1 - g) b* + g m - b)``: relaxation toward a blended target.

    Every point relaxes, at rates set by the matrix ``A``, toward a mix of a
    learned attractor ``b*`` and the crowd's own mean ``m``. The parameters read
    directly: the eigenvalues of ``A`` say, per direction, whether the crowd
    contracts (toward consensus) or expands (polarises), and ``g`` is the
    self-organisation dial -- 0 is an external pull toward a fixed point, 1 the
    crowd pulling itself toward its own centre.

    Args:
        belief_dim: Dimensions of a belief point.
        interaction: Learn ``g``; ``False`` pins it at 0, so any movement is
            external -- the control that isolates self-organisation.
    """

    def __init__(self, belief_dim: int, *, interaction: bool = True) -> None:
        super().__init__()
        self.learns_interaction = interaction
        self.reversion = nn.Parameter(torch.zeros(belief_dim, belief_dim))
        self.attractor = nn.Parameter(torch.zeros(belief_dim))
        self.interaction_logit = nn.Parameter(torch.zeros(()))

    @property
    def interaction(self) -> Tensor:
        """The self-organisation weight ``g`` in ``[0, 1]``."""
        if not self.learns_interaction:
            return torch.zeros((), device=self.attractor.device)
        return torch.sigmoid(self.interaction_logit)

    def forward(self, crowd: Measure) -> Tensor:
        """``(N, d)`` velocity of each particle."""
        g = self.interaction
        target = (1.0 - g) * self.attractor + g * crowd.mean()
        return (target.unsqueeze(0) - crowd.points) @ self.reversion.T

    def eigenvalues(self) -> list[float]:
        """Real parts of the eigenvalues of ``A``: per-direction relaxation rates."""
        values = torch.linalg.eigvals(self.reversion.detach()).real
        return [float(value) for value in values]
