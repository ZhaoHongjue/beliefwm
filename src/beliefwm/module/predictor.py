"""The world model's predictor: push a crowd of beliefs one window forward.

A window's crowd is a cloud of belief points, one per active user. One push
applies three terms, lifted from the transport equation for an opinion density
(``d_t p = -div(V p) + D lap p + lam (q - p)``):

* **drift** -- every point moves by the velocity field (:mod:`.fields`);
* **diffusion** -- every point is jittered by noise of a learned scale;
* **turnover** -- a learned fraction of the mass is replaced by draws from a
  learned reservoir of points. Not optional on this data: about 94% of a
  window's users were not in the previous one, and a push without turnover
  would have to explain that renewal as people changing their minds.

The result is a weighted cloud (:class:`~beliefwm.module.measure.Measure`): the
moved points share ``1 - turnover`` of the mass and the reservoir the rest.
Points are kept non-negative, matching the encoder's ReLU output.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from beliefwm.module.fields import LinearField, VelocityField
from beliefwm.module.measure import Measure


@dataclass(frozen=True, slots=True)
class PredictorConfig:
    """Starting values and sizes of the predictor's terms.

    Attributes:
        diffusion: Initial noise scale, learned thereafter; exactly 0 removes the term.
        turnover: Initial fraction of mass replaced per window, learned thereafter;
            exactly 0 removes the term.
        reservoir_size: Points in the learned reservoir that turnover draws from.
        interaction: Let the linear field learn its self-organisation weight.
    """

    diffusion: float = 0.05
    turnover: float = 0.3
    reservoir_size: int = 128
    interaction: bool = True


@dataclass(frozen=True, slots=True)
class PredictorSummary:
    """The fitted predictor in readable numbers.

    Attributes:
        turnover: Fraction of mass replaced per window.
        diffusion: Noise scale per window (0 when the term is off).
        interaction: Self-organisation weight of a linear field, else ``None``.
        reversion_eigenvalues: Relaxation rates of a linear field, else ``None``.
        attractor: Attractor of a linear field, else ``None``.
    """

    turnover: float
    diffusion: float
    interaction: float | None
    reversion_eigenvalues: list[float] | None
    attractor: list[float] | None


class DensityPredictor(nn.Module):
    """Drift, diffusion and turnover applied to a crowd.

    Args:
        belief_dim: Dimensions of a belief point.
        config: Starting values of the terms.
        field: The velocity field; a :class:`LinearField` when omitted.
    """

    def __init__(
        self,
        belief_dim: int,
        config: PredictorConfig | None = None,
        field: VelocityField | None = None,
    ) -> None:
        super().__init__()
        self.config = config or PredictorConfig()
        self.belief_dim = belief_dim
        self.field = field or LinearField(belief_dim, interaction=self.config.interaction)
        self.uses_diffusion = self.config.diffusion > 0.0
        self.uses_turnover = self.config.turnover > 0.0
        if self.uses_diffusion:
            self.log_diffusion = nn.Parameter(torch.tensor(self.config.diffusion).log())
        if self.uses_turnover:
            fraction = torch.tensor(self.config.turnover).clamp(1e-4, 1 - 1e-4)
            self.turnover_logit = nn.Parameter((fraction / (1 - fraction)).log())
            self.reservoir = nn.Parameter(torch.rand(self.config.reservoir_size, belief_dim))

    @property
    def diffusion(self) -> Tensor:
        """Noise scale per window (0 when the term is off)."""
        if not self.uses_diffusion:
            return torch.zeros(())
        return self.log_diffusion.exp()

    @property
    def turnover(self) -> Tensor:
        """Fraction of mass replaced per window (0 when the term is off)."""
        if not self.uses_turnover:
            return torch.zeros(())
        return torch.sigmoid(self.turnover_logit)

    def forward(self, crowd: Measure, generator: torch.Generator | None = None) -> Measure:
        """Push ``crowd`` one window forward.

        Args:
            crowd: The current crowd; a pushed crowd can be pushed again.
            generator: CPU random generator for the diffusion noise; ``None`` uses
                the global one. The noise is drawn on the CPU so a seed gives the
                same jitter on any device.

        Returns:
            The predicted crowd: the moved points, then the reservoir if turnover
            is on, with weights summing to one.
        """
        moved = crowd.points + self.field(crowd)
        if self.uses_diffusion:
            noise = torch.randn(moved.shape, generator=generator, device="cpu")
            moved = moved + self.diffusion * noise.to(moved.device)
        moved = torch.relu(moved)
        if not self.uses_turnover:
            return Measure(moved, crowd.weights)
        fraction = self.turnover
        reservoir = torch.relu(self.reservoir)
        reservoir_weights = reservoir.new_full((reservoir.shape[0],), 1.0 / reservoir.shape[0])
        return Measure(
            torch.cat([moved, reservoir], dim=0),
            torch.cat([crowd.weights * (1.0 - fraction), reservoir_weights * fraction]),
        )

    def summary(self) -> PredictorSummary:
        """The fitted terms in readable numbers."""
        field = self.field
        linear = field if isinstance(field, LinearField) else None
        return PredictorSummary(
            turnover=float(self.turnover.detach()),
            diffusion=float(self.diffusion.detach()),
            interaction=None if linear is None else float(linear.interaction.detach()),
            reversion_eigenvalues=None if linear is None else linear.eigenvalues(),
            attractor=None if linear is None else linear.attractor.detach().tolist(),
        )
