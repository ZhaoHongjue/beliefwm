"""Tests for :mod:`beliefwm.module.fields` and :mod:`beliefwm.module.predictor`."""

from __future__ import annotations

import pytest
import torch

from beliefwm.module.fields import LinearField, VelocityField
from beliefwm.module.measure import Measure
from beliefwm.module.predictor import DensityPredictor, PredictorConfig

CROWD = Measure.uniform(torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 0.5]]))
STILL = PredictorConfig(diffusion=0.0, turnover=0.0)


def test_untrained_linear_field_is_still() -> None:
    assert torch.equal(LinearField(2)(CROWD), torch.zeros(3, 2))


def test_linear_field_relaxes_toward_the_attractor() -> None:
    field = LinearField(2, interaction=False)
    with torch.no_grad():
        field.reversion.copy_(0.5 * torch.eye(2))
        field.attractor.copy_(torch.tensor([1.0, 1.0]))
    velocity = field(CROWD)
    assert torch.allclose(velocity, 0.5 * (torch.tensor([1.0, 1.0]) - CROWD.points))
    assert field.eigenvalues() == [0.5, 0.5]


def test_full_interaction_pulls_toward_the_crowd_mean() -> None:
    field = LinearField(2)
    with torch.no_grad():
        field.reversion.copy_(torch.eye(2))
        field.interaction_logit.fill_(50.0)  # g = 1
    assert torch.allclose(field(CROWD), CROWD.mean() - CROWD.points)
    assert float(LinearField(2, interaction=False).interaction) == 0.0


def test_untrained_predictor_without_noise_is_persistence() -> None:
    predicted = DensityPredictor(2, STILL)(CROWD)
    assert torch.equal(predicted.points, CROWD.points)
    assert torch.equal(predicted.weights, CROWD.weights)


def test_points_stay_non_negative() -> None:
    predictor = DensityPredictor(2, STILL, field=_Constant(torch.tensor([-10.0, 0.0])))
    assert bool((predictor(CROWD).points >= 0).all())


def test_turnover_mixes_in_the_reservoir() -> None:
    torch.manual_seed(0)
    predictor = DensityPredictor(2, PredictorConfig(diffusion=0.0, turnover=0.25, reservoir_size=4))
    with torch.no_grad():
        predicted = predictor(CROWD)
    assert predicted.size == 3 + 4
    assert float(predicted.weights.sum()) == pytest.approx(1.0)
    assert float(predicted.weights[3:].sum()) == pytest.approx(0.25)
    assert bool((predicted.points[3:] >= 0).all())


def test_diffusion_is_reproducible_from_a_seed() -> None:
    predictor = DensityPredictor(2, PredictorConfig(diffusion=0.1, turnover=0.0))
    first = predictor(CROWD, torch.Generator().manual_seed(3))
    second = predictor(CROWD, torch.Generator().manual_seed(3))
    assert torch.equal(first.points, second.points)
    assert not torch.equal(first.points, CROWD.points)


def test_gradients_reach_every_term() -> None:
    predictor = DensityPredictor(2, PredictorConfig(diffusion=0.1, turnover=0.3, reservoir_size=4))
    with torch.no_grad():
        predictor.reservoir.add_(1.0)  # keep reservoir points inside the ReLU
    predicted = predictor(CROWD, torch.Generator().manual_seed(0))
    (predicted.weights[:, None] * predicted.points**2).sum().backward()
    for name, parameter in predictor.named_parameters():
        assert parameter.grad is not None, name


def test_summary_reads_back_the_starting_values() -> None:
    summary = DensityPredictor(2).summary()
    assert summary.turnover == pytest.approx(0.3)
    assert summary.diffusion == pytest.approx(0.05)
    assert summary.interaction == pytest.approx(0.5)
    assert summary.reversion_eigenvalues == [0.0, 0.0]
    assert summary.attractor == [0.0, 0.0]


def test_summary_of_a_custom_field_and_disabled_terms() -> None:
    summary = DensityPredictor(2, STILL, field=_Constant(torch.zeros(2))).summary()
    assert (summary.turnover, summary.diffusion, summary.interaction) == (0.0, 0.0, None)


class _Constant(VelocityField):
    """Every particle moves by the same vector."""

    def __init__(self, step: torch.Tensor) -> None:
        super().__init__()
        self.step = step

    def forward(self, crowd: Measure) -> torch.Tensor:
        return self.step.expand_as(crowd.points)
