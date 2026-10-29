"""Tests for :mod:`beliefwm.loss.prediction`."""

from __future__ import annotations

import pytest
import torch

from beliefwm.loss.prediction import sliced_wasserstein
from beliefwm.loss.slicing import unit_directions
from beliefwm.module.measure import Measure

POINTS = torch.rand(30, 3, generator=torch.Generator().manual_seed(0))
DIRECTIONS = unit_directions(3, 16, torch.Generator().manual_seed(1))


def test_identical_clouds_are_at_distance_zero() -> None:
    # float32 cumulative weights differ from k / N in the 7th digit, which cuts
    # slivers of width ~1e-8; their contribution is far below this tolerance.
    distance = sliced_wasserstein(Measure.uniform(POINTS), POINTS, DIRECTIONS)
    assert float(distance) == pytest.approx(0.0, abs=1e-6)


def test_a_shift_costs_its_squared_length_along_one_axis() -> None:
    axis = torch.tensor([[1.0, 0.0, 0.0]])
    distance = sliced_wasserstein(Measure.uniform(POINTS + axis * 0.5), POINTS, axis)
    assert float(distance) == pytest.approx(0.25)


def test_weights_act_like_duplicated_points() -> None:
    two = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    weighted = Measure(two, torch.tensor([2 / 3, 1 / 3]))
    duplicated = Measure.uniform(two[[0, 0, 1]])
    for observed in (POINTS, two):
        assert float(sliced_wasserstein(weighted, observed, DIRECTIONS)) == pytest.approx(
            float(sliced_wasserstein(duplicated, observed, DIRECTIONS))
        )


def test_gradient_reaches_the_weights() -> None:
    weights = torch.full((30,), 1 / 30, requires_grad=True)
    target = POINTS[:10] + 0.3  # a different size and a different place
    torch.autograd.backward(sliced_wasserstein(Measure(POINTS, weights), target, DIRECTIONS))
    assert weights.grad is not None
    assert float(weights.grad.abs().sum()) > 0
