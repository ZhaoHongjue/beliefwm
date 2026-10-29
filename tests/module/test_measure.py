"""Tests for :mod:`beliefwm.module.measure` and :mod:`beliefwm.module.pooling`."""

from __future__ import annotations

import pytest
import torch

from beliefwm.module.measure import Measure
from beliefwm.module.pooling import user_means


def test_uniform_measure() -> None:
    crowd = Measure.uniform(torch.tensor([[0.0, 2.0], [4.0, 0.0]]))
    assert crowd.size == 2
    assert crowd.weights.tolist() == [0.5, 0.5]
    assert crowd.mean().tolist() == [2.0, 1.0]
    with pytest.raises(ValueError, match="at least one"):
        Measure.uniform(torch.zeros((0, 2)))


def test_weighted_mean() -> None:
    crowd = Measure(torch.tensor([[0.0], [4.0]]), torch.tensor([0.75, 0.25]))
    assert crowd.mean().tolist() == [1.0]


def test_resample_follows_the_weights() -> None:
    crowd = Measure(torch.tensor([[0.0], [1.0]]), torch.tensor([0.0, 1.0]))
    drawn = crowd.resample(5, torch.Generator().manual_seed(0))
    assert drawn.points.flatten().tolist() == [1.0] * 5
    assert drawn.weights.tolist() == pytest.approx([0.2] * 5)


def test_user_means() -> None:
    beliefs = torch.tensor([[1.0, 0.0], [3.0, 2.0], [5.0, 5.0]])
    users = user_means(beliefs, torch.tensor([0, 0, 2]), num_users=3)
    assert users.tolist() == [[2.0, 1.0], [0.0, 0.0], [5.0, 5.0]]
