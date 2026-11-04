"""Tests for :mod:`beliefwm.module.mass` and :func:`beliefwm.module.pooling.window_states`."""

from __future__ import annotations

import pytest
import torch

from beliefwm.module.mass import MassHead
from beliefwm.module.pooling import window_states


def test_window_states_are_means_then_variances() -> None:
    users = torch.tensor([[0.0, 2.0], [2.0, 2.0], [5.0, 1.0]])
    states = window_states(users, torch.tensor([0, 0, 1]), 2)
    assert states.tolist() == [[1.0, 2.0, 1.0, 0.0], [5.0, 1.0, 0.0, 0.0]]


def test_untrained_head_predicts_no_change() -> None:
    head = MassHead(state_size=4, action_dim=3)
    change = head(torch.rand(2, 4), torch.tensor([5.0, 6.0]), torch.rand(2, 4))
    assert change.tolist() == [0.0, 0.0]


def test_head_reads_every_input() -> None:
    head = MassHead(state_size=2, action_dim=1)
    head.set_center(5.0)
    with torch.no_grad():
        head.linear.weight.copy_(torch.tensor([[1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0]]))
        head.linear.bias.fill_(0.5)
    change = head(
        torch.tensor([[1.0, 9.0]]), torch.tensor([6.0]), torch.zeros(1, 4), torch.tensor([[1.0]])
    )
    assert change.tolist() == [pytest.approx(1.0 + 2.0 + 3.0 + 0.5)]


def test_a_head_without_news_rejects_an_action() -> None:
    head = MassHead(state_size=2)
    with pytest.raises(ValueError, match="no action"):
        head(torch.zeros(1, 2), torch.zeros(1), torch.zeros(1, 4), torch.zeros(1, 3))
