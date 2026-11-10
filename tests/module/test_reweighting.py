"""Tests for :mod:`beliefwm.module.reweighting`."""

from __future__ import annotations

import pytest
import torch

from beliefwm.module.reweighting import ReweightingConfig, ReweightingPredictor

POINTS = torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]])
USER_WINDOW = torch.tensor([0, 0, 1])
LOG_USERS = torch.tensor([3.0, 4.0])
PHASE = torch.zeros(2, 4)
NEXT_PHASE = torch.ones(2, 4)
QUIET = torch.tensor([[1.0, 0.5, 1.0, 0.5], [2.0, 0.0, 2.0, 0.0]])
LOUD = torch.tensor([[1.0, 0.5, 3.0, -0.5], [2.0, 0.0, 2.0, 0.0]])


def _trained(news_dim: int = 2) -> ReweightingPredictor:
    torch.manual_seed(0)
    predictor = ReweightingPredictor(2, ReweightingConfig(hidden=8, news_dim=news_dim))
    last = predictor.activity[-1]
    assert isinstance(last, torch.nn.Linear)
    with torch.no_grad():
        last.weight.normal_()
    return predictor


def test_untrained_predictor_keeps_every_weight_at_one() -> None:
    predictor = ReweightingPredictor(2, ReweightingConfig(hidden=8, news_dim=2))
    log_weights = predictor(POINTS, USER_WINDOW, LOG_USERS, PHASE, NEXT_PHASE, LOUD)
    assert torch.equal(log_weights, torch.zeros(3))
    assert predictor.action_dim == 4


def test_weight_is_the_change_of_activity() -> None:
    predictor = _trained()
    log_weights = predictor(POINTS, USER_WINDOW, LOG_USERS, PHASE, NEXT_PHASE, LOUD)
    expected = predictor.log_activity(
        POINTS, NEXT_PHASE[USER_WINDOW], LOUD[USER_WINDOW, 2:]
    ) - predictor.log_activity(POINTS, PHASE[USER_WINDOW], LOUD[USER_WINDOW, :2])
    assert torch.allclose(log_weights, expected)


def test_alike_days_keep_every_weight_at_one() -> None:
    predictor = _trained()
    log_weights = predictor(POINTS, USER_WINDOW, LOG_USERS, PHASE, PHASE, QUIET)
    assert torch.allclose(log_weights, torch.zeros(3), atol=1e-6)


def test_news_moves_kinds_of_users_apart() -> None:
    predictor = _trained()
    log_weights = predictor(POINTS, USER_WINDOW, LOG_USERS, PHASE, PHASE, LOUD)
    # Only window 0's news changes: its users move, apart; window 1's stay.
    assert log_weights[0] != log_weights[1]
    assert float(log_weights[2].detach().abs()) < 1e-6


def test_larger_crowds_than_usual_shrink() -> None:
    predictor = _trained(news_dim=0)
    predictor.set_center(3.5)
    with torch.no_grad():
        predictor.reversion.fill_(0.5)
    log_weights = predictor(POINTS, USER_WINDOW, LOG_USERS, PHASE, PHASE)
    assert torch.allclose(log_weights, torch.tensor([0.25, 0.25, -0.25]))


def test_news_needs_a_predictor_that_reads_it() -> None:
    predictor = ReweightingPredictor(2)
    with pytest.raises(ValueError, match="no action"):
        predictor(POINTS, USER_WINDOW, LOG_USERS, PHASE, NEXT_PHASE, LOUD)
