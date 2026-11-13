"""Tests for :mod:`beliefwm.module.prototypes`."""

from __future__ import annotations

import math

import pytest
import torch

from beliefwm.module.prototypes import PrototypeConfig, PrototypePredictor

USERS = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0], [0.5, 0.5]])
LOG_COUNTS = torch.tensor([[1.0, 0.5], [2.0, 0.0]])
PHASE = torch.zeros(2, 4)
NEXT_PHASE = torch.ones(2, 4)
ACTION = torch.tensor([[1.0, 0.5, 3.0, -0.5], [2.0, 0.0, 2.0, 0.0]])


def _predictor(news_dim: int = 2, interactions: bool = False) -> PrototypePredictor:
    config = PrototypeConfig(
        count=2, cells_per_user=1.5, news_dim=news_dim, interactions=interactions
    )
    predictor = PrototypePredictor(2, config)
    predictor.set_prototypes(USERS, torch.Generator().manual_seed(0))
    return predictor


def _spread(predictor: PrototypePredictor, users: torch.Tensor) -> float:
    with torch.no_grad():
        share = predictor.log_assignment(users).exp()
    return float((-(share * share.clamp_min(1e-30).log()).sum(1)).exp().mean())


def test_prototypes_start_on_users() -> None:
    predictor = _predictor()
    on_user = [any(bool((p == u).all()) for u in USERS) for p in predictor.positions]
    assert on_user == [True, True]
    with pytest.raises(ValueError, match="more than"):
        PrototypePredictor(2, PrototypeConfig(count=5, cells_per_user=1.5)).set_prototypes(
            USERS, torch.Generator().manual_seed(0)
        )


@pytest.mark.parametrize("cells", [1.2, 2.0, 3.5])
def test_temperature_gives_the_asked_spread(cells: float) -> None:
    generator = torch.Generator().manual_seed(0)
    users = torch.randn(200, 4, generator=generator)
    predictor = PrototypePredictor(4, PrototypeConfig(count=8, cells_per_user=cells))
    predictor.set_prototypes(users[:50], generator)
    predictor.fit_temperature(users)
    assert _spread(predictor, users) == pytest.approx(cells, rel=1e-4)


def test_temperature_needs_users_off_the_midlines() -> None:
    predictor = _predictor()
    with torch.no_grad():
        predictor.positions.copy_(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
    with pytest.raises(ValueError, match="no temperature"):
        predictor.fit_temperature(torch.tensor([[0.0, 1.0], [0.0, -2.0]]))


@pytest.mark.parametrize("cells", [1.0, 2.0])
def test_spread_must_lie_between_one_and_every_prototype(cells: float) -> None:
    with pytest.raises(ValueError, match="cells_per_user"):
        PrototypeConfig(count=2, cells_per_user=cells)


def test_assignment_shares_every_user() -> None:
    log_assignment = _predictor().log_assignment(USERS)
    assert log_assignment.shape == (5, 2)
    assert torch.allclose(log_assignment.exp().sum(1), torch.ones(5))


@pytest.mark.parametrize("interactions", [False, True])
def test_untrained_predictor_says_tomorrow_is_today(interactions: bool) -> None:
    predicted = _predictor(interactions=interactions)(LOG_COUNTS, PHASE, NEXT_PHASE, ACTION)
    assert torch.equal(predicted, LOG_COUNTS)
    assert _predictor().action_dim == 4


def test_count_equation_is_linear_in_its_inputs() -> None:
    predictor = _predictor()
    predictor.set_center(math.log(2.0) + 1.0)
    with torch.no_grad():
        predictor.linear.weight.zero_()
        predictor.linear.weight[0, 2] = -0.5  # the log count
        predictor.linear.weight[0, -1] = 1.0  # tomorrow's pressure
    predicted = predictor(LOG_COUNTS, PHASE, NEXT_PHASE, ACTION)
    centred = LOG_COUNTS - 1.0
    expected = LOG_COUNTS - 0.5 * centred + ACTION[:, 3:4]
    assert torch.allclose(predicted, expected)


def test_news_moves_the_counts() -> None:
    predictor = _predictor()
    with torch.no_grad():
        predictor.linear.weight.normal_(generator=torch.Generator().manual_seed(1))
    quiet = predictor(LOG_COUNTS, PHASE, NEXT_PHASE)
    loud = predictor(LOG_COUNTS, PHASE, NEXT_PHASE, ACTION)
    assert not torch.equal(quiet, loud)


def test_news_needs_a_predictor_that_reads_it() -> None:
    with pytest.raises(ValueError, match="no action"):
        _predictor(news_dim=0)(LOG_COUNTS, PHASE, NEXT_PHASE, ACTION)


def test_news_moves_every_prototype_alike_without_interactions() -> None:
    predictor = _predictor()
    with torch.no_grad():
        predictor.linear.weight.normal_(generator=torch.Generator().manual_seed(1))
    shift = predictor(LOG_COUNTS, PHASE, NEXT_PHASE, ACTION) - predictor(
        LOG_COUNTS, PHASE, NEXT_PHASE
    )
    assert torch.allclose(shift[:, 0], shift[:, 1])


def test_interactions_move_each_prototype_by_its_position() -> None:
    predictor = _predictor(interactions=True)
    assert predictor.mixing is not None
    with torch.no_grad():
        predictor.mixing.weight[:, -1] = torch.tensor([1.0, -1.0])  # tomorrow's pressure
    predicted = predictor(LOG_COUNTS, PHASE, NEXT_PHASE, ACTION)
    positions = predictor.positions.detach()
    expected = LOG_COUNTS + ACTION[:, 3:4] * (positions[:, 0] - positions[:, 1])
    assert torch.allclose(predicted, expected)
