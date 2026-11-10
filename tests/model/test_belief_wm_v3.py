"""Tests for :mod:`beliefwm.model.belief_wm_v3` on small random windows."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.loss.prediction import sliced_wasserstein
from beliefwm.loss.slicing import unit_directions
from beliefwm.model.batch import TransitionBatch, VolumeBatch, WindowBatch
from beliefwm.model.belief_wm_v1 import LossRandomness
from beliefwm.model.belief_wm_v3 import BeliefWMv3
from beliefwm.model.config import BeliefWMv3Config, BeliefWMv3Weights
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.measure import Measure
from beliefwm.module.reweighting import ReweightingConfig

CONFIG = BeliefWMv3Config(
    encoder=EncoderConfig(input_dim=8, hidden=6, belief_dim=3),
    predictor=ReweightingConfig(hidden=5, news_dim=2),
    target=TargetConfig(num_slices=4),
    prediction_slices=8,
)


def _windows(seed: int, sizes: tuple[int, int]) -> WindowBatch:
    generator = torch.Generator().manual_seed(seed)
    users = sum(sizes)
    post_user = torch.arange(users).repeat(2)
    user_window = torch.repeat_interleave(torch.arange(2), torch.tensor(sizes))
    return WindowBatch(torch.randn(2 * users, 8, generator=generator), post_user, user_window, 2)


VOLUME = VolumeBatch(
    log_users=torch.tensor([3.0, 4.0]).log(),
    change=torch.tensor([0.5, -0.2]),
    phase=torch.ones(2, 4),
    action=torch.tensor([[1.0, 0.5, 2.0, 0.0], [0.0, -0.5, 0.5, 0.2]]),
    source_phase=torch.zeros(2, 4),
)
BATCH = TransitionBatch(_windows(0, (3, 4)), _windows(1, (5, 2)), volume=VOLUME)


def _randomness() -> LossRandomness:
    return LossRandomness(torch.Generator().manual_seed(0), np.random.default_rng(0))


def _inputs(
    users: torch.Tensor,
) -> tuple[torch.Tensor, WindowBatch, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert VOLUME.source_phase is not None
    return users, BATCH.source, VOLUME.log_users, VOLUME.source_phase, VOLUME.phase


def _perturbed(config: BeliefWMv3Config = CONFIG) -> BeliefWMv3:
    torch.manual_seed(0)
    model = BeliefWMv3(config)
    last = model.predictor.activity[-1]
    assert isinstance(last, torch.nn.Linear)
    with torch.no_grad():
        last.weight.normal_()
    return model


def test_untrained_model_predicts_tomorrow_is_today() -> None:
    torch.manual_seed(0)
    model = BeliefWMv3(CONFIG)
    terms = model.loss(BATCH, _randomness())
    assert terms.user_consistency is None
    # Every weight is one: no change of users, and the shape is today's crowd.
    assert terms.mass is not None
    assert float(terms.mass.detach()) == pytest.approx((0.5**2 + 0.2**2) / 2)
    with torch.no_grad():
        users, target_users = model.users(BATCH.source), model.users(BATCH.target)
    directions = unit_directions(3, 8, torch.Generator().manual_seed(0), "cpu")
    expected = sum(
        float(sliced_wasserstein(Measure.uniform(users[a:b]), target_users[c:d], directions))
        for (a, b), (c, d) in zip(BATCH.source.segments(), BATCH.target.segments(), strict=True)
    )
    assert float(terms.prediction.detach()) == pytest.approx(expected / 2, rel=1e-6)
    assert float(terms.total.detach()) == pytest.approx(sum(terms.values().values()), rel=1e-6)


def test_mass_is_the_change_of_the_weights_sum() -> None:
    model = _perturbed()
    terms = model.loss(BATCH, _randomness())
    with torch.no_grad():
        users = model.users(BATCH.source)
        log_weights = model.log_weights(*_inputs(users), VOLUME.action)
    changes = [
        float(log_weights[a:b].exp().sum().log()) - np.log(b - a)
        for a, b in BATCH.source.segments()
    ]
    expected = np.mean((np.array(changes) - VOLUME.change.numpy()) ** 2)
    assert terms.mass is not None
    assert float(terms.mass.detach()) == pytest.approx(expected, rel=1e-5)


def test_weights_scale_the_terms() -> None:
    weights = BeliefWMv3Weights(prediction=2.0, mass=0.5, anticollapse=0.0)
    plain = _perturbed().loss(BATCH, _randomness())
    scaled = _perturbed(replace(CONFIG, weights=weights)).loss(BATCH, _randomness())
    assert plain.mass is not None and scaled.mass is not None
    assert float(scaled.prediction.detach()) == pytest.approx(
        2.0 * float(plain.prediction.detach()), rel=1e-6
    )
    assert float(scaled.mass.detach()) == pytest.approx(0.5 * float(plain.mass.detach()), rel=1e-6)
    assert float(scaled.anticollapse.detach()) == 0.0


def test_gradients_reach_the_encoder_and_the_predictor() -> None:
    model = _perturbed()
    torch.autograd.backward(model.loss(BATCH, _randomness()).total)
    for parameter in [next(model.encoder.parameters()), *model.predictor.parameters()]:
        assert parameter.grad is not None
        assert float(parameter.grad.abs().sum()) > 0.0


def test_news_moves_the_weights() -> None:
    model = _perturbed()
    model.eval()
    with torch.no_grad():
        users = model.users(BATCH.source)
        quiet = model.log_weights(*_inputs(users), None)
        loud = model.log_weights(*_inputs(users), VOLUME.action)
    assert not torch.equal(quiet, loud)


def test_v3_needs_consecutive_windows_and_volumes() -> None:
    model = BeliefWMv3(CONFIG)
    with pytest.raises(ValueError, match="volumes"):
        model.loss(replace(BATCH, volume=None), _randomness())
    with pytest.raises(ValueError, match="phases"):
        model.loss(replace(BATCH, volume=replace(VOLUME, source_phase=None)), _randomness())
    with pytest.raises(ValueError, match="stride"):
        model.loss(replace(BATCH, stride=2), _randomness())
