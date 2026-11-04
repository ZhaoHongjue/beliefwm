"""Tests for :mod:`beliefwm.model.belief_wm_v2` on small random windows."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.model.batch import TransitionBatch, VolumeBatch, WindowBatch
from beliefwm.model.belief_wm_v1 import BeliefWMv1, LossRandomness
from beliefwm.model.belief_wm_v2 import BeliefWMv2
from beliefwm.model.config import BeliefWMv1Config, BeliefWMv2Config
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.pooling import user_means, window_states
from beliefwm.module.predictor import PredictorConfig

BASE = BeliefWMv1Config(
    encoder=EncoderConfig(input_dim=8, hidden=6, belief_dim=3),
    predictor=PredictorConfig(reservoir_size=5),
    target=TargetConfig(num_slices=4),
    prediction_slices=8,
)


def _windows(seed: int) -> WindowBatch:
    generator = torch.Generator().manual_seed(seed)
    post_user = torch.arange(7).repeat(2)
    user_window = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    return WindowBatch(torch.randn(14, 8, generator=generator), post_user, user_window, 2)


VOLUME = VolumeBatch(
    log_users=torch.tensor([3.0, 4.0]),
    change=torch.tensor([0.5, -0.2]),
    phase=torch.zeros(2, 4),
    action=torch.tensor([[1.0, 0.5, 0.0], [0.0, -0.5, 0.2]]),
)
BATCH = TransitionBatch(_windows(0), _windows(1), volume=VOLUME)


def _randomness() -> LossRandomness:
    return LossRandomness(
        torch.Generator().manual_seed(0),
        np.random.default_rng(0),
        torch.Generator().manual_seed(0),
    )


def test_v2_adds_a_mass_term_to_the_v1_losses() -> None:
    torch.manual_seed(0)
    v1 = BeliefWMv1(BASE)
    torch.manual_seed(0)
    v2 = BeliefWMv2(BeliefWMv2Config(base=BASE, action_dim=3))
    first, second = v1.loss(BATCH, _randomness()), v2.loss(BATCH, _randomness())
    assert first.mass is None
    for name, value in first.values().items():
        assert second.values()[name] == value
    # An untrained head predicts no change, so the loss is the mean squared change.
    assert second.values()["mass"] == pytest.approx((0.5**2 + 0.2**2) / 2)
    assert float(second.total.detach()) == pytest.approx(sum(second.values().values()), rel=1e-6)


def test_mass_weight_scales_the_term() -> None:
    model = BeliefWMv2(BeliefWMv2Config(base=BASE, mass_weight=0.5, action_dim=3))
    assert model.loss(BATCH, _randomness()).values()["mass"] == pytest.approx(0.0725)


def test_mass_gradient_reaches_the_encoder() -> None:
    model = BeliefWMv2(BeliefWMv2Config(base=BASE, action_dim=3))
    with torch.no_grad():
        model.mass_head.linear.weight.fill_(0.1)
    terms = model.loss(BATCH, _randomness())
    assert terms.mass is not None
    torch.autograd.backward(terms.mass)
    first = next(model.encoder.parameters())
    assert first.grad is not None
    assert float(first.grad.abs().sum()) > 0.0


def test_mass_change_reads_the_crowd_state() -> None:
    model = BeliefWMv2(BeliefWMv2Config(base=BASE))
    model.eval()
    with torch.no_grad():
        model.mass_head.linear.weight.zero_()
        model.mass_head.linear.weight[0, 0] = 1.0
        batch = _windows(0)
        users = user_means(model.encoder(batch.embeddings), batch.post_user, batch.num_users)
        states = window_states(users, batch.user_window, batch.num_windows)
        change = model.mass_change(states, torch.zeros(2), torch.zeros(2, 4))
    assert torch.equal(change, states[:, 0])


def test_v2_needs_volumes() -> None:
    model = BeliefWMv2(BeliefWMv2Config(base=BASE))
    with pytest.raises(ValueError, match="volumes"):
        model.loss(replace(BATCH, volume=None), _randomness())
