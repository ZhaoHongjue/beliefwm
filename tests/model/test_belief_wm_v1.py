"""Tests for :mod:`beliefwm.model.belief_wm_v1` on small random windows."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.loss.prediction import sliced_wasserstein
from beliefwm.loss.slicing import unit_directions
from beliefwm.model.batch import TransitionBatch, WindowBatch
from beliefwm.model.belief_wm_v1 import BeliefWMv1, LossRandomness
from beliefwm.model.config import BeliefWMv1Config, LossWeights
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.fields import LinearField
from beliefwm.module.measure import Measure
from beliefwm.module.predictor import PredictorConfig

SMALL = BeliefWMv1Config(
    encoder=EncoderConfig(input_dim=8, hidden=6, belief_dim=3),
    predictor=PredictorConfig(reservoir_size=5),
    target=TargetConfig(num_slices=4),
    prediction_slices=8,
)


def _windows(seed: int, users_per_window: tuple[int, ...] = (3, 4)) -> WindowBatch:
    generator = torch.Generator().manual_seed(seed)
    post_user = torch.cat(
        [
            torch.arange(sum(users_per_window[:i]), sum(users_per_window[: i + 1])).repeat(2)
            for i in range(len(users_per_window))
        ]
    )
    user_window = torch.cat(
        [torch.full((count,), index) for index, count in enumerate(users_per_window)]
    )
    embeddings = torch.randn(post_user.shape[0], 8, generator=generator)
    return WindowBatch(embeddings, post_user, user_window, len(users_per_window))


def _randomness(seed: int = 0) -> LossRandomness:
    return LossRandomness(
        torch.Generator().manual_seed(seed),
        np.random.default_rng(seed),
        torch.Generator().manual_seed(seed),
    )


BATCH = TransitionBatch(_windows(0), _windows(1))


def test_default_config_is_the_texasgun_recipe() -> None:
    config = BeliefWMv1().config
    assert (config.encoder.belief_dim, config.prediction_slices) == (16, 256)
    assert config.weights == LossWeights(1.0, 1.0, 0.3)


def test_crowd_is_one_uniform_point_per_author() -> None:
    model = BeliefWMv1(SMALL)
    crowd = model.crowd(torch.randn(6, 8), torch.tensor([0, 0, 1, 1, 2, 2]), 3)
    assert crowd.points.shape == (3, 3)
    assert crowd.weights.tolist() == pytest.approx([1 / 3] * 3)


def test_rollout_resamples_past_the_cap() -> None:
    model = BeliefWMv1(SMALL)
    crowd = Measure.uniform(torch.rand(4, 3))
    crowds = model.rollout(crowd, 3, torch.Generator().manual_seed(0), cap=6)
    # 4 + 5 reservoir points = 9 > 6, so every later push starts from 6 points.
    assert [c.size for c in crowds] == [9, 11, 11]


def test_loss_is_reproducible_and_weighted() -> None:
    model = BeliefWMv1(SMALL)
    first = model.loss(BATCH, _randomness()).values()
    assert first == model.loss(BATCH, _randomness()).values()
    assert all(np.isfinite(list(first.values())))
    halved = BeliefWMv1(replace(SMALL, weights=LossWeights(0.5, 0.5, 0.15)))
    halved.load_state_dict(model.state_dict())
    for name, value in halved.loss(BATCH, _randomness()).values().items():
        assert value == pytest.approx(first[name] / 2)


def test_total_trains_every_parameter() -> None:
    model = BeliefWMv1(SMALL)
    with torch.no_grad():
        model.predictor.reservoir.add_(1.0)  # keep reservoir points inside the ReLU
    torch.autograd.backward(model.loss(BATCH, _randomness()).total)
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name


def test_stride_pushes_the_crowd_that_many_times() -> None:
    config = replace(SMALL, predictor=PredictorConfig(diffusion=0.0, reservoir_size=5))
    model = BeliefWMv1(config)
    field = model.predictor.field
    assert isinstance(field, LinearField)
    with torch.no_grad():
        field.reversion.copy_(0.3 * torch.eye(3))
    model.eval()  # fixed BatchNorm statistics, so manual encoding matches
    batch = TransitionBatch(_windows(0, (3,)), _windows(1, (4,)), stride=2)
    terms = model.loss(batch, _randomness())

    crowd = model.crowd(batch.source.embeddings, batch.source.post_user, 3)
    target = model.crowd(batch.target.embeddings, batch.target.post_user, 4)
    pushed = model.step(model.step(crowd))
    directions = unit_directions(3, 8, torch.Generator().manual_seed(0))
    expected = sliced_wasserstein(pushed, target.points, directions)
    assert float(terms.prediction.detach()) == pytest.approx(float(expected.detach()))
