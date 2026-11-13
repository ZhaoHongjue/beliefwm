"""Tests for :mod:`beliefwm.model.belief_wm_v4` on small random windows."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.loss.prediction import sliced_wasserstein
from beliefwm.loss.slicing import unit_directions
from beliefwm.loss.user_consistency import user_consistency
from beliefwm.model.batch import TransitionBatch, VolumeBatch, WindowBatch
from beliefwm.model.belief_wm_v1 import LossRandomness
from beliefwm.model.belief_wm_v4 import BeliefWMv4, window_log_counts
from beliefwm.model.config import BeliefWMv4Config, BeliefWMv4Weights
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.measure import Measure
from beliefwm.module.prototypes import PrototypeConfig

CONFIG = BeliefWMv4Config(
    encoder=EncoderConfig(input_dim=8, hidden=6, belief_dim=3),
    predictor=PrototypeConfig(count=3, news_dim=2),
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


def _model(config: BeliefWMv4Config = CONFIG, *, perturbed: bool = False) -> BeliefWMv4:
    torch.manual_seed(0)
    model = BeliefWMv4(config)
    with torch.no_grad():
        model.predictor.set_prototypes(model.users(BATCH.source), torch.Generator().manual_seed(0))
        if perturbed:
            model.predictor.linear.weight.normal_()
    return model


def _forecast(model: BeliefWMv4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert VOLUME.source_phase is not None
    with torch.no_grad():
        users = model.users(BATCH.source)
        return model.forecast(users, BATCH.source, VOLUME.source_phase, VOLUME.phase, VOLUME.action)


def test_counts_add_up_to_the_users() -> None:
    _, log_counts, _ = _forecast(_model())
    assert torch.allclose(log_counts.exp().sum(1), torch.tensor([3.0, 4.0]))
    log_assignment = torch.zeros(7, 3)
    expected = torch.log(torch.tensor([[3.0] * 3, [4.0] * 3]))
    assert torch.allclose(window_log_counts(log_assignment, BATCH.source), expected)


def test_untrained_model_predicts_tomorrow_is_today() -> None:
    model = _model()
    terms = model.loss(BATCH, _randomness())
    assert terms.user_consistency is None and terms.mass is not None
    assert float(terms.mass.detach()) == pytest.approx((0.5**2 + 0.2**2) / 2)
    _, log_counts, _ = _forecast(model)
    with torch.no_grad():
        target_users = model.users(BATCH.target)
    directions = unit_directions(3, 8, torch.Generator().manual_seed(0), "cpu")
    positions = model.predictor.positions.detach()
    expected = sum(
        float(
            sliced_wasserstein(
                Measure(positions, log_counts[b].softmax(0)), target_users[c:d], directions
            )
        )
        for b, (c, d) in enumerate(BATCH.target.segments())
    )
    assert float(terms.prediction.detach()) == pytest.approx(expected / 2, rel=1e-6)
    users = model.users(BATCH.source)
    assert VOLUME.source_phase is not None
    weights = model.log_weights(
        users, BATCH.source, VOLUME.log_users, VOLUME.source_phase, VOLUME.phase, VOLUME.action
    )
    assert torch.allclose(weights, torch.zeros(7), atol=1e-6)


def test_user_weights_add_up_to_the_predicted_counts() -> None:
    model = _model(perturbed=True)
    _, _, predicted = _forecast(model)
    assert VOLUME.source_phase is not None
    with torch.no_grad():
        users = model.users(BATCH.source)
        weights = model.log_weights(
            users, BATCH.source, VOLUME.log_users, VOLUME.source_phase, VOLUME.phase, VOLUME.action
        )
    for window, (start, end) in enumerate(BATCH.source.segments()):
        assert float(weights[start:end].exp().sum()) == pytest.approx(
            float(predicted[window].exp().sum()), rel=1e-5
        )
    terms = model.loss(BATCH, _randomness())
    changes = predicted.exp().sum(1).log() - VOLUME.log_users
    assert terms.mass is not None
    expected = float(((changes - VOLUME.change) ** 2).mean())
    assert float(terms.mass.detach()) == pytest.approx(expected, rel=1e-5)


def test_gradients_reach_the_encoder_prototypes_and_equation() -> None:
    model = _model(perturbed=True)
    torch.autograd.backward(model.loss(BATCH, _randomness()).total)
    for parameter in [next(model.encoder.parameters()), *model.predictor.parameters()]:
        assert parameter.grad is not None
        assert float(parameter.grad.abs().sum()) > 0.0


def test_news_moves_the_counts() -> None:
    model = _model(perturbed=True)
    assert VOLUME.source_phase is not None
    with torch.no_grad():
        users = model.users(BATCH.source)
        quiet = model.forecast(users, BATCH.source, VOLUME.source_phase, VOLUME.phase)[2]
    assert not torch.equal(quiet, _forecast(model)[2])


def test_v4_needs_consecutive_windows_volumes_and_phases() -> None:
    model = _model()
    with pytest.raises(ValueError, match="volumes"):
        model.loss(replace(BATCH, volume=None), _randomness())
    with pytest.raises(ValueError, match="phases"):
        model.loss(replace(BATCH, volume=replace(VOLUME, source_phase=None)), _randomness())
    with pytest.raises(ValueError, match="stride"):
        model.loss(replace(BATCH, stride=2), _randomness())


def test_user_consistency_is_added_when_weighted() -> None:
    weights = BeliefWMv4Weights(user_consistency=0.5)
    model = _model(replace(CONFIG, weights=weights))
    terms = model.loss(BATCH, _randomness())
    assert terms.user_consistency is not None
    with torch.no_grad():
        expected = []
        for windows in (BATCH.source, BATCH.target):
            beliefs = model.encoder(windows.embeddings)
            expected.append(
                user_consistency(
                    beliefs, windows.post_user, model.users(windows), windows.user_window, 2
                )
            )
    assert float(terms.user_consistency.detach()) == pytest.approx(
        0.5 * float(torch.stack(expected).mean()), rel=1e-5
    )
    plain = _model().loss(BATCH, _randomness())
    assert float(terms.total.detach()) == pytest.approx(
        float(plain.total.detach()) + float(terms.user_consistency.detach()), rel=1e-5
    )


def test_stance_readout_is_added_when_weighted() -> None:
    weights = BeliefWMv4Weights(stance=2.0)
    model = _model(replace(CONFIG, weights=weights))
    assert model.stance_head is not None and _model().stance_head is None
    with pytest.raises(ValueError, match="stance scores"):
        model.loss(BATCH, _randomness())
    source_stance = torch.linspace(-1.0, 1.0, BATCH.source.num_users)
    source_stance[0] = float("nan")
    target_stance = torch.full((BATCH.target.num_users,), 0.5)
    batch = replace(
        BATCH,
        source=replace(BATCH.source, user_stance=source_stance),
        target=replace(BATCH.target, user_stance=target_stance),
    )
    terms = model.loss(batch, _randomness())
    assert terms.stance is not None
    with torch.no_grad():
        users = torch.cat([model.users(batch.source), model.users(batch.target)])
        observed = torch.cat([source_stance, target_stance])
        scored = ~torch.isnan(observed)
        error = (model.stance_head(users[scored]).squeeze(1) - observed[scored]).square().mean()
    assert float(terms.stance.detach()) == pytest.approx(2.0 * float(error), rel=1e-5)
    assert "stance" in terms.values()
    torch.autograd.backward(terms.total)
    assert model.stance_head.weight.grad is not None
