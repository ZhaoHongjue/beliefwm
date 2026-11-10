"""Tests for :mod:`beliefwm.train.trainer` and :mod:`beliefwm.train.saving` on toy data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.model.belief_wm_v2 import BeliefWMv2
from beliefwm.model.belief_wm_v3 import BeliefWMv3
from beliefwm.model.belief_wm_v4 import BeliefWMv4
from beliefwm.model.config import (
    BeliefWMv1Config,
    BeliefWMv2Config,
    BeliefWMv3Config,
    BeliefWMv4Config,
)
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.predictor import PredictorConfig
from beliefwm.module.prototypes import PrototypeConfig, PrototypePredictor
from beliefwm.module.reweighting import ReweightingConfig
from beliefwm.train.config import TrainConfig
from beliefwm.train.saving import load_model, save_model
from beliefwm.train.trainer import train
from beliefwm.train.windows import WindowIndex

MODEL = BeliefWMv1Config(
    encoder=EncoderConfig(input_dim=4, hidden=5, belief_dim=2),
    predictor=PredictorConfig(reservoir_size=3),
    target=TargetConfig(num_slices=4),
    prediction_slices=4,
)


def _index() -> WindowIndex:
    """Six one-hour windows of four authors with two posts each."""
    rng = np.random.default_rng(0)
    times = np.repeat(np.arange(6) * 3600, 8) + np.tile(np.arange(8), 6)
    users = np.tile(np.repeat(np.arange(4), 2), 6)
    embeddings = rng.normal(size=(times.size, 4)).astype(np.float32)
    return WindowIndex(embeddings, times, users, 3600, min_users=2)


def _config(epochs: int = 3, stride_mix: tuple[int, ...] = (1,)) -> TrainConfig:
    return TrainConfig(epochs=epochs, batch_size=2, stride_mix=stride_mix)


def test_training_lowers_the_loss_and_is_reproducible() -> None:
    index = _index()
    first = train(MODEL, index, index.steps(), _config(epochs=20))
    again = train(MODEL, index, index.steps(), _config(epochs=20))
    assert first.history == again.history
    assert len(first.history) == 20
    start, end = first.history[0], first.history[-1]
    assert end.anticollapse < start.anticollapse
    assert not first.model.training


def test_stride_needs_room() -> None:
    index = _index()
    with pytest.raises(ValueError, match="supports stride"):
        train(MODEL, index, index.steps(), _config(stride_mix=(6,)))
    with pytest.raises(ValueError, match="positive"):
        train(MODEL, index, index.steps(), _config(stride_mix=()))


def test_stride_mix_trains(tmp_path: Path) -> None:
    index = _index()
    result = train(MODEL, index, index.steps(), _config(stride_mix=(2, 1)))
    save_model(result.model, tmp_path / "model.pt")
    loaded = load_model(tmp_path / "model.pt")
    assert loaded.config == MODEL
    for name, value in result.model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name]), name
    assert not loaded.training


def test_load_rejects_other_files(tmp_path: Path) -> None:
    torch.save({"format": "other"}, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="not a saved"):
        load_model(tmp_path / "x.pt")


V2 = BeliefWMv2Config(base=MODEL, action_dim=3)


def _actions(index: WindowIndex, width: int = 3) -> NDArray[np.float32]:
    return np.random.default_rng(1).normal(size=(index.num_windows, width)).astype(np.float32)


def _growing_index() -> WindowIndex:
    """Six one-hour windows of 2, 3, 4, 2, 3, 4 authors with two posts each."""
    rng = np.random.default_rng(0)
    sizes = [2, 3, 4, 2, 3, 4]
    times = np.concatenate(
        [np.full(2 * n, k * 3600) + np.arange(2 * n) for k, n in enumerate(sizes)]
    )
    users = np.concatenate([np.repeat(np.arange(n), 2) for n in sizes])
    embeddings = rng.normal(size=(times.size, 4)).astype(np.float32)
    return WindowIndex(embeddings, times, users, 3600, min_users=2)


def test_v2_trains_its_mass_head_and_round_trips(tmp_path: Path) -> None:
    index = _growing_index()
    result = train(V2, index, index.steps(), _config(epochs=5), actions=_actions(index))
    model = result.model
    assert isinstance(model, BeliefWMv2)
    assert all(epoch.mass is not None for epoch in result.history)
    assert float(model.mass_head.linear.weight.detach().abs().sum()) > 0.0
    log_users = np.log(index.users_per_window.astype(np.float64))
    assert float(model.mass_head.volume_center) == pytest.approx(log_users[index.steps()].mean())
    save_model(model, tmp_path / "v2.pt")
    loaded = load_model(tmp_path / "v2.pt")
    assert isinstance(loaded, BeliefWMv2)
    assert loaded.settings == V2
    for name, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name]), name


def test_v1_history_has_no_mass() -> None:
    index = _index()
    assert train(MODEL, index, index.steps(), _config(epochs=1)).history[0].mass is None


def test_actions_must_fit_the_model() -> None:
    index = _index()
    with pytest.raises(ValueError, match="reads no actions"):
        train(MODEL, index, index.steps(), _config(), actions=_actions(index))
    with pytest.raises(ValueError, match="action values"):
        train(V2, index, index.steps(), _config())


V3 = BeliefWMv3Config(
    encoder=MODEL.encoder,
    predictor=ReweightingConfig(hidden=4, news_dim=2),
    target=MODEL.target,
    prediction_slices=4,
)


def test_v3_trains_and_round_trips(tmp_path: Path) -> None:
    index = _growing_index()
    news = _actions(index, width=4)
    result = train(V3, index, index.steps(), _config(epochs=5), actions=news)
    again = train(V3, index, index.steps(), _config(epochs=5), actions=news)
    assert result.history == again.history
    assert all(e.user_consistency is None and e.mass is not None for e in result.history)
    model = result.model
    assert isinstance(model, BeliefWMv3)
    last = model.predictor.activity[-1]
    assert isinstance(last, torch.nn.Linear)
    assert float(last.weight.detach().abs().sum()) > 0.0
    log_users = np.log(index.users_per_window.astype(np.float64))
    assert float(model.predictor.volume_center) == pytest.approx(log_users[index.steps()].mean())
    save_model(model, tmp_path / "v3.pt")
    loaded = load_model(tmp_path / "v3.pt")
    assert isinstance(loaded, BeliefWMv3)
    assert loaded.config == V3
    for name, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name]), name


def test_v3_trains_at_stride_one_only() -> None:
    index = _index()
    with pytest.raises(ValueError, match="stride 1 only"):
        train(
            V3, index, index.steps(), _config(stride_mix=(2, 1)), actions=_actions(index, width=4)
        )
    with pytest.raises(ValueError, match="action values"):
        train(V3, index, index.steps(), _config())


V4 = BeliefWMv4Config(
    encoder=MODEL.encoder,
    predictor=PrototypeConfig(count=3, news_dim=2),
    target=MODEL.target,
    prediction_slices=4,
)


def test_v4_trains_and_round_trips(tmp_path: Path) -> None:
    index = _growing_index()
    news = _actions(index, width=4)
    result = train(V4, index, index.steps(), _config(epochs=5), actions=news)
    again = train(V4, index, index.steps(), _config(epochs=5), actions=news)
    assert result.history == again.history
    assert all(e.user_consistency is None and e.mass is not None for e in result.history)
    model = result.model
    assert isinstance(model, BeliefWMv4)
    assert float(model.predictor.linear.weight.detach().abs().sum()) > 0.0
    assert float(model.predictor.temperature) > 0.0
    log_users = np.log(index.users_per_window.astype(np.float64))
    assert float(model.predictor.count_center) == pytest.approx(
        log_users[index.steps()].mean() - np.log(3)
    )
    save_model(model, tmp_path / "v4.pt")
    loaded = load_model(tmp_path / "v4.pt")
    assert isinstance(loaded, BeliefWMv4)
    assert loaded.config == V4
    for name, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name]), name


def test_v4_trains_at_stride_one_only() -> None:
    index = _growing_index()
    with pytest.raises(ValueError, match="stride 1 only"):
        train(
            V4, index, index.steps(), _config(stride_mix=(2, 1)), actions=_actions(index, width=4)
        )


def test_v4_sets_the_temperature_at_every_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    fit = PrototypePredictor.fit_temperature

    def counted(self: PrototypePredictor, users: torch.Tensor) -> None:
        calls.append(self.training)
        fit(self, users)

    monkeypatch.setattr(PrototypePredictor, "fit_temperature", counted)
    index = _growing_index()
    train(V4, index, index.steps(), _config(epochs=4), actions=_actions(index, width=4))
    assert calls == [True, False, False, False]
