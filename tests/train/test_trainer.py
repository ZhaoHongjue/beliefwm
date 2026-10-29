"""Tests for :mod:`beliefwm.train.trainer` and :mod:`beliefwm.train.saving` on toy data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.model.config import BeliefWMv1Config
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.predictor import PredictorConfig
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
