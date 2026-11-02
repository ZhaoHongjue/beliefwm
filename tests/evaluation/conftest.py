"""A tiny dataset whose windows, stance series and world model all fit in a test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pytest
from numpy.typing import NDArray

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.model.config import BeliefWMv1Config
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.predictor import PredictorConfig
from beliefwm.population.series import PopulationSeries, build_series
from beliefwm.train.config import TrainConfig
from beliefwm.train.windows import WindowIndex

HOUR: Final = 3600
WINDOWS: Final = 60
AUTHORS: Final = 12
MODEL: Final = BeliefWMv1Config(
    encoder=EncoderConfig(input_dim=4, hidden=5, belief_dim=2),
    predictor=PredictorConfig(reservoir_size=3),
    target=TargetConfig(num_slices=4),
    prediction_slices=4,
)
TRAIN: Final = TrainConfig(epochs=1, batch_size=8, stride_mix=(1,))


@dataclass(frozen=True, slots=True)
class ToyData:
    """The toy dataset, as the evaluation sees it.

    Attributes:
        index: Its windows.
        series: Its population series.
        stances: Every post's stance.
    """

    index: WindowIndex
    series: PopulationSeries
    stances: NDArray[np.float64]


@pytest.fixture(scope="session")
def toy() -> ToyData:
    """60 hourly windows of 12 authors with two posts each; stance tracks the embedding."""
    rng = np.random.default_rng(0)
    posts = 2 * AUTHORS
    times = np.repeat(np.arange(WINDOWS) * HOUR, posts) + np.tile(np.arange(posts), WINDOWS)
    users = np.tile(np.repeat(np.arange(AUTHORS), 2), WINDOWS)
    embeddings = rng.normal(size=(times.size, 4)).astype(np.float32)
    stances = np.tanh(embeddings[:, 0] + 0.3 * rng.normal(size=times.size)).astype(np.float64)
    index = WindowIndex(embeddings, times, users, HOUR, min_users=5)
    series = build_series(times, users, stances, HOUR, min_users=5)
    return ToyData(index, series, stances)
