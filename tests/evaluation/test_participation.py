"""Tests for :mod:`beliefwm.evaluation.participation` on the toy dataset."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from beliefwm.evaluation.participation import (
    CountForecast,
    NewsGate,
    news_arms,
    persistence_counts,
    score_counts,
    volume_head_model,
    world_model_counts,
)
from beliefwm.evaluation.world_model import TrainedModels, WorldModelRuns
from beliefwm.model.belief_wm_v2 import BeliefWMv2
from beliefwm.model.config import BeliefWMv2Config
from beliefwm.news.windows import NewsWindows
from tests.evaluation.conftest import MODEL, TRAIN, WINDOWS, ToyData


def _news() -> NewsWindows:
    rng = np.random.default_rng(3)
    return NewsWindows(pressure=rng.normal(size=WINDOWS), mass=rng.uniform(0, 3, size=WINDOWS))


def test_arms() -> None:
    none, reaction, placebo = news_arms(_news(), ("none", "reaction", "placebo"), 7)
    assert none.actions is None
    assert reaction.actions is not None and placebo.actions is not None
    assert np.array_equal(placebo.actions[7], reaction.actions[0])
    assert placebo.shift == 7
    with pytest.raises(ValueError, match="nonzero shift"):
        news_arms(_news(), ("placebo",), 0)
    with pytest.raises(ValueError, match="unknown arm"):
        news_arms(_news(), ("other",), 1)


def test_closed_gate_silences_the_news(toy: ToyData) -> None:
    (reaction,) = news_arms(_news(), ("reaction",), 0)
    assert reaction.actions is not None
    gate = NewsGate(toy.series, reaction.actions)
    steps = toy.series.steps()[:40]
    assert not gate.is_open(steps)  # every toy window has the same 12 authors
    silenced = gate(steps)
    assert silenced is not None
    assert np.allclose(silenced, reaction.actions[steps].mean(axis=0))
    assert NewsGate(toy.series, None)(steps) is None


def _truth(toy: ToyData) -> CountForecast:
    series = toy.series
    return CountForecast(np.log(series.users.astype(np.float64)), series.shares)


def test_a_perfect_forecast_scores_zero(toy: ToyData) -> None:
    truth = _truth(toy)

    def model(train: NDArray[np.int64], test: NDArray[np.int64]) -> CountForecast:
        return CountForecast(truth.log_users[test + 1], truth.shares[test + 1])

    score = score_counts("truth", "none", model, toy.series)
    assert score.log_count_mse == pytest.approx(0.0, abs=1e-20)
    assert len(score.folds) == 5
    assert all(fold.news_open is None for fold in score.folds)


def test_persistence_counts_matches_its_count_model(toy: ToyData) -> None:
    truth = _truth(toy)

    def model(train: NDArray[np.int64], test: NDArray[np.int64]) -> CountForecast:
        return CountForecast(truth.log_users[test], truth.shares[test])

    expected = score_counts("persistence", "none", model, toy.series).log_count_mse
    assert persistence_counts(toy.series) == pytest.approx(expected)


def test_volume_head_control_is_scored(toy: ToyData) -> None:
    for arm in news_arms(_news(), ("none", "reaction"), 0):
        score = score_counts(
            "volume-head", arm.name, volume_head_model(toy.series, arm), toy.series
        )
        assert np.isfinite(score.log_count_mse)
        assert all((fold.news_open is None) == (arm.actions is None) for fold in score.folds)


@pytest.mark.parametrize("arm_name", ["none", "reaction"])
def test_world_model_counts(toy: ToyData, arm_name: str) -> None:
    (arm,) = news_arms(_news(), (arm_name,), 0)
    config = BeliefWMv2Config(base=MODEL, action_dim=0 if arm.actions is None else 3)
    gate = None if arm.actions is None else NewsGate(toy.series, arm.actions)
    source = TrainedModels(toy.index, config, TRAIN, actions=gate)
    runs = WorldModelRuns(source, toy.index, toy.series, toy.stances)
    score = score_counts("belief-wm-v2", arm.name, world_model_counts(runs, source, 0), toy.series)
    assert isinstance(source.model_for(toy.series.steps()[:30]), BeliefWMv2)
    assert np.isfinite(score.log_count_mse) and np.isfinite(score.volume_mse)
    assert all((fold.news_open is None) == (arm.actions is None) for fold in score.folds)


def test_cache_key_depends_on_the_actions(toy: ToyData) -> None:
    (reaction,) = news_arms(_news(), ("reaction",), 0)
    assert reaction.actions is not None
    actions = reaction.actions
    config = BeliefWMv2Config(base=MODEL, action_dim=3)
    steps = toy.series.steps()[:30]
    real = TrainedModels(toy.index, config, TRAIN, actions=lambda _: actions)
    other = TrainedModels(toy.index, config, TRAIN, actions=lambda _: actions + 1)
    assert real.key(steps) != other.key(steps)
