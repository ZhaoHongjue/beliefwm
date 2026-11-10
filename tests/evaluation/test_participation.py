"""Tests for :mod:`beliefwm.evaluation.participation` on the toy dataset."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from beliefwm.evaluation.participation import (
    CountForecast,
    NewsGate,
    PairedNewsGate,
    news_arms,
    persistence_counts,
    reweighted_counts,
    reweighted_model_counts,
    score_counts,
    user_classes,
    volume_head_model,
    world_model_counts,
)
from beliefwm.evaluation.world_model import TrainedModels, WorldModelRuns
from beliefwm.model.belief_wm_v2 import BeliefWMv2
from beliefwm.model.belief_wm_v3 import BeliefWMv3
from beliefwm.model.belief_wm_v4 import BeliefWMv4
from beliefwm.model.config import BeliefWMv2Config, BeliefWMv3Config, BeliefWMv4Config
from beliefwm.module.prototypes import PrototypeConfig
from beliefwm.module.reweighting import ReweightingConfig
from beliefwm.news.windows import NewsWindows
from beliefwm.train.config import TrainConfig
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
    assert none.paired is None
    assert reaction.paired is not None and placebo.paired is not None
    assert np.array_equal(placebo.paired[7], reaction.paired[0])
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


def test_closed_paired_gate_gives_both_days_the_same_news(toy: ToyData) -> None:
    (reaction,) = news_arms(_news(), ("reaction",), 0)
    assert reaction.actions is not None and reaction.paired is not None
    gate = PairedNewsGate(NewsGate(toy.series, reaction.actions), reaction.paired)
    steps = toy.series.steps()[:40]
    assert not gate.is_open(steps)
    silenced = gate(steps)
    assert np.allclose(silenced[:, :2], silenced[:, 2:])
    assert np.allclose(silenced[0, :2], reaction.paired[steps, :2].mean(axis=0))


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


def _v3(news_dim: int) -> BeliefWMv3Config:
    return BeliefWMv3Config(
        encoder=MODEL.encoder,
        predictor=ReweightingConfig(hidden=4, news_dim=news_dim),
        target=MODEL.target,
        prediction_slices=4,
    )


def test_user_classes_count_like_the_series(toy: ToyData) -> None:
    for window in (0, 17, WINDOWS - 1):
        classes = user_classes(toy.index, toy.series, toy.stances, window)
        assert np.array_equal(np.bincount(classes, minlength=3), toy.series.counts[window])


def test_reweighted_counts() -> None:
    log_weights = np.log(np.array([1.0, 3.0, 2.0, 5.0]))
    log_users, shares = reweighted_counts(log_weights, np.array([0, 2, 2, -1]))
    assert log_users == pytest.approx(np.log(11.0))
    assert np.allclose(shares, [1 / 6, 0.0, 5 / 6])
    with pytest.raises(ValueError, match="classed"):
        reweighted_counts(log_weights, np.full(4, -1))


def _v4(news_dim: int) -> BeliefWMv4Config:
    return BeliefWMv4Config(
        encoder=MODEL.encoder,
        predictor=PrototypeConfig(count=4, news_dim=news_dim),
        target=MODEL.target,
        prediction_slices=4,
    )


VERSIONS: dict[
    str, tuple[Callable[[int], BeliefWMv3Config | BeliefWMv4Config], type[BeliefWMv3 | BeliefWMv4]]
] = {"v3": (_v3, BeliefWMv3), "v4": (_v4, BeliefWMv4)}


@pytest.mark.parametrize("version", sorted(VERSIONS))
def test_untrained_reweighting_model_is_persistence(toy: ToyData, version: str) -> None:
    untrained = TrainConfig(epochs=1, batch_size=8, stride_mix=(1,), lr=0.0)
    source = TrainedModels(toy.index, VERSIONS[version][0](0), untrained)
    model = reweighted_model_counts(source, toy.index, toy.series, toy.stances)
    score = score_counts(f"belief-wm-{version}", "none", model, toy.series)
    assert score.log_count_mse == pytest.approx(persistence_counts(toy.series), rel=1e-6)


@pytest.mark.parametrize("version", sorted(VERSIONS))
@pytest.mark.parametrize("arm_name", ["none", "reaction"])
def test_reweighted_model_counts(toy: ToyData, arm_name: str, version: str) -> None:
    (arm,) = news_arms(_news(), (arm_name,), 0)
    gate = (
        None
        if arm.actions is None or arm.paired is None
        else PairedNewsGate(NewsGate(toy.series, arm.actions), arm.paired)
    )
    width = 0 if arm.actions is None else 2
    build, kind = VERSIONS[version]
    source = TrainedModels(toy.index, build(width), TRAIN, actions=gate)
    model = reweighted_model_counts(source, toy.index, toy.series, toy.stances)
    score = score_counts(f"belief-wm-{version}", arm.name, model, toy.series)
    assert isinstance(source.model_for(toy.series.steps()[:30]), kind)
    assert np.isfinite(score.log_count_mse) and np.isfinite(score.volume_mse)
    assert all((fold.news_open is None) == (arm.actions is None) for fold in score.folds)
