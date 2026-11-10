"""Tests for :mod:`beliefwm.evaluation.world_model` on the toy dataset."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from beliefwm.evaluation.harness import evaluate_model
from beliefwm.evaluation.world_model import (
    CurrentStateForecaster,
    TrainedModels,
    WorldModelForecaster,
    WorldModelRuns,
)
from beliefwm.model.belief_wm_v1 import BeliefWMv1
from beliefwm.train.trainer import WorldModel
from tests.evaluation.conftest import MODEL, TRAIN, ToyData


class _Counting:
    """A model source that trains in memory and counts its trainings."""

    def __init__(self, toy: ToyData) -> None:
        self.models = TrainedModels(toy.index, MODEL, TRAIN)
        self.calls = 0

    def model_for(self, steps: NDArray[np.int64]) -> WorldModel:
        self.calls += 1
        return self.models.model_for(steps)


def test_cache_reloads_the_same_model(toy: ToyData, tmp_path: Path) -> None:
    steps = toy.index.steps()[:30]
    first = TrainedModels(toy.index, MODEL, TRAIN, tmp_path).model_for(steps)
    assert len(list(tmp_path.glob("*.pt"))) == 1
    again = TrainedModels(toy.index, MODEL, TRAIN, tmp_path).model_for(steps)
    for left, right in zip(first.parameters(), again.parameters(), strict=True):
        assert left.detach().equal(right.detach())


def test_key_ignores_the_device_only(toy: ToyData) -> None:
    steps = toy.index.steps()[:30]
    key = TrainedModels(toy.index, MODEL, TRAIN).key(steps)
    elsewhere = dataclasses.replace(TRAIN, device="cuda:1")
    assert TrainedModels(toy.index, MODEL, elsewhere).key(steps) == key
    reseeded = dataclasses.replace(TRAIN, seed=1)
    assert TrainedModels(toy.index, MODEL, reseeded).key(steps) != key
    assert TrainedModels(toy.index, MODEL, TRAIN).key(steps[:-1]) != key


@pytest.fixture(scope="module")
def runs(toy: ToyData) -> WorldModelRuns:
    return WorldModelRuns(_Counting(toy), toy.index, toy.series, toy.stances)


@pytest.mark.parametrize("make", [WorldModelForecaster, CurrentStateForecaster])
def test_forecasters_are_scored(runs: WorldModelRuns, make: type) -> None:
    score = evaluate_model(make(runs), runs.series, folds=2, horizon=3)
    assert np.isfinite(score.one_step.log_likelihood)
    assert np.isfinite(score.one_step.density_w1)
    assert score.rollout.samples[0] > 0
    assert np.isfinite(score.rollout.mean("class_w1"))
    assert score.num_params > sum(p.numel() for p in BeliefWMv1(MODEL).parameters())
    assert "correction_alpha" in score.parameters


def test_each_fold_trains_once(runs: WorldModelRuns) -> None:
    source = runs.source
    assert isinstance(source, _Counting)
    before = source.calls
    evaluate_model(WorldModelForecaster(runs), runs.series, folds=2, horizon=2)
    evaluate_model(CurrentStateForecaster(runs), runs.series, folds=2, horizon=2)
    assert source.calls == before  # both already encoded every fold


def test_forecasts_are_proper(runs: WorldModelRuns) -> None:
    steps = runs.series.steps()
    fitted = WorldModelForecaster(runs).fit(runs.series, steps[:40])
    test = steps[40:45]
    shares = fitted.predicted_shares(runs.series, test)
    assert shares.sum(axis=1) == pytest.approx(np.ones(5))
    assert fitted.predicted_density(runs.series, test).sum(axis=1) == pytest.approx(np.ones(5))
    assert fitted.rollout_density(runs.series, int(test[0]), 4).sum(axis=1) == pytest.approx(
        np.ones(4)
    )
    assert fitted.predicted_shares(runs.series, test) == pytest.approx(shares)  # seeded noise


def test_unfitted_and_foreign_series(runs: WorldModelRuns) -> None:
    with pytest.raises(RuntimeError):
        WorldModelForecaster(runs).predicted_shares(runs.series, runs.series.steps()[:2])
    with pytest.raises(RuntimeError):
        CurrentStateForecaster(runs).rollout(runs.series, 0, 2)
    other = dataclasses.replace(runs.series, starts=runs.series.starts + 1)
    with pytest.raises(ValueError, match="different population series"):
        WorldModelForecaster(runs).fit(other, other.steps()[:30])
