"""Tests for :mod:`beliefwm.evaluation.harness` and :mod:`beliefwm.evaluation.report`."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from beliefwm.baselines.persistence import PersistenceBaseline
from beliefwm.evaluation.harness import evaluate_model
from beliefwm.evaluation.metrics import composition_w1
from beliefwm.evaluation.report import model_dict, round_significant, score_table
from beliefwm.population.series import PopulationSeries
from tests.baselines.conftest import make_series, reverting_path


@pytest.fixture
def series() -> PopulationSeries:
    return make_series(reverting_path(120))


def test_persistence_is_scored_on_every_test_window(series: PopulationSeries) -> None:
    score = evaluate_model(PersistenceBaseline(), series, horizon=5)
    steps = series.steps()
    assert score.one_step.windows == steps.size - 59
    assert [fold.train_steps for fold in score.folds] == [59, 71, 83, 95, 107]
    test = steps[59:]
    expected = composition_w1(series.shares[test], series.shares[test + 1]).mean()
    assert score.one_step.class_w1 == pytest.approx(expected)
    assert score.rollout.origins == steps.size - 59
    assert score.rollout.samples.tolist() == [60, 59, 58, 57, 56]


def test_free_runs_stop_at_gaps(series: PopulationSeries) -> None:
    starts = series.starts.copy()
    starts[100:] += series.window_seconds  # a missing window after window 99
    gapped = dataclasses.replace(series, starts=starts)
    score = evaluate_model(PersistenceBaseline(), gapped, horizon=30)
    assert score.rollout.samples[-1] < score.rollout.samples[0]


def test_horizon_must_be_positive(series: PopulationSeries) -> None:
    with pytest.raises(ValueError, match="horizon"):
        evaluate_model(PersistenceBaseline(), series, horizon=0)


def test_report_is_json(series: PopulationSeries) -> None:
    score = evaluate_model(PersistenceBaseline(), series, horizon=3)
    payload = json.loads(json.dumps(model_dict(score)))
    assert payload["model"] == "persistence"
    assert len(payload["folds"]) == 5
    assert len(payload["rollout"]["class_w1_by_lead"]) == 3
    assert score_table([score]).splitlines()[1].startswith("persistence")


@pytest.mark.parametrize(
    ("value", "rounded"),
    [(0.000123456, 0.0001235), (123.456, 123.5), (0.0, 0.0), (float("nan"), None)],
)
def test_round_significant(value: float, rounded: float | None) -> None:
    assert round_significant(value) == rounded
    assert np.isinf(round_significant(float("inf")) or 0.0)
