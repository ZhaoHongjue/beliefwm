"""Tests for :mod:`beliefwm.population.calibration`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.labeling.gold import GoldItem
from beliefwm.population.calibration import (
    bin_class_assignment,
    calibrate_thresholds,
    ensemble_scores,
    gold_target_shares,
    snap_thresholds,
)


def test_ensemble_keeps_only_the_order() -> None:
    low = np.array([0.1, 0.2, 0.3])
    high = np.array([0.7, 0.8, 0.9])  # same order, different calibration
    assert ensemble_scores([low, high]).tolist() == [-1.0, 0.0, 1.0]


def test_ensemble_averages_ranks() -> None:
    pooled = ensemble_scores([np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])])
    assert pooled.tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("columns", [[], [np.zeros(2), np.zeros(3)]])
def test_ensemble_rejects_bad_columns(columns: list[np.ndarray]) -> None:
    with pytest.raises(ValueError):
        ensemble_scores(columns)


def test_gold_shares_use_the_random_stratum() -> None:
    items = [
        GoldItem(0, "a", 1),
        GoldItem(1, "b", 3),
        GoldItem(2, "c", 5),
        GoldItem(3, "d", 4),
        GoldItem(4, "e", 1, stratum="hard"),
        GoldItem(5, "f", 0),  # unlabelled
    ]
    assert gold_target_shares(items) == (0.25, 0.25, 0.5)
    assert gold_target_shares(items, random_only=False) == (0.4, 0.2, 0.4)


def test_gold_shares_need_a_label() -> None:
    with pytest.raises(ValueError):
        gold_target_shares([GoldItem(0, "a", 0)])


def test_thresholds_match_the_target_split() -> None:
    values = np.linspace(-1.0, 1.0, 101)
    lower, upper = calibrate_thresholds(values, (0.2, 0.3, 0.5))
    assert lower == pytest.approx(-0.6)
    assert upper == pytest.approx(0.0)


@pytest.mark.parametrize("target", [(-0.1, 0.5, 0.6), (0.0, 0.0, 0.0)])
def test_thresholds_reject_bad_targets(target: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError):
        calibrate_thresholds(np.zeros(3), target)


def test_snap_moves_to_edges_and_keeps_neutral() -> None:
    edges = np.linspace(-1.0, 1.0, 5)  # interior edges -0.5, 0, 0.5
    assert snap_thresholds((-0.4, 0.3), edges) == (-0.5, 0.5)
    assert snap_thresholds((0.1, 0.1), edges) == (0.0, 0.5)
    assert snap_thresholds((0.9, 0.9), edges) == (0.0, 0.5)


def test_bins_take_the_class_of_their_center() -> None:
    edges = np.linspace(-1.0, 1.0, 5)
    assert bin_class_assignment(edges, (-0.5, 0.5)).tolist() == [0, 1, 1, 2]
