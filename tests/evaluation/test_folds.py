"""Tests for :mod:`beliefwm.evaluation.folds`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.evaluation.folds import contiguous_run, fold_bounds, rollout_origins


def test_texasgun_folds() -> None:
    bounds = fold_bounds(295)
    assert bounds == [(147, 176), (176, 206), (206, 235), (235, 265), (265, 295)]


@pytest.mark.parametrize(("total", "fraction"), [(3, 0.5), (4, 0.25), (10, 1.0)])
def test_too_few_steps(total: int, fraction: float) -> None:
    with pytest.raises(ValueError, match="more steps"):
        fold_bounds(total, train_fraction=fraction)


def test_origins_are_spread_over_the_test_block() -> None:
    steps = np.arange(200, dtype=np.int64)
    assert rollout_origins(steps, 100, 110, 40).tolist() == list(range(100, 110))
    spread = rollout_origins(steps, 100, 200, 40)
    assert spread.size == 34 and spread[0] == 100 and spread[1] == 103


def test_runs_stop_at_gaps() -> None:
    steps = np.array([0, 1, 2, 4, 5], dtype=np.int64)  # window 3 has no successor
    assert contiguous_run(steps, 0, 10) == 3
    assert contiguous_run(steps, 4, 10) == 2
    assert contiguous_run(steps, 0, 2) == 2
