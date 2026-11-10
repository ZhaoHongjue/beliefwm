"""Tests for :mod:`beliefwm.news.actions`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.news.actions import (
    ACTION_FEATURES,
    PAIRED_FEATURES,
    SURGE,
    paired_actions,
    quiet_actions,
    quiet_paired,
    transition_actions,
)
from beliefwm.news.windows import NewsWindows

NEWS = NewsWindows(pressure=np.array([0.1, 0.2, 0.3, 0.4]), mass=np.array([1.0, 3.0, 2.0, 5.0]))


def test_actions_describe_the_target_window() -> None:
    actions = transition_actions(NEWS)
    assert actions.shape == (4, len(ACTION_FEATURES))
    assert actions[0].tolist() == pytest.approx([3.0, 2.0, 0.2])
    assert actions[2, SURGE] == pytest.approx(3.0)
    assert actions[3].tolist() == [0.0, 0.0, 0.0]


def test_placebo_shifts_circularly() -> None:
    real, placebo = transition_actions(NEWS), transition_actions(NEWS, shift=1)
    assert np.array_equal(placebo[1], real[0])
    assert np.array_equal(placebo[0], real[3])


def test_quiet_actions_are_the_training_mean() -> None:
    actions = transition_actions(NEWS)
    quiet = quiet_actions(actions, np.array([0, 1]))
    assert quiet.shape == actions.shape
    assert np.allclose(quiet, actions[:2].mean(axis=0))


def test_paired_actions_hold_both_days() -> None:
    actions = paired_actions(NEWS)
    assert actions.shape == (4, len(PAIRED_FEATURES))
    assert actions[0].tolist() == pytest.approx([1.0, 0.1, 3.0, 0.2])
    assert actions[3].tolist() == pytest.approx([5.0, 0.4, 5.0, 0.4])
    placebo = paired_actions(NEWS, shift=1)
    assert np.array_equal(placebo[1], actions[0])
    assert np.array_equal(placebo[0], actions[3])


def test_quiet_paired_gives_both_days_the_same_news() -> None:
    quiet = quiet_paired(paired_actions(NEWS), np.array([0, 1]))
    assert quiet.shape == (4, 4)
    assert np.allclose(quiet, [2.0, 0.15, 2.0, 0.15])
