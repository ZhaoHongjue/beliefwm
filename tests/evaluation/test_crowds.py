"""Tests for :mod:`beliefwm.evaluation.crowds`."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from beliefwm.evaluation.crowds import (
    EncodedWindows,
    check_alignment,
    crowd_state,
    measure_state,
    window_stances,
)
from beliefwm.model.belief_wm_v1 import BeliefWMv1
from beliefwm.module.measure import Measure
from tests.evaluation.conftest import AUTHORS, MODEL, WINDOWS, ToyData


@pytest.fixture(scope="module")
def encoded(toy: ToyData) -> EncodedWindows:
    torch.manual_seed(0)
    return EncodedWindows.encode(BeliefWMv1(MODEL).eval(), toy.index)


def test_states_agree_for_uniform_weights() -> None:
    points = torch.rand(7, 3)
    assert crowd_state(points) == pytest.approx(measure_state(Measure.uniform(points)), abs=1e-6)
    assert crowd_state(points)[3:] == pytest.approx(points.var(dim=0, unbiased=False), abs=1e-6)


def test_window_stances(toy: ToyData) -> None:
    stances = window_stances(toy.index, toy.stances, 0)
    posts = toy.index.window(0)
    assert stances.shape == (AUTHORS,)
    assert stances[0] == pytest.approx(toy.stances[posts.rows[posts.post_user == 0]].mean())
    hidden = toy.stances.copy()
    hidden[posts.rows[posts.post_user == 1]] = np.nan
    assert np.isnan(window_stances(toy.index, hidden, 0)[1])


def test_alignment(toy: ToyData) -> None:
    check_alignment(toy.index, toy.series)
    shifted = dataclasses.replace(toy.series, starts=toy.series.starts + 1)
    with pytest.raises(ValueError, match="different windows"):
        check_alignment(toy.index, shifted)


def test_encoding(encoded: EncodedWindows) -> None:
    assert len(encoded.clouds) == WINDOWS
    assert encoded.states.shape == (WINDOWS, 4)
    assert encoded.beliefs(0).shape == (AUTHORS, 2)


def test_pushes_are_seeded(encoded: EncodedWindows) -> None:
    steps = np.arange(5, dtype=np.int64)
    first = encoded.pushed_states(steps, seed=3)
    assert first.shape == (5, 4)
    assert encoded.pushed_states(steps, seed=3) == pytest.approx(first)
    assert encoded.free_run_states(0, 4, seed=3).shape == (4, 4)
    path = encoded.drift_path(0, 3)
    assert len(path) == 3 and path[0].shape == (AUTHORS, 2)
    assert (path[2] >= 0).all()
