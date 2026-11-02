"""Tests for :mod:`beliefwm.evaluation.metrics`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.evaluation.metrics import (
    binned_mmd,
    binned_w1,
    composition_w1,
    net_stance,
    window_errors,
)

EDGES = np.linspace(-1.0, 1.0, 5)  # four bins half a unit wide


def test_composition_w1_prices_distance() -> None:
    observed = np.array([[0.5, 0.3, 0.2]])
    next_class = np.array([[0.4, 0.4, 0.2]])
    across = np.array([[0.4, 0.3, 0.3]])
    assert composition_w1(next_class, observed) == pytest.approx([0.1])
    assert composition_w1(across, observed) == pytest.approx([0.2])


def test_binned_w1_is_in_stance_units() -> None:
    first, second = np.array([[1.0, 0, 0, 0]]), np.array([[0, 1.0, 0, 0]])
    assert binned_w1(first, second, EDGES) == pytest.approx([0.5])
    assert binned_w1(first, first, EDGES) == pytest.approx([0.0])


def test_mmd_is_a_distance() -> None:
    first, last = np.array([0.7, 0.1, 0.1, 0.1]), np.array([0.1, 0.1, 0.1, 0.7])
    assert binned_mmd(first, first, EDGES) == pytest.approx(0.0)
    assert binned_mmd(first, last, EDGES) == pytest.approx(binned_mmd(last, first, EDGES))
    assert binned_mmd(first, last, EDGES) > 0.1


def test_window_errors() -> None:
    shares = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    density = np.full((2, 4), 0.25)
    errors = window_errors(shares, shares[::-1], density, density, EDGES)
    assert errors.class_w1.shape == (2,)
    assert errors.density_w1 == pytest.approx([0.0, 0.0])
    assert errors.net_mse == pytest.approx([0.36, 0.36])
    assert net_stance(shares) == pytest.approx([-0.3, 0.3])
