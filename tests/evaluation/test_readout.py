"""Tests for :mod:`beliefwm.evaluation.readout`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.baselines.simplex import softmax
from beliefwm.evaluation.readout import alr, fit_chained_ridge, fit_ridge, forward_chains


def test_forward_chains() -> None:
    assert forward_chains(100) == [(50, 62), (62, 75), (75, 87)]
    assert forward_chains(39) == [(24, 29), (29, 34)]  # the first prefix is too short
    assert forward_chains(30) == []


def test_alr_inverts_softmax() -> None:
    shares = np.array([[0.5, 0.3, 0.2]])
    assert softmax(alr(shares)) == pytest.approx(shares)


def test_ridge_recovers_a_linear_map() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(200, 3))
    targets = features @ np.array([[1.0, 0.0], [0.0, -2.0], [0.0, 0.0]]) + 0.5
    readout = fit_ridge(features, targets, (1e-6,))
    assert readout.coordinates(features) == pytest.approx(targets, abs=1e-4)
    assert readout.num_params == 8


def test_constant_feature_is_not_amplified() -> None:
    features = np.column_stack([np.linspace(0, 1, 50), np.full(50, 3.0)])
    readout = fit_ridge(features, features[:, :1], (1e-6,))
    assert readout.scale[1] == 1.0


def test_chained_ridge_keeps_a_real_signal() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(120, 2))
    targets = features[:, :1] * 0.5 + 0.01 * rng.normal(size=(120, 1))
    assert np.isfinite(fit_chained_ridge(features, targets).alpha)


def test_chained_ridge_drops_noise() -> None:
    rng = np.random.default_rng(2)
    features = rng.normal(size=(120, 6))
    targets = 0.01 * rng.normal(size=(120, 2))
    readout = fit_chained_ridge(features, targets)
    assert readout.alpha == float("inf")
    assert readout.coordinates(features) == pytest.approx(np.zeros((120, 2)))


def test_chained_ridge_without_chains_is_zero() -> None:
    features = np.ones((10, 2))
    assert fit_chained_ridge(features, np.ones((10, 2))).alpha == float("inf")
