"""Tests for :mod:`beliefwm.baselines.simplex`."""

from __future__ import annotations

import numpy as np
import pytest

from beliefwm.baselines.simplex import inverse_softmax, softmax

SHARES = np.array([[0.5, 0.3, 0.2], [0.1, 0.4, 0.5]])


def test_softmax_round_trip() -> None:
    assert softmax(inverse_softmax(SHARES)) == pytest.approx(SHARES)
    assert softmax(np.zeros((1, 2))) == pytest.approx(np.full((1, 3), 1 / 3))
