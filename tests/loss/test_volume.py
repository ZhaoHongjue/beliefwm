"""Tests for :mod:`beliefwm.loss.volume`."""

from __future__ import annotations

import torch

from beliefwm.loss.volume import log_volume_error


def test_mean_squared_error() -> None:
    error = log_volume_error(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 2.0]))
    assert float(error) == 2.5
