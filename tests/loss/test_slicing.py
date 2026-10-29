"""Tests for :mod:`beliefwm.loss.slicing`."""

from __future__ import annotations

import torch

from beliefwm.loss.slicing import unit_directions


def test_directions_are_unit_and_reproducible() -> None:
    first = unit_directions(5, 7, torch.Generator().manual_seed(0))
    second = unit_directions(5, 7, torch.Generator().manual_seed(0))
    assert first.shape == (7, 5)
    assert torch.allclose(first.norm(dim=1), torch.ones(7))
    assert torch.equal(first, second)
